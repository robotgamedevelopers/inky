#!/usr/bin/env bash
# scripts/refcheck.sh — is inky's forward pass right? Compare its next-token distributions with stock llama.cpp on
# the same GGUF and the same token ids.
#
#   LLAMA_DIR=~/llama.cpp scripts/refcheck.sh [OUT_DIR]
#
# LLAMA_DIR is a llama.cpp checkout built with Metal (cmake -B build && cmake --build build --target llama); the
# reference is pinned to commit 18264f8 (the first with inkling2). Environment:
#   MODEL     the GGUF (default ~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf)
#   PROMPTS   prompt names (default "code agent long2k long8k"; add long16k for the 16K context)
#   CONFIGS   inky cache modes (default "kv4 kv8"; kv4 is the serving default, kv8 production; add exact for fp16)
#   NOISE     1 also measures the noise floors (llama.cpp ubatch 64 vs its default; inky run to run and with the
#             prefill cut at 97-token slices) (default 1)
#   LLAMA_Q8  1 also runs llama.cpp with a q8_0 cache (a KV8 analogue; slow: llama.cpp has no Metal flash attention
#             for this model, and a quantized V cache needs it, so attention runs on the CPU) (default 0)
#   GEN       greedy continuation length (64)   STRIDE  prompt positions between dumped prefill rows (128)
#   MEM_CAP_GB  each model process is killed above this resident size (64)
#   INKY      the inky binary (default: cargo build --profile ci, target/ci/inky)
# Model processes run one at a time under nice -n 20, each only once no other process uses more than 300% CPU. Results: OUT_DIR/summary.txt (one line per comparison) and
# OUT_DIR/rows/*.tsv (every row). Sampling plays no part: rows are raw logits (each side's softcap included).
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$HOME/work/inky-refcheck/run-$(date +%Y%m%d-%H%M%S)}
model=${MODEL:-$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf}
prompts=${PROMPTS:-code agent long2k long8k}
configs=${CONFIGS:-kv4 kv8}
noise=${NOISE:-1}
gen=${GEN:-64}
stride=${STRIDE:-128}
cap_gb=${MEM_CAP_GB:-64}
: "${LLAMA_DIR:?set LLAMA_DIR to a built llama.cpp checkout (commit 18264f8)}"
mkdir -p "$out"/{bin,prompts,dumps,rows,tok}
log() { printf '[refcheck %s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$out/log.txt" >&2; }

# Memory of a process in MB: the larger of its resident size (llama.cpp's weights count here) and its physical
# footprint (inky maps its weights from the file, so they do not; its Metal buffers do).
mem_mb() {
    local rss fp
    rss=$(ps -o rss= -p "$1" 2>/dev/null | tr -d ' ' || true)
    fp=$(footprint -p "$1" 2>/dev/null | awk '/phys_footprint:/ {v=$2; u=$3; if (u=="GB") v*=1024; if (u=="KB") v/=1024; print int(v)}' || true)
    rss=$(( ${rss:-0} / 1024 ))
    echo $(( rss > ${fp:-0} ? rss : ${fp:-0} ))
}

# Run one model process under nice with a memory watchdog.
guarded() {
    # start no model process while another heavy process (>300% CPU) runs: wait for it, bounded (4 h)
    local w busy
    for ((w = 0; ; w++)); do
        busy=$(ps -axo pcpu=,command= -r | awk '$1 > 300 {print; exit}')
        [[ -z $busy ]] && break
        ((w >= 480)) && { log "host still busy after 4 h, giving up: ${busy:0:120}"; return 75; }
        ((w % 20 == 0)) && log "waiting for a busy host: ${busy:0:120}"
        sleep 30
    done
    nice -n 20 "$@" &
    local pid=$! peak=0 mb rc=0
    while kill -0 "$pid" 2>/dev/null; do
        mb=$(mem_mb "$pid")
        ((mb > peak)) && peak=$mb
        if ((mb > cap_gb * 1024)); then
            log "watchdog: pid $pid at $((mb / 1024)) GB > $cap_gb GB, killed"
            kill -9 "$pid"
        fi
        sleep 1
    done
    wait "$pid" || rc=$?
    log "  peak $((peak / 1024)).$(( (peak % 1024) * 10 / 1024 )) GB, exit $rc"
    return $rc
}

# tools
lb="$LLAMA_DIR/build/bin"
clang++ -std=c++17 -O2 -I"$LLAMA_DIR/include" -I"$LLAMA_DIR/ggml/include" "$here/tools/refcheck/ref_dump.cpp" \
    -L"$lb" -lllama -lggml -lggml-base -Wl,-rpath,"$lb" -o "$out/bin/ref_dump"
clang++ -std=c++17 -O2 "$here/tools/refcheck/refcmp.cpp" -o "$out/bin/refcmp"
if [[ -z "${INKY:-}" ]]; then
    (cd "$here" && cargo build --profile ci --locked -q)
    INKY="$here/target/ci/inky"
fi
rd="$out/bin/ref_dump" cmp="$out/bin/refcmp"
{
    echo "inky $(git -C "$here" rev-parse --short HEAD) $(git -C "$here" status --porcelain | grep -q . && echo dirty || echo clean)"
    echo "llama.cpp $(git -C "$LLAMA_DIR" rev-parse --short HEAD)"
    echo "machine $(sysctl -n machdep.cpu.brand_string) $(($(sysctl -n hw.memsize) / 1073741824)) GB"
    echo "model $model"
    echo "prompts $prompts; configs $configs; gen $gen; stride $stride"
} > "$out/env.txt"
cat "$out/env.txt" >&2

# 1. prompts and tokenization: inky renders each request exactly as /v1/chat/completions does; llama.cpp must give
#    the same ids for every text part (plain, control tokens not parsed) and for the whole render (control tokens
#    parsed) when the render holds no text that spells a control token.
python3 -I "$here/tools/refcheck/make_prompts.py" "$here" "$out/prompts"
python3 -I - "$out/prompts" "$out/tok" <<'EOF'
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
extra = {"cjk": "日本語のテキスト、中文文本，한국어 텍스트. Ünïcödé — “quotes” … emoji 🦀🚀 and combining é",
         "ws": "\t\n  \n\n\n    fn x() {\r\n}  end  ", "nums": "0.1 12345678901234567890 3.14159e-10 0x1F 1_000_000 -42"}
for f in sorted(os.listdir(src)):
    if f.endswith(".json"):
        msgs = json.load(open(os.path.join(src, f)))["messages"]
        for i, m in enumerate(x for x in msgs if isinstance(x.get("content"), str) and x["content"]):
            open(os.path.join(dst, f"{f[:-5]}.{i}.txt"), "w").write(m["content"])
for k, v in extra.items():
    open(os.path.join(dst, f"{k}.txt"), "w").write(v)
EOF
tok_bad=0
for t in "$out"/tok/*.txt; do
    "$INKY" reftok -f "$t" 2>/dev/null > "${t%.txt}.inky"
    "$rd" tokenize "$model" "$t" 0 2>/dev/null > "${t%.txt}.llama"
    cmp -s "${t%.txt}.inky" "${t%.txt}.llama" || { log "TOKENIZATION DIFFERS: $t"; tok_bad=1; }
done
for p in $prompts; do
    "$INKY" reftok -f "$out/prompts/$p.json" 2>/dev/null > "$out/prompts/$p.ids"
    "$rd" detok "$model" "$out/prompts/$p.ids" 2>/dev/null > "$out/prompts/$p.txt"
    "$rd" tokenize "$model" "$out/prompts/$p.txt" 1 2>/dev/null > "$out/prompts/$p.llama.ids"
    if cmp -s "$out/prompts/$p.ids" "$out/prompts/$p.llama.ids"; then
        log "tokens $p: $(wc -l < "$out/prompts/$p.ids" | tr -d ' ') ids, render round trip identical"
    else
        log "tokens $p: render round trip differs (expected only where text spells a control token)"
    fi
done
log "tokenization of $(ls "$out"/tok/*.txt | wc -l | tr -d ' ') text parts: $([[ $tok_bad == 0 ]] && echo identical || echo DIFFERENT)"

# 2. dumps, one model process at a time
llama() { # name prompt [ref_dump options]
    local name=$1 p=$2; shift 2
    [[ -s "$out/dumps/$p.$name.logits" ]] && { log "llama.cpp $name $p: have it"; return 0; }
    log "llama.cpp $name $p"
    guarded "$rd" logits "$model" "$out/prompts/$p.ids" "$out/dumps/$p.$name" --gen "$gen" --stride "$stride" "$@" \
        2>> "$out/log.txt"
}
inky() { # name prompt [env...] -- [flags]
    local name=$1 p=$2; shift 2
    local envs=()
    while [[ $# -gt 0 && $1 != -- ]]; do envs+=("$1"); shift; done
    [[ ${1:-} == -- ]] && shift
    [[ -s "$out/dumps/$p.$name.logits" ]] && { log "inky $name $p: have it"; return 0; }
    log "inky $name $p"
    guarded env ${envs[@]+"${envs[@]}"} INK_REFDUMP_OUT="$out/dumps/$p.$name" "$INKY" refdump -m "$model" \
        --ref "$out/dumps/$p.llama" "$@" 2>> "$out/log.txt"
}
for p in $prompts; do
    llama llama "$p"
    if [[ $noise == 1 ]]; then
        llama llama-ub64 "$p" --ubatch 64 --force "$out/dumps/$p.llama.tokens"
    fi
    if [[ ${LLAMA_Q8:-0} == 1 ]]; then
        llama llama-q8 "$p" --kv q8_0 --force "$out/dumps/$p.llama.tokens"
    fi
    for c in $configs; do
        inky "inky-$c" "$p" -- "--$c"
    done
    if [[ $noise == 1 ]]; then
        c=${configs%% *}
        inky "inky-$c-rerun" "$p" -- "--$c"
        inky "inky-$c-chunk97" "$p" INK_REFDUMP_CHUNK=97 -- "--$c"
    fi
done

# 3. compare
summary="$out/summary.txt"
: > "$summary"
compare() { # prompt ref cand label
    local p=$1
    [[ -f "$out/dumps/$p.$2.logits" && -f "$out/dumps/$p.$3.logits" ]] || return 0
    "$cmp" "$out/dumps/$p.llama" "$out/dumps/$p.$2.logits" "$out/dumps/$p.$3.logits" "$p:$4" \
        "$out/rows/$p.$4.tsv" | tee -a "$summary"
}
for p in $prompts; do
    for c in $configs; do compare "$p" llama "inky-$c" "llama||inky-$c"; done
    if [[ $noise == 1 ]]; then
        c=${configs%% *}
        compare "$p" llama llama-ub64 "llama||llama-ub64"
        compare "$p" "inky-$c" "inky-$c-rerun" "inky-$c||rerun"
        compare "$p" "inky-$c" "inky-$c-chunk97" "inky-$c||chunk97"
    fi
done
log "summary in $summary"
