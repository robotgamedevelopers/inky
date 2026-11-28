#!/usr/bin/env bash
# Bind production Zero-RoPE KV stitching in `ServeBlockCache` (`src/serve/block_cache.rs`)
# to `specs/KvStitchTrace.tla` (`KvStitchTrace.cfg`), and require 4 real single-line
# mutations (cross-namespace stitch leak, under-1024 SWA healing window, unhealed checkpoint
# save, and dangling stitched-slot refcount drop) to be rejected by TLC. CPU-only: rustc + Java.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
: "${TLA2TOOLS_JAR:?set TLA2TOOLS_JAR to the pinned tla2tools.jar}"
jar=$(cd "$(dirname "$TLA2TOOLS_JAR")" && pwd)/$(basename "$TLA2TOOLS_JAR")
work=$(mktemp -d "${TMPDIR:-/tmp}/inky-kv-stitch-trace.XXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM

orig_blocks=$work/blocks.rs.orig
orig_book=$work/blockbook.rs.orig
orig_prefix=$work/prefix.rs.orig
orig_spill=$work/spill.rs.orig
orig_cache=$work/block_cache.rs.orig
cp "$root/src/blocks.rs" "$orig_blocks"
cp "$root/src/blockbook.rs" "$orig_book"
cp "$root/src/prefix.rs" "$orig_prefix"
cp "$root/src/spill.rs" "$orig_spill"
cp "$root/src/serve/block_cache.rs" "$orig_cache"

stage_sources() {
    local dir=$1
    cp "$orig_blocks" "$dir/blocks.rs"
    cp "$orig_book" "$dir/blockbook.rs"
    cp "$orig_prefix" "$dir/prefix.rs"
    cp "$orig_spill" "$dir/spill.rs"
    cp -R "$root/src/spill" "$dir/spill"
    cp "$orig_cache" "$dir/block_cache.rs"
    cp -R "$root/src/serve/block_cache" "$dir/block_cache"
    cp "$root/scripts/kv-stitch-traces.rs" "$dir/main.rs"
}

compile_gen() {
    local dir=$1 warn_flag=${2:-}
    rustc --edition=2021 --cfg standalone_blocks $warn_flag -O "$dir/main.rs" -o "$dir/generate" 2> "$dir/rustc.log" || {
        cat "$dir/rustc.log" >&2
        return 1
    }
}

no_te_args=()
if "${TLC_JAVA:-java}" -cp "$jar" tlc2.TLC -h 2>&1 | grep -Fq -- '-noGenerateSpecTE'; then
    no_te_args=(-noGenerateSpecTE)
fi

run_tlc_bundle() {
    local bdir=$1
    mkdir -p "$bdir/tmp"
    cp "$root/specs/KvStitchTrace.tla" "$bdir/"
    cp "$root/specs/KvStitchTrace.cfg" "$bdir/"
    (cd "$bdir" && TMPDIR="$bdir/tmp" "${TLC_JAVA:-java}" -Xmx2g -XX:+UseParallelGC \
        "-Djava.io.tmpdir=$bdir/tmp" -cp "$jar" tlc2.TLC \
        ${no_te_args[@]+"${no_te_args[@]}"} -workers 1 -metadir "$bdir/states" \
        -config KvStitchTrace.cfg KvStitchTrace.tla) > "$bdir/tlc.log" 2>&1
}

check_production() {
    local dir=$work/production
    mkdir -p "$dir"
    stage_sources "$dir"
    compile_gen "$dir" "-D warnings" || return 1
    "$dir/generate" "$dir" 2> "$dir/walk.log" || { cat "$dir/walk.log" >&2; return 1; }
    run_tlc_bundle "$dir/bundle" || { cat "$dir/bundle/tlc.log" >&2; return 1; }
    grep -Fq 'Model checking completed. No error has been found.' "$dir/bundle/tlc.log" || {
        cat "$dir/bundle/tlc.log" >&2
        return 1
    }
    {
        echo "production: $(grep -Em1 '^[0-9,]+ states generated' "$dir/bundle/tlc.log")"
        cat "$dir/walk.log"
    } > "$dir/result"
}

check_mutant() {
    local name=$1 target_file=$2 want_inv=$3 old=$4 new=$5
    local dir=$work/$name status
    mkdir -p "$dir"
    stage_sources "$dir"
    python3 -c 'import pathlib, sys
dst, old, new = sys.argv[1:4]
s = pathlib.Path(dst).read_text()
if s.count(old) != 1:
    sys.stderr.write(f"ERROR: target not unique ({s.count(old)} matches)\n")
    sys.exit(1)
pathlib.Path(dst).write_text(s.replace(old, new, 1))
' "$dir/$target_file" "$old" "$new" || {
        echo "ERROR: $name target is not unique in $target_file" >&2
        return 1
    }
    compile_gen "$dir" || return 1
    "$dir/generate" "$dir" 2> "$dir/walk.log" || { cat "$dir/walk.log" >&2; return 1; }
    [[ -f "$dir/bundle/KvStitchTraceData.tla" ]] || {
        cat "$dir/walk.log" >&2
        echo "ERROR: $name produced no KvStitchTraceData.tla" >&2
        return 1
    }
    if run_tlc_bundle "$dir/bundle"; then
        echo "ERROR: $name passed TLC trace checking" >&2
        return 1
    else
        status=$?
    fi
    if [[ $status != 12 && $status != 13 ]] || ! grep -Eq "$want_inv" "$dir/bundle/tlc.log"; then
        cat "$dir/bundle/tlc.log" "$dir/walk.log" >&2
        echo "ERROR: $name failed without expected TLC counterexample '$want_inv' (exit $status)" >&2
        return 1
    fi
    echo "$name rejected: $(grep -Em1 'is violated|were violated|Deadlock reached' "$dir/bundle/tlc.log")" > "$dir/result"
}

names=() pids=()
start() { names+=("$1"); "${@:2}" & pids+=($!); }

start production check_production

# 1. Cross-namespace stitch application leak -> NamespaceIsolated violated
start cross-ns-stitch-leak check_mutant cross-ns-stitch-leak block_cache.rs \
    'Invariant NamespaceIsolated is violated' \
    'if st.namespace != state.namespace // MUTANT_ANCHOR_STITCH_APPLY_NS_ZC' \
    'if false'

# 2. Under-1024 SWA healing tail (`EXT / 2 = 512`) -> HealingWindowCovered violated
start short-heal-window check_mutant short-heal-window block_cache.rs \
    'Invariant HealingWindowCovered is violated' \
    'let heal_start = (s_end.saturating_sub(EXT) / BLOCK) * BLOCK; // MUTANT_ANCHOR_STITCH_HEAL_START' \
    'let heal_start = (s_end.saturating_sub(EXT / 2) / BLOCK) * BLOCK;'

# 3. Saving EVERY checkpoint inside incomplete < 1024 healing tail -> SavedCheckpointsHealed violated
start unhealed-ckpt-saved check_mutant unhealed-ckpt-saved block_cache.rs \
    'Invariant SavedCheckpointsHealed is violated' \
    'if end > 0 && end >= state.min_start_pos && end.is_multiple_of(BLOCK) && state.sealed.len() == end / BLOCK { // MUTANT_ANCHOR_MIN_START_POS' \
    'if end > 0 && end.is_multiple_of(BLOCK) && state.sealed.len() == end / BLOCK {'

# 4. Zero-copy stitched block corrupting pool refcount conservation -> RefConservation violated
start stitch-ref-leak check_mutant stitch-ref-leak block_cache.rs \
    'Invariant RefConservation is violated' \
    'tbl.fill(&mut pools.full, bi, fe.slot(), fe.generation()) // MUTANT_ANCHOR_STITCH_ZC_FILL' \
    'tbl.fill(&mut pools.full, bi, fe.slot(), fe.generation()).and_then(|()| pools.full.record_mut(fe.slot()).unwrap().add_ref())'

failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        cat "$work/${names[$i]}/result"
    else
        echo "FAILED: ${names[$i]}" >&2
        failed=1
    fi
done
[[ $failed = 0 ]] || exit 1
echo "kv-stitch traces conform to KvStitchTrace; all $(( ${#names[@]} - 1 )) stitch mutations rejected."
