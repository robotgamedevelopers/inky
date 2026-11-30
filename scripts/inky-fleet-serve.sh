#!/usr/bin/env bash
# scripts/inky-fleet-serve.sh — Launch wrapper for `inky serve` bound to loopback or an
# operator-specified private-network address with bearer authentication and opt-in recording.
#
# Usage:
#   INKY_BIND=127.0.0.1:8096 INKY_SERVE_KEY=... scripts/inky-fleet-serve.sh [extra inky serve flags...]
#
# Environment overrides:
#   INKY_BIN             Path to inky binary (default: <repo>/target/release/inky)
#   INKY_MODEL           Path to GGUF (default: ~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf)
#   INKY_BIND            Listen address (default: 127.0.0.1:8096)
#   INKY_LANES           Requested lane count (default: 64, the M5 Max profile default)
#   INKY_CTX             Context per lane (default: 131072 on >=32 GiB Macs, 32768 on <32 GiB Macs)
#   INKY_QUEUE           Bounded admission queue depth (default: 128, matching docs/LANE-SWEEP.md)
#   INKY_EFFORT          Default reasoning effort (default: low)
#   INKY_MAX_TOKENS      Default reply token budget (default: 16384)
#   INKY_EXACT           Set to 1 to pass --exact (lossless and fully deterministic; disables --kv4, --sparse-topk, and --kv-stitch; default: 0)
#   INKY_KV4             4-bit WHT + Lloyd-Max KV cache: 1 passes --kv4 (fleet default: 1). 0 is refused outside
#                        INKY_EXACT=1: the 16-bit cache is --exact's (use INKY_EXACT=1)
#   INKY_KV8             Set to 1 to pass --kv8 (8-bit KV cache; default: 0)
#   INKY_KV_MODE         Optional explicit KV mode override: kv8 | kv4 (fp16 is refused outside INKY_EXACT=1; use INKY_EXACT=1)
#   INKY_SPARSE_TOPK     Dynamic WHT-2bit-sketch Top-K blocks (default: 128; set to 0 for --no-sparse-topk)
#   INKY_SPARSE_ANCHORS  Pinned prefix Full blocks with --sparse-topk (default: 16)
#   INKY_SPARSE_MIN_CTX  Minimum sequence length before --sparse-topk activates (default: 65536)
#   INKY_KV_STITCH       Zero-RoPE shifted-span KV stitching: 1 passes --kv-stitch (default: 1), 0 passes --no-kv-stitch
#   INKY_RECORD_CARDS    Set to 1 to record card traffic into <repo>/logs/cards (default: 0, disabled)
#   INKY_RECORD_DIR      Explicit directory for cards-YYYYMMDD.jsonl (enables recording when non-empty)
#   INKY_KEY_ENV         Env var carrying bearer API key (default: INKY_SERVE_KEY)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INKY_BIN=${INKY_BIN:-$REPO_ROOT/target/release/inky}
INKY_MODEL=${INKY_MODEL:-$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf}
INKY_BIND=${INKY_BIND:-127.0.0.1:8096}
INKY_LANES=${INKY_LANES:-64}
if [[ -z "${INKY_CTX:-}" ]]; then
    HW_MEM=$(sysctl -n hw.memsize 2>/dev/null || echo 137438953472)
    if [[ "$HW_MEM" =~ ^[0-9]+$ ]] && (( HW_MEM < 34359738368 )); then
        INKY_CTX=32768
    else
        INKY_CTX=131072
    fi
fi
INKY_QUEUE=${INKY_QUEUE:-128}
INKY_EFFORT=${INKY_EFFORT:-low}
INKY_MAX_TOKENS=${INKY_MAX_TOKENS:-16384}
INKY_EXACT=${INKY_EXACT:-0}
INKY_KV8_WAS_SET=${INKY_KV8+1}
INKY_KV4_WAS_SET=${INKY_KV4+1}
INKY_KV8=${INKY_KV8:-0}
INKY_KV4=${INKY_KV4:-1}
INKY_SPARSE_TOPK_WAS_SET=${INKY_SPARSE_TOPK+1}
INKY_SPARSE_TOPK=${INKY_SPARSE_TOPK:-128}
INKY_SPARSE_ANCHORS=${INKY_SPARSE_ANCHORS:-16}
INKY_SPARSE_MIN_CTX=${INKY_SPARSE_MIN_CTX:-65536}
INKY_KV_STITCH_WAS_SET=${INKY_KV_STITCH+1}
INKY_KV_STITCH=${INKY_KV_STITCH:-1}
INKY_KEY_ENV=${INKY_KEY_ENV:-INKY_SERVE_KEY}

if [[ ! -x "$INKY_BIN" ]]; then
    printf '%s\n' "[fleet-serve] missing executable inky binary at $INKY_BIN" >&2
    exit 2
fi

if [[ -z "${!INKY_KEY_ENV:-}" ]]; then
    printf '%s\n' "[fleet-serve] required key env var $INKY_KEY_ENV is unset or empty" >&2
    exit 2
fi

case "$INKY_EXACT" in
    0 | 1) ;;
    *)
        printf '%s\n' "[fleet-serve] INKY_EXACT must be 0 or 1 (got ${INKY_EXACT})" >&2
        exit 2
        ;;
esac

case "$INKY_KV4" in
    0 | 1) ;;
    *)
        printf '%s\n' "[fleet-serve] INKY_KV4 must be 0 or 1 (got ${INKY_KV4})" >&2
        exit 2
        ;;
esac

case "$INKY_KV8" in
    0 | 1) ;;
    *)
        printf '%s\n' "[fleet-serve] INKY_KV8 must be 0 or 1 (got ${INKY_KV8})" >&2
        exit 2
        ;;
esac

case "$INKY_KV_STITCH" in
    0 | 1) ;;
    *)
        printf '%s\n' "[fleet-serve] INKY_KV_STITCH must be 0 or 1 (got ${INKY_KV_STITCH})" >&2
        exit 2
        ;;
esac

# inky has two modes: the default, and --exact. The 16-bit cache without --exact (the old --fp16) was a third.
FP16_REMOVED="[fleet-serve] the 16-bit K/V cache is --exact's: set INKY_EXACT=1 (INKY_KV4=0 and INKY_KV_MODE=fp16 alone are no longer accepted)"
MODE_ARGS=()
if [[ "$INKY_EXACT" == "1" ]]; then
    if [[ ("${INKY_KV4_WAS_SET:-}" == "1" && "$INKY_KV4" != "0") \
        || ("${INKY_KV8_WAS_SET:-}" == "1" && "$INKY_KV8" != "0") \
        || ("${INKY_KV_MODE:-}" != "" && "${INKY_KV_MODE:-}" != "fp16") \
        || ("${INKY_SPARSE_TOPK_WAS_SET:-}" == "1" && "$INKY_SPARSE_TOPK" != "0") \
        || ("${INKY_KV_STITCH_WAS_SET:-}" == "1" && "$INKY_KV_STITCH" != "0") ]]; then
        printf '%s\n' "[fleet-serve] INKY_EXACT=1 conflicts with non-exact KV/sparse/stitch env overrides" >&2
        exit 2
    fi
    MODE_ARGS=(--exact)
else
    if [[ -n "${INKY_KV_MODE:-}" ]]; then
        case "$INKY_KV_MODE" in
            fp16)
                printf '%s\n' "$FP16_REMOVED" >&2
                exit 2
                ;;
            kv8)
                if [[ ("${INKY_KV4_WAS_SET:-}" == "1" && "$INKY_KV4" != "0") || ("${INKY_KV8_WAS_SET:-}" == "1" && "$INKY_KV8" != "1") ]]; then
                    printf '%s\n' "[fleet-serve] INKY_KV_MODE=kv8 conflicts with INKY_KV8=${INKY_KV8} / INKY_KV4=${INKY_KV4}" >&2
                    exit 2
                fi
                MODE_ARGS+=(--kv8)
                ;;
            kv4)
                if [[ ("${INKY_KV4_WAS_SET:-}" == "1" && "$INKY_KV4" != "1") || ("${INKY_KV8_WAS_SET:-}" == "1" && "$INKY_KV8" != "0") ]]; then
                    printf '%s\n' "[fleet-serve] INKY_KV_MODE=kv4 conflicts with INKY_KV8=${INKY_KV8} / INKY_KV4=${INKY_KV4}" >&2
                    exit 2
                fi
                MODE_ARGS+=(--kv4)
                ;;
            *)
                printf '%s\n' "[fleet-serve] INKY_KV_MODE must be kv8 or kv4 (got ${INKY_KV_MODE})" >&2
                exit 2
                ;;
        esac
    else
        if [[ "$INKY_KV8" == "1" ]]; then
            if [[ "${INKY_KV4_WAS_SET:-}" == "1" && "$INKY_KV4" != "0" ]]; then
                printf '%s\n' "[fleet-serve] INKY_KV4=1 cannot be combined with INKY_KV8=${INKY_KV8}" >&2
                exit 2
            fi
            MODE_ARGS+=(--kv8)
        elif [[ "$INKY_KV4" == "1" ]]; then
            MODE_ARGS+=(--kv4)
        else
            printf '%s\n' "$FP16_REMOVED" >&2
            exit 2
        fi
    fi

    if [[ "$INKY_SPARSE_TOPK" == "0" || "$INKY_SPARSE_TOPK" == "off" ]]; then
        MODE_ARGS+=(--no-sparse-topk)
    else
        MODE_ARGS+=(--sparse-topk "$INKY_SPARSE_TOPK" --sparse-anchors "$INKY_SPARSE_ANCHORS" --sparse-min-ctx "$INKY_SPARSE_MIN_CTX")
    fi

    if [[ "$INKY_KV_STITCH" == "1" ]]; then
        MODE_ARGS+=(--kv-stitch)
    else
        MODE_ARGS+=(--no-kv-stitch)
    fi
fi

RECORD_DIR=""
if [[ -n "${INKY_RECORD_DIR:-}" ]]; then
    RECORD_DIR="$INKY_RECORD_DIR"
else
    case "${INKY_RECORD_CARDS:-0}" in
        0) RECORD_DIR="" ;;
        1) RECORD_DIR="$REPO_ROOT/logs/cards" ;;
        *)
            printf '%s\n' "[fleet-serve] INKY_RECORD_CARDS must be 0 or 1 (got ${INKY_RECORD_CARDS})" >&2
            exit 2
            ;;
    esac
fi

RECORD_ARGS=()
if [[ -n "$RECORD_DIR" ]]; then
    mkdir -p "$RECORD_DIR"
    chmod 700 "$RECORD_DIR"
    RECORD_ARGS=(--record-dir "$RECORD_DIR")
fi

exec "$INKY_BIN" serve \
    -m "$INKY_MODEL" \
    -c "$INKY_CTX" \
    -n "$INKY_MAX_TOKENS" \
    --lanes "$INKY_LANES" \
    --queue "$INKY_QUEUE" \
    --effort "$INKY_EFFORT" \
    --bind "$INKY_BIND" \
    --key-env "$INKY_KEY_ENV" \
    ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} \
    ${RECORD_ARGS[@]+"${RECORD_ARGS[@]}"} \
    "$@"
