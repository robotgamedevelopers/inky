#!/usr/bin/env bash
# scripts/inky-fleet-serve.sh — Launch wrapper for `inky serve` bound to loopback or an
# operator-specified private-network address with bearer authentication and opt-in recording.
#
# Usage:
#   INKY_BIND=127.0.0.1:8096 INKY_SERVE_KEY=... scripts/inky-fleet-serve.sh [extra inky serve flags...]
#
# Environment overrides:
#   INKY_BIN           Path to inky binary (default: <repo>/target/release/inky)
#   INKY_MODEL         Path to GGUF (default: ~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf)
#   INKY_BIND          Listen address (default: 127.0.0.1:8096)
#   INKY_LANES         Requested lane count (default: 64, the M5 Max profile default)
#   INKY_CTX           Context per lane (default: 16384)
#   INKY_QUEUE         Bounded admission queue depth (default: 128, matching docs/LANE-SWEEP.md)
#   INKY_EFFORT        Default reasoning effort (default: low, matching docs/LANE-SWEEP.md)
#   INKY_MAX_TOKENS    Default reply token budget (default: 8192, must be < INKY_CTX)
#   INKY_KV8           Set to 1 to pass --kv8 (8-bit KV cache; fleet default: 1); set to 0 for exact FP16
#   INKY_KV4           Opt-in 4-bit WHT + Lloyd-Max KV cache: set to 1 to pass --kv4 (default: 0; INKY_KV8=1 remains fleet default until full replay sweep)
#   INKY_KV_MODE       Optional explicit KV mode override: fp16 | kv8 | kv4
#   INKY_RECORD_CARDS  Set to 1 to record card traffic into <repo>/logs/cards (default: 0, disabled)
#   INKY_RECORD_DIR    Explicit directory for cards-YYYYMMDD.jsonl (enables recording when non-empty)
#   INKY_KEY_ENV       Env var carrying bearer API key (default: INKY_SERVE_KEY)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INKY_BIN=${INKY_BIN:-$REPO_ROOT/target/release/inky}
INKY_MODEL=${INKY_MODEL:-$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf}
INKY_BIND=${INKY_BIND:-127.0.0.1:8096}
INKY_LANES=${INKY_LANES:-64}
INKY_CTX=${INKY_CTX:-16384}
INKY_QUEUE=${INKY_QUEUE:-128}
INKY_EFFORT=${INKY_EFFORT:-low}
INKY_MAX_TOKENS=${INKY_MAX_TOKENS:-8192}
INKY_KV8_WAS_SET=${INKY_KV8+1}
INKY_KV4_WAS_SET=${INKY_KV4+1}
INKY_KV8=${INKY_KV8:-1}
INKY_KV4=${INKY_KV4:-0}
INKY_KEY_ENV=${INKY_KEY_ENV:-INKY_SERVE_KEY}

if [[ ! -x "$INKY_BIN" ]]; then
    printf '%s\n' "[fleet-serve] missing executable inky binary at $INKY_BIN" >&2
    exit 2
fi

if [[ -z "${!INKY_KEY_ENV:-}" ]]; then
    printf '%s\n' "[fleet-serve] required key env var $INKY_KEY_ENV is unset or empty" >&2
    exit 2
fi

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

KV8_ARGS=()
if [[ -n "${INKY_KV_MODE:-}" ]]; then
    case "$INKY_KV_MODE" in
        fp16)
            if [[ ("${INKY_KV4_WAS_SET:-}" == "1" && "$INKY_KV4" != "0") || ("${INKY_KV8_WAS_SET:-}" == "1" && "$INKY_KV8" != "0") ]]; then
                printf '%s\n' "[fleet-serve] INKY_KV_MODE=fp16 conflicts with INKY_KV8=${INKY_KV8} / INKY_KV4=${INKY_KV4}" >&2
                exit 2
            fi
            KV8_ARGS=()
            ;;
        kv8)
            if [[ ("${INKY_KV4_WAS_SET:-}" == "1" && "$INKY_KV4" != "0") || ("${INKY_KV8_WAS_SET:-}" == "1" && "$INKY_KV8" != "1") ]]; then
                printf '%s\n' "[fleet-serve] INKY_KV_MODE=kv8 conflicts with INKY_KV8=${INKY_KV8} / INKY_KV4=${INKY_KV4}" >&2
                exit 2
            fi
            KV8_ARGS=(--kv8)
            ;;
        kv4)
            if [[ ("${INKY_KV4_WAS_SET:-}" == "1" && "$INKY_KV4" != "1") || ("${INKY_KV8_WAS_SET:-}" == "1" && "$INKY_KV8" != "0") ]]; then
                printf '%s\n' "[fleet-serve] INKY_KV_MODE=kv4 conflicts with INKY_KV8=${INKY_KV8} / INKY_KV4=${INKY_KV4}" >&2
                exit 2
            fi
            KV8_ARGS=(--kv4)
            ;;
        *)
            printf '%s\n' "[fleet-serve] INKY_KV_MODE must be fp16, kv8, or kv4 (got ${INKY_KV_MODE})" >&2
            exit 2
            ;;
    esac
else
    if [[ "$INKY_KV4" == "1" ]]; then
        if [[ "${INKY_KV8_WAS_SET:-}" == "1" && "$INKY_KV8" != "0" ]]; then
            printf '%s\n' "[fleet-serve] INKY_KV4=1 cannot be combined with INKY_KV8=${INKY_KV8}" >&2
            exit 2
        fi
        KV8_ARGS=(--kv4)
    elif [[ "$INKY_KV8" == "1" ]]; then
        KV8_ARGS=(--kv8)
    else
        KV8_ARGS=()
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
    ${KV8_ARGS[@]+"${KV8_ARGS[@]}"} \
    ${RECORD_ARGS[@]+"${RECORD_ARGS[@]}"} \
    "$@"
