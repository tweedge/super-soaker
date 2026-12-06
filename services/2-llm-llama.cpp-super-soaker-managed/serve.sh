#!/bin/bash
# super-soaker LLM service (native): configure + launch llama-server, self-test, serve.
# One shipped model: LFM3-1.7B (QAD-Q4_0) + its DSpark-Q8_0 drafter, with
# draft-dspark,ngram-mod speculative decoding. There is no profile switch;
# environment overrides remain a tuning knob but the stack itself is fixed.
set -uo pipefail

log() { echo "[super-soaker-llm] $*"; }

# ---- configuration (env) ----------------------------------------------------
PORT="${PORT:-8080}"
HOST="${HOST:-0.0.0.0}"
SPEC="${SPEC:-auto}"              # auto|on|off
THREADS="${THREADS:-$(nproc)}"
N_BATCH="${N_BATCH:-1024}"        # logical batch (prefill chunk)
UBATCH="${UBATCH:-256}"           # physical batch — bounds CUDA workspace peak
KV_TYPE="${KV_TYPE:-q8_0}"        # KV cache type (f16 = 0.5GiB @32k, q8_0 = 0.25GiB)
CACHE_REUSE="${CACHE_REUSE:-256}"
PRIO="${PRIO:-2}"                  # 2 = high (prio sweep: all levels equal on this box)
API_KEY="${API_KEY:-}"
API_KEY_FILE="${API_KEY_FILE:-}"
SELF_TEST="${SELF_TEST:-on}"
SELF_TEST_STRICT="${SELF_TEST_STRICT:-off}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SLOT_SAVE_PATH="${SLOT_SAVE_PATH:-}"
LLAMA_BIN="${LLAMA_BIN:-/opt/super-soaker/llama.cpp/bin/llama-server}"
SELFTEST="${SELFTEST:-/opt/super-soaker/services/2-llm-llama.cpp-super-soaker-managed/selftest.py}"
# required wrap-up, injected before the end-of-thinking tag when the reasoning
# budget force-closes thinking (llama-server --reasoning-budget-message); a
# bare mid-thought cut otherwise dumps the ragged draft tail into the reply
REASONING_BUDGET_MESSAGE="${REASONING_BUDGET_MESSAGE:-[budget reached — answer briefly in spoken form]}"

# ---- model (single shipped configuration) -----------------------------------
# LFM3-1.7B is Liquid's tri-hybrid text model (24 layers: 13 gated short
# convolutions, 5 sliding-window + 6 global attention), reasoning-on by default.
# QAD-Q4_0 is LiquidAI's official quant-aware 4-bit build and measured best on
# the frozen battery among QAD-Q4_0/Q4_K_M/Q5_K_M/Q6_K/Q8_0; F16 does not fit
# with STT+TTS resident. Speculation is draft-dspark + ngram-mod:
#   * draft-dspark uses the community DSpark-Q8_0 drafter (rasyosef/LFM3-1.7B-
#     DSpark-GGUF). On the quantized target its acceptance is ~2.1-2.9 tokens/
#     step, so it is warm-path profit on novel prompts but flat on cold traffic.
#   * ngram-mod carries HA's templated tool-JSON/phrasing where the drafter
#     drifts, and is quality-neutral. Comma-combined they measured ~97 tok/s
#     warm vs ~85 for ngram-mod alone (PERFORMANCE.md).
# REASONING_BUDGET=160 keeps the thinking pass inside the battery's answer
# budget — LFM3 always thinks first, and a budget at or above the caller's
# max_tokens truncates the answer instead of landing the wrap-up. The LFM3
# short-conv/recurrent state makes llama.cpp disable mid-prompt --cache-reuse
# ("not supported by this context"); plain LCP prefix reuse still works, which
# is what the HA warm path relies on (measured: a follow-up turn reused 749 of
# 1008 prompt tokens, 238 ms prefill).
# Explicit env overrides (MODEL_PATH, DRAFT_PATH, CTX, etc.) still win.
M=/var/lib/super-soaker/models
MODEL_PATH="${MODEL_PATH:-$M/LFM3-1.7B-QAD-Q4_0.gguf}"
DRAFT_PATH="${DRAFT_PATH:-$M/LFM3-1.7B-DSpark-Q8_0.gguf}"
CTX="${CTX:-16384}"
REASONING_BUDGET="${REASONING_BUDGET:-160}"
SPEC_TYPE="${SPEC_TYPE:-draft-dspark,ngram-mod}"
SPEC_N_MAX="${SPEC_N_MAX:-7}"
SPEC_EXTRA="${SPEC_EXTRA:-}"
ALIAS="${ALIAS:-$(basename "$MODEL_PATH" .gguf)}"

if [ ! -x "$LLAMA_BIN" ]; then
    log "ERROR: llama-server not found: $LLAMA_BIN"; exit 1
fi
if [ ! -f "$MODEL_PATH" ]; then
    log "ERROR: model not found: $MODEL_PATH"; exit 1
fi

if [ -n "$API_KEY_FILE" ] && [ -f "$API_KEY_FILE" ]; then
    API_KEY="$(cat "$API_KEY_FILE")"
fi

# ---- assemble llama-server command -----------------------------------------
CMD=("$LLAMA_BIN"
    -m "$MODEL_PATH"
    -ngl 99
    -c "$CTX"
    -np 1                     # single slot: required for LFM2 short-conv state (issue #29002)
    -t "$THREADS"
    -fa on
    -b "$N_BATCH"
    -ub "$UBATCH"
    -ctk "$KV_TYPE"
    -ctv "$KV_TYPE"
    --host "$HOST"
    --port "$PORT"
    --alias "$ALIAS"
    --jinja                   # chat template + tool calling
    --cache-reuse "$CACHE_REUSE"
    --metrics
)

# Speculative decoding comes in two shapes:
#   * draft-model modes (draft-dspark, draft-dflash, ...) need -md DRAFT_PATH
#   * drafter-free modes (ngram-mod, ngram-cache) run without any draft file
# The shipped configuration comma-combines both: draft-dspark (LFM3 DSpark
# drafter) + ngram-mod. --spec-draft-n-max applies to the draft path; the
# ngram block size is passed as --spec-ngram-mod-n-max from SPEC_N_MAX below.
case "${SPEC_TYPE:-draft-dspark}" in
    *draft-*) SPEC_NEEDS_DRAFT=1 ;;   # draft-dspark / draft-dflash / draft-...
    *)        SPEC_NEEDS_DRAFT=0 ;;   # ngram-mod / ngram-cache (drafter-free)
esac
USE_SPEC=0
case "$SPEC" in
    on)  USE_SPEC=1 ;;
    off) USE_SPEC=0 ;;
    auto)
        if [ "$SPEC_NEEDS_DRAFT" = "1" ] && [ -n "$DRAFT_PATH" ] && [ -f "$DRAFT_PATH" ]; then
            USE_SPEC=1
        elif [ "$SPEC_NEEDS_DRAFT" = "0" ] && [ -n "$SPEC_TYPE" ]; then
            USE_SPEC=1
        else
            USE_SPEC=0
        fi ;;
esac
if [ "$USE_SPEC" = "1" ]; then
    if [ "$SPEC_NEEDS_DRAFT" = "1" ]; then
        if [ ! -f "$DRAFT_PATH" ]; then
            log "ERROR: SPEC=$SPEC but draft not found: $DRAFT_PATH"; exit 1
        fi
        CMD+=(-md "$DRAFT_PATH"
              --spec-type "${SPEC_TYPE:-draft-dspark}"
              --spec-draft-n-max "${SPEC_N_MAX:-7}"
              --spec-draft-n-min 0)
        # comma-combined ngram-mod path shares SPEC_N_MAX as its block size
        case "${SPEC_TYPE:-}" in
            *ngram-mod*) CMD+=(--spec-ngram-mod-n-max "$SPEC_N_MAX") ;;
        esac
    else
        CMD+=(--spec-type "${SPEC_TYPE}")
        if [ -n "${SPEC_N_MAX:-}" ]; then
            CMD+=(--spec-ngram-mod-n-max "$SPEC_N_MAX")
        fi
    fi
    if [ -n "${SPEC_EXTRA:-}" ]; then
        # shellcheck disable=SC2206
        SPEC_EXTRA_ARR=($SPEC_EXTRA)
        CMD+=("${SPEC_EXTRA_ARR[@]}")
    fi
    log "speculative decoding: ON (type: ${SPEC_TYPE:-draft-dspark}${DRAFT_PATH:+, draft: $DRAFT_PATH})"
else
    log "speculative decoding: OFF"
fi

if [ -n "$REASONING_BUDGET" ]; then
    case "$REASONING_BUDGET" in
        off) CMD+=(-rea off) ;;
        auto) CMD+=(-rea auto) ;;
        on) CMD+=(-rea on) ;;
        *)
            CMD+=(--reasoning-budget "$REASONING_BUDGET")
            if [ "$REASONING_BUDGET" -gt 0 ] 2>/dev/null; then
                CMD+=(--reasoning-budget-message "$REASONING_BUDGET_MESSAGE")
            fi
            ;;
    esac
fi

if [ -n "${TEMPLATE_FILE:-}" ]; then
    if [ -f "$TEMPLATE_FILE" ]; then
        CMD+=(--chat-template-file "$TEMPLATE_FILE")
        log "chat template override: $TEMPLATE_FILE"
    else
        log "ERROR: TEMPLATE_FILE not found: $TEMPLATE_FILE"; exit 1
    fi
fi
if [ -n "${REASONING_FORMAT:-}" ]; then CMD+=(--reasoning-format "$REASONING_FORMAT"); fi

if [ -n "$PRIO" ]; then CMD+=(--prio "$PRIO"); fi
if [ -n "$API_KEY" ]; then CMD+=(--api-key "$API_KEY"); fi
if [ -n "$SLOT_SAVE_PATH" ]; then CMD+=(--slot-save-path "$SLOT_SAVE_PATH"); fi
if [ -n "$EXTRA_ARGS" ]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=($EXTRA_ARGS)
    CMD+=("${EXTRA_ARR[@]}")
fi

log "model:  $MODEL_PATH"
log "ctx:    $CTX  threads: $THREADS  port: $PORT"
log "cmd:    ${CMD[*]}"

# ---- launch -----------------------------------------------------------------
"${CMD[@]}" &
SERVER_PID=$!
trap 'log "shutting down"; kill $SERVER_PID 2>/dev/null; exit 0' TERM INT

# wait for /health
log "waiting for server health..."
for i in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        log "server healthy after ${i}s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        log "ERROR: llama-server exited during startup"; exit 1
    fi
    sleep 1
done

# ---- self-test --------------------------------------------------------------
if [ "$SELF_TEST" = "on" ]; then
    log "running end-to-end self-test..."
    if python3 "$SELFTEST" --base-url "http://127.0.0.1:${PORT}" \
            --model "$ALIAS" --out /tmp/super-soaker-llm-selftest.json; then
        log "self-test PASSED"
    else
        log "self-test FAILED"
        if [ "$SELF_TEST_STRICT" = "on" ]; then
            log "SELF_TEST_STRICT=on -> exiting"
            kill $SERVER_PID 2>/dev/null
            exit 1
        fi
    fi
else
    log "self-test disabled (SELF_TEST=$SELF_TEST)"
fi

log "ready — OpenAI-compatible API on http://${HOST}:${PORT}/v1"
wait $SERVER_PID