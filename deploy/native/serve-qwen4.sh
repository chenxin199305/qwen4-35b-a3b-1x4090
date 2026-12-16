#!/bin/bash
# Native (non-Docker) vLLM launcher for Qwen4-35B-A3B-FP8 on one GPU (default 4).
# Loads ${QWEN4_HOME}/.env (or QWEN4_ENV_FILE); caller env overrides .env.
# DRY_RUN=1 prints the effective command without starting vLLM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QWEN4_HOME="${QWEN4_HOME:-$(cd "$SCRIPT_DIR/.." && pwd)}"
ENV_FILE="${QWEN4_ENV_FILE:-$QWEN4_HOME/.env}"

if [[ -r "$ENV_FILE" ]]; then
    declare -A _caller_env=()
    while IFS= read -r _name; do
        [[ "$_name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
        _caller_env["$_name"]="${!_name}"
    done < <(compgen -e)
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
    if (( ${#_caller_env[@]} > 0 )); then
        for _name in "${!_caller_env[@]}"; do
            printf -v "$_name" '%s' "${_caller_env[$_name]}"
            export "$_name"
        done
    fi
    unset _name _caller_env
fi

die() { printf '!! %s\n' "$*" >&2; exit 1; }

VENV="${VENV:-/tmp/qwen4-vllm-venv}"
MODEL_PATH="${MODEL_PATH:-/tmp/models/Qwen4-35B-A3B-FP8}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-12345}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.94}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
WATERMARK="${WATERMARK:-0.05}"
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-4096}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_e4m3}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
MTP_K="${MTP_K:-3}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-1}"
DISABLE_FLASHINFER_AUTOTUNE="${DISABLE_FLASHINFER_AUTOTUNE:-1}"
VLLM_PLE_CPU_OFFLOAD="${VLLM_PLE_CPU_OFFLOAD:-1}"
VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-0}"
VLLM_ALLOW_LONG_MAX_MODEL_LEN="${VLLM_ALLOW_LONG_MAX_MODEL_LEN:-1}"
ALLOW_INSECURE="${ALLOW_INSECURE:-0}"

# ---- config validation ----------------------------------------------------
[[ "$TENSOR_PARALLEL_SIZE" == "1" ]] || die "this 1-GPU recipe requires TENSOR_PARALLEL_SIZE=1 (got $TENSOR_PARALLEL_SIZE)"
[[ "$MAX_NUM_SEQS" =~ ^[1-9][0-9]*$ ]] || die "MAX_NUM_SEQS must be a positive integer"
if (( MAX_NUM_SEQS > 2 )); then
    die "this profile is tuned for at most 2 concurrent sequences (MAX_NUM_SEQS=$MAX_NUM_SEQS)"
fi
[[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || die "MAX_MODEL_LEN must be a positive integer"
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT >= 1 && PORT <= 65535 )) || die "invalid PORT: $PORT"
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || die "CUDA_VISIBLE_DEVICES must be a single GPU index (got $CUDA_VISIBLE_DEVICES)"
[[ "$MTP_K" =~ ^[0-4]$ ]] || die "MTP_K must be 0, 1, 2, 3 or 4"
case "$KV_CACHE_DTYPE" in
    fp8 | fp8_e4m3 | fp8_e5m2) ;;
    nvfp4)
        die "nvfp4 KV cache needs Blackwell (SM100+); RTX 4090 is Ada SM89, use fp8_e4m3"
        ;;
    *) die "unsupported KV_CACHE_DTYPE=$KV_CACHE_DTYPE for Ada; use fp8_e4m3" ;;
esac

if [[ -n "${API_KEY_FILE:-}" ]]; then
    [[ -r "$API_KEY_FILE" ]] || die "API_KEY_FILE is not readable: $API_KEY_FILE"
    VLLM_API_KEY="$(head -n1 "$API_KEY_FILE")"
fi
if [[ "$BIND_HOST" != "127.0.0.1" && "$BIND_HOST" != "localhost" && -z "${VLLM_API_KEY:-}" && "$ALLOW_INSECURE" != "1" ]]; then
    die "refusing to bind $BIND_HOST without an API key; set API_KEY_FILE or ALLOW_INSECURE=1"
fi

# ---- runtime preflight (skipped for DRY_RUN) ------------------------------
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    [[ -x "$VENV/bin/vllm" ]] || die "vLLM executable not found: $VENV/bin/vllm"
    [[ -f "$MODEL_PATH/config.json" ]] || die "model config not found: $MODEL_PATH/config.json"
fi

export CUDA_VISIBLE_DEVICES CUDA_HOME
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export VLLM_PLE_CPU_OFFLOAD VLLM_USE_FLASHINFER_SAMPLER VLLM_USE_RUST_FRONTEND VLLM_ALLOW_LONG_MAX_MODEL_LEN
export PYTHONUNBUFFERED=1
if [[ -n "${VLLM_API_KEY:-}" ]]; then
    export VLLM_API_KEY
fi

SPEC_CONFIG="{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_K},\"index_share_for_mtp_iteration\":true}"
ARGS=(
    --model "$MODEL_PATH"
    --served-model-name "$SERVED_MODEL_NAME"
    --host "$BIND_HOST" --port "$PORT"
    --trust-remote-code
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --watermark "$WATERMARK"
    --long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD"
    --kv-cache-dtype "$KV_CACHE_DTYPE"
    --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
    --enable-auto-tool-choice
    --reasoning-parser qwen4
    --tool-call-parser qwen4
)
[[ "$ENABLE_PREFIX_CACHING" == "1" ]] && ARGS+=(--enable-prefix-caching)
[[ "$ASYNC_SCHEDULING" == "1" ]] && ARGS+=(--async-scheduling)
[[ "$DISABLE_FLASHINFER_AUTOTUNE" == "1" ]] && ARGS+=(--disable-flashinfer-autotune)
if [[ "$MTP_K" != "0" ]]; then
    ARGS+=(--speculative-config "$SPEC_CONFIG")
fi

CMD=("$VENV/bin/vllm" serve "${ARGS[@]}")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q CUDA_HOME=%q VLLM_PLE_CPU_OFFLOAD=%q VLLM_USE_FLASHINFER_SAMPLER=%q VLLM_USE_RUST_FRONTEND=%q VLLM_ALLOW_LONG_MAX_MODEL_LEN=%q' \
        "$CUDA_VISIBLE_DEVICES" "$CUDA_HOME" "$VLLM_PLE_CPU_OFFLOAD" "$VLLM_USE_FLASHINFER_SAMPLER" "$VLLM_USE_RUST_FRONTEND" "$VLLM_ALLOW_LONG_MAX_MODEL_LEN"
    [[ -n "${VLLM_API_KEY:-}" ]] && printf ' VLLM_API_KEY=<redacted>'
    printf ' '
    printf '%q ' "${CMD[@]}"
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
