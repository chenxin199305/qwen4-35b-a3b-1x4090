#!/bin/bash
# Run the official Qwen4 vLLM image on one GPU (default GPU 4), max 2 seqs.
# Foreground by default; set DETACH=1 for `docker run -d`.
# DRY_RUN=1 prints the docker command without starting anything.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
MODEL_DIR="${MODEL_DIR:-/tmp/models/Qwen4-35B-A3B-FP8}"
MODEL_MOUNT="${MODEL_MOUNT:-/models/qwen4}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-1x4090}"
GPU_ID="${GPU_ID:-4}"
BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-12345}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"
ALLOW_INSECURE="${ALLOW_INSECURE:-0}"
TP_SIZE="${TP_SIZE:-1}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.94}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_e4m3}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
MTP_K="${MTP_K:-3}"
WATERMARK="${WATERMARK:-0.05}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-4096}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-1}"
DISABLE_FLASHINFER_AUTOTUNE="${DISABLE_FLASHINFER_AUTOTUNE:-1}"
SHM_SIZE="${SHM_SIZE:-16g}"
RESTART_POLICY="${RESTART_POLICY:-unless-stopped}"
HEALTH_INTERVAL="${HEALTH_INTERVAL:-30s}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-10s}"
HEALTH_RETRIES="${HEALTH_RETRIES:-3}"
HEALTH_START_PERIOD="${HEALTH_START_PERIOD:-1200s}"
CONTAINER_PORT="8000"

# ---- config validation ----------------------------------------------------
[[ "$TP_SIZE" == "1" ]] || die "this 1-card recipe requires TP_SIZE=1 (got $TP_SIZE)"
[[ "$MAX_NUM_SEQS" =~ ^[1-9][0-9]*$ ]] || die "MAX_NUM_SEQS must be a positive integer"
if (( MAX_NUM_SEQS > 2 )); then
    die "this profile is tuned for at most 2 concurrent sequences (MAX_NUM_SEQS=$MAX_NUM_SEQS)"
fi
[[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] || die "MAX_MODEL_LEN must be a positive integer"
if (( MAX_MODEL_LEN > 1048576 )); then
    die "MAX_MODEL_LEN=$MAX_MODEL_LEN exceeds the model's native 1,048,576 tokens"
fi
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT >= 1 && PORT <= 65535 )) || die "invalid PORT: $PORT"
[[ "$GPU_ID" =~ ^[0-9]+$ ]] || die "GPU_ID must be a numeric index (got $GPU_ID)"
[[ "$MTP_K" =~ ^[0-4]$ ]] || die "MTP_K must be 0, 1, 2, 3 or 4"
case "$RESTART_POLICY" in
    unless-stopped | always | on-failure | no) ;;
    *) die "unsupported RESTART_POLICY=$RESTART_POLICY (use unless-stopped)" ;;
esac
for _duration in "$HEALTH_INTERVAL" "$HEALTH_TIMEOUT" "$HEALTH_START_PERIOD"; do
    [[ "$_duration" =~ ^[1-9][0-9]*[smh]$ ]] || die "invalid healthcheck duration: $_duration"
done
[[ "$HEALTH_RETRIES" =~ ^[1-9][0-9]*$ ]] || die "HEALTH_RETRIES must be a positive integer"
case "$KV_CACHE_DTYPE" in
    fp8 | fp8_e4m3 | fp8_e5m2) ;;
    nvfp4)
        die "nvfp4 KV cache needs Blackwell (SM100+); RTX 4090 is Ada SM89, use fp8_e4m3"
        ;;
    *) die "unsupported KV_CACHE_DTYPE=$KV_CACHE_DTYPE for Ada; use fp8_e4m3" ;;
esac

API_KEY="$(api_key || true)"
validate_bind_auth "$API_KEY"

# ---- runtime preflight ----------------------------------------------------
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    require_cmd "$DOCKER_BIN"
    "$DOCKER_BIN" info >/dev/null 2>&1 || die "Docker daemon is not reachable (need docker daemon + NVIDIA container runtime)"
    require_cmd nvidia-smi
    need_dir "$MODEL_DIR"
    need_file "$MODEL_DIR/config.json"
    if ! nvidia-smi -i "$GPU_ID" >/dev/null 2>&1; then
        die "GPU $GPU_ID not found (check GPU_ID; nvidia-smi -L)"
    fi
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_ID")"
    if (( used > 4096 )); then
        die "GPU $GPU_ID is busy (${used} MiB used); stop the other process or change GPU_ID"
    fi
    if port_in_use "$PORT"; then
        die "host port $PORT is already in use"
    fi
    if container_exists "$CONTAINER_NAME"; then
        die "container $CONTAINER_NAME already exists; run ./stop.sh or change CONTAINER_NAME"
    fi
fi

# ---- vLLM flags -----------------------------------------------------------
VLLM_ARGS=(
    --model "$MODEL_MOUNT"
    --served-model-name "$SERVED_MODEL_NAME"
    --host 0.0.0.0 --port "$CONTAINER_PORT"
    --trust-remote-code
    --tensor-parallel-size "$TP_SIZE"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
    --watermark "$WATERMARK"
    --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD"
    --kv-cache-dtype "$KV_CACHE_DTYPE"
    --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
    --enable-auto-tool-choice
    --reasoning-parser qwen4
    --tool-call-parser qwen4
)
[[ "$ENABLE_PREFIX_CACHING" == "1" ]] && VLLM_ARGS+=(--enable-prefix-caching)
[[ "$ASYNC_SCHEDULING" == "1" ]] && VLLM_ARGS+=(--async-scheduling)
[[ "$DISABLE_FLASHINFER_AUTOTUNE" == "1" ]] && VLLM_ARGS+=(--disable-flashinfer-autotune)
if (( MTP_K > 0 )); then
    VLLM_ARGS+=(
        --speculative-config
        "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP_K,\"index_share_for_mtp_iteration\":true}"
    )
fi

# ---- docker args ----------------------------------------------------------
HEALTHCHECK_CMD="python3 -c \"import sys,urllib.request; r=urllib.request.urlopen('http://127.0.0.1:${CONTAINER_PORT}/health',timeout=4); sys.exit(0 if r.status==200 else 1)\""
DOCKER_ARGS=(
    run --name "$CONTAINER_NAME"
    --restart "$RESTART_POLICY"
    --gpus "\"device=${GPU_ID}\""
    --ipc=host
    --shm-size "$SHM_SIZE"
    -p "${BIND_HOST}:${PORT}:${CONTAINER_PORT}"
    -v "${MODEL_DIR}:${MODEL_MOUNT}:ro"
    --health-cmd "$HEALTHCHECK_CMD"
    --health-interval "$HEALTH_INTERVAL"
    --health-timeout "$HEALTH_TIMEOUT"
    --health-retries "$HEALTH_RETRIES"
    --health-start-period "$HEALTH_START_PERIOD"
    -e VLLM_PLE_CPU_OFFLOAD=1
    -e VLLM_USE_FLASHINFER_SAMPLER=0
    -e VLLM_USE_RUST_FRONTEND=0
    -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
)
[[ -n "$API_KEY" ]] && DOCKER_ARGS+=(-e "VLLM_API_KEY=$API_KEY")
[[ "${DETACH:-0}" == "1" ]] && DOCKER_ARGS+=(-d)

CMD=("$DOCKER_BIN" "${DOCKER_ARGS[@]}" "$IMAGE" "${VLLM_ARGS[@]}")

log "image=$IMAGE gpu=$GPU_ID tp=$TP_SIZE max-num-seqs=$MAX_NUM_SEQS max-model-len=$MAX_MODEL_LEN util=$GPU_MEM_UTIL mtp=$MTP_K restart=$RESTART_POLICY"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${CMD[@]}" | sed -E 's/(VLLM_API_KEY=)[^ ]+/\1<redacted>/g'
    printf '\n'
    exit 0
fi
log "starting container $CONTAINER_NAME on http://$BIND_HOST:$PORT"
exec "${CMD[@]}"
