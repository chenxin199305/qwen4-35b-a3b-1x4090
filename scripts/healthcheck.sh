#!/bin/bash
# Health, model list and GPU occupancy.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-1x4090}"
HOST="$(host_bind)"
PORT="${PORT:-12345}"
GPU_ID="${GPU_ID:-4}"
BASE="http://$HOST:$PORT"

log "GET $BASE/health"
curl -fsS --max-time 5 "$BASE/health" && printf '\n'

API_KEY="$(api_key || true)"
AUTH=()
[[ -n "$API_KEY" ]] && AUTH=(-H "Authorization: Bearer $API_KEY")

log "GET $BASE/v1/models"
curl -fsS --max-time 5 "${AUTH[@]}" "$BASE/v1/models" | \
    python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])'

log "GPU $GPU_ID"
nvidia-smi -i "$GPU_ID" --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true

log "container $CONTAINER_NAME"
if command -v "$DOCKER_BIN" >/dev/null 2>&1 && container_exists "$CONTAINER_NAME"; then
    "$DOCKER_BIN" inspect --format \
        'status={{.State.Status}} health={{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} failing_streak={{if .State.Health}}{{.State.Health.FailingStreak}}{{else}}0{{end}} restarts={{.RestartCount}}' \
        "$CONTAINER_NAME"
else
    warn "container $CONTAINER_NAME not found (docker unavailable or not started)"
fi
if watchdog_running; then
    log "watchdog running (pid $(watchdog_pid))"
else
    warn "watchdog not running"
fi
