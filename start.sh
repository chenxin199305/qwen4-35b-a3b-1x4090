#!/bin/bash
# Start vLLM in the background and optionally wait for /health.
# Usage: ./start.sh [--wait]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/scripts/lib/common.sh"

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-1x4090}"
HOST="$(host_bind)"
PORT="${PORT:-12345}"

if container_running "$CONTAINER_NAME"; then
    die "container $CONTAINER_NAME is already running. Use ./stop.sh first."
fi
if container_exists "$CONTAINER_NAME"; then
    warn "removing stale container $CONTAINER_NAME"
    docker rm -f "$CONTAINER_NAME" >/dev/null
fi

log "starting vLLM container $CONTAINER_NAME"
DETACH=1 "$SCRIPT_DIR/scripts/serve.sh" >/dev/null

if [[ "${1:-}" == "--wait" ]]; then
    log "waiting for http://$HOST:$PORT/health (cold load can take several minutes)"
    for i in $(seq 1 240); do
        if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
            log "ready after $((i * 5))s"
            exit 0
        fi
        if ! container_running "$CONTAINER_NAME"; then
            docker logs --tail 100 "$CONTAINER_NAME" >&2 || true
            die "container exited before becoming healthy"
        fi
        sleep 5
    done
    docker logs --tail 120 "$CONTAINER_NAME" >&2 || true
    die "health check timed out; inspect: docker logs $CONTAINER_NAME"
fi
log "started; follow logs with: docker logs -f $CONTAINER_NAME"
