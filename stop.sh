#!/bin/bash
# Stop and remove the vLLM container started by start.sh.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/scripts/lib/common.sh"

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-1x4090}"

if ! command -v docker >/dev/null 2>&1; then
    die "missing command: docker"
fi
if ! container_exists "$CONTAINER_NAME"; then
    log "container $CONTAINER_NAME not found; nothing to stop"
    exit 0
fi

log "stopping $CONTAINER_NAME (graceful, timeout 90s)"
docker stop -t 90 "$CONTAINER_NAME" >/dev/null || true
if container_exists "$CONTAINER_NAME"; then
    warn "container still present; removing"
    docker rm -f "$CONTAINER_NAME" >/dev/null || true
fi
log "stopped"
