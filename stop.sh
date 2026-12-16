#!/bin/bash
# Stop the vLLM container and its watchdog.
# By default the container is stopped and kept (persistent named container) so
# logs/exit state can be inspected; pass --remove (or REMOVE_CONTAINER=1) to
# delete it.
# Usage: ./stop.sh [--remove]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/scripts/lib/common.sh"

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-1x4090}"
REMOVE="${REMOVE_CONTAINER:-0}"
if [[ $# -gt 1 ]]; then
    die "usage: ./stop.sh [--remove]"
fi
if [[ $# -eq 1 ]]; then
    case "$1" in
        --remove) REMOVE=1 ;;
        *) die "usage: ./stop.sh [--remove]" ;;
    esac
fi

stop_watchdog() {
    if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active --quiet "$WATCHDOG_SERVICE" 2>/dev/null; then
        log "stopping systemd user unit $WATCHDOG_SERVICE"
        systemctl --user stop "$WATCHDOG_SERVICE" || true
    fi
    local pid
    if pid="$(watchdog_pid 2>/dev/null)"; then
        log "stopping watchdog (pid $pid)"
        kill "$pid" 2>/dev/null || true
        for _ in $(seq 1 20); do
            kill -0 "$pid" 2>/dev/null || break
            sleep 0.25
        done
        if kill -0 "$pid" 2>/dev/null; then
            warn "watchdog did not exit after SIGTERM; sending SIGKILL"
            kill -9 "$pid" 2>/dev/null || true
        fi
    fi
    rm -f "$WATCHDOG_PID_FILE"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    log "DRY_RUN=1: would stop watchdog (pid file $WATCHDOG_PID_FILE / unit $WATCHDOG_SERVICE) and container $CONTAINER_NAME (remove=$REMOVE)"
    exit 0
fi

stop_watchdog

if ! command -v "$DOCKER_BIN" >/dev/null 2>&1; then
    die "missing command: $DOCKER_BIN"
fi
if ! container_exists "$CONTAINER_NAME"; then
    log "container $CONTAINER_NAME not found; nothing to stop"
    exit 0
fi

log "stopping $CONTAINER_NAME (graceful, timeout 90s)"
"$DOCKER_BIN" stop -t 90 "$CONTAINER_NAME" >/dev/null || true
if [[ "$REMOVE" == "1" ]]; then
    if container_exists "$CONTAINER_NAME"; then
        warn "removing container $CONTAINER_NAME"
        "$DOCKER_BIN" rm -f "$CONTAINER_NAME" >/dev/null || true
    fi
    log "stopped and removed"
else
    if container_running "$CONTAINER_NAME"; then
        warn "container $CONTAINER_NAME is still running; retry or use ./stop.sh --remove"
    else
        log "stopped; container kept for inspection (remove with ./stop.sh --remove)"
    fi
fi
