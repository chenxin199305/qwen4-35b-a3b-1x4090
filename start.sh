#!/bin/bash
# Start vLLM in the background and optionally wait for /health.
# The container is persistent (restart policy unless-stopped) and a background
# watchdog auto-restarts it when it becomes unhealthy. Set START_WATCHDOG=0 to
# skip launching the watchdog (e.g. when systemd/compose manages it).
# Usage: ./start.sh [--wait]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/scripts/lib/common.sh"

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-1x4090}"
HOST="$(host_bind)"
PORT="${PORT:-12345}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    if [[ "${START_WATCHDOG:-1}" == "1" ]]; then
        log "DRY_RUN=1: would start container $CONTAINER_NAME and watchdog"
    else
        log "DRY_RUN=1: would start container $CONTAINER_NAME without watchdog (START_WATCHDOG=0)"
    fi
    DRY_RUN=1 DETACH=1 "$SCRIPT_DIR/scripts/serve.sh"
    exit 0
fi

if container_running "$CONTAINER_NAME"; then
    die "container $CONTAINER_NAME is already running. Use ./stop.sh first."
fi
if container_exists "$CONTAINER_NAME"; then
    warn "removing stale container $CONTAINER_NAME"
    "$DOCKER_BIN" rm -f "$CONTAINER_NAME" >/dev/null
fi

log "starting vLLM container $CONTAINER_NAME"
DETACH=1 "$SCRIPT_DIR/scripts/serve.sh" >/dev/null

if [[ "${START_WATCHDOG:-1}" == "1" ]]; then
    if watchdog_running; then
        log "watchdog already running (pid $(watchdog_pid || true))"
    else
        mkdir -p "$STATE_DIR" "$(dirname "$WATCHDOG_PID_FILE")"
        log "starting watchdog (log: $STATE_DIR/watchdog.log)"
        nohup bash "$SCRIPT_DIR/scripts/watchdog.sh" >>"$STATE_DIR/watchdog.log" 2>&1 </dev/null &
        wd_pid=$!
        sleep 1
        if ! kill -0 "$wd_pid" 2>/dev/null; then
            warn "watchdog exited immediately; check $STATE_DIR/watchdog.log"
            tail -n 20 "$STATE_DIR/watchdog.log" >&2 || true
        elif ! watchdog_running; then
            warn "watchdog process $wd_pid is running but did not publish $WATCHDOG_PID_FILE"
        fi
    fi
else
    log "START_WATCHDOG=0; not starting the watchdog"
fi

if [[ "${1:-}" == "--wait" ]]; then
    log "waiting for http://$HOST:$PORT/health (cold load can take several minutes)"
    consecutive_down=0
    for i in $(seq 1 240); do
        if curl -fsS --max-time 2 "http://$HOST:$PORT/health" >/dev/null 2>&1; then
            log "ready after $((i * 5))s"
            exit 0
        fi
        if ! container_running "$CONTAINER_NAME"; then
            if container_exists "$CONTAINER_NAME"; then
                state="$("$DOCKER_BIN" inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null || true)"
                warn "container not running (state=${state:-unknown}); waiting for Docker restart policy"
                consecutive_down=$((consecutive_down + 1))
                if (( consecutive_down >= 6 )); then
                    "$DOCKER_BIN" logs --tail 100 "$CONTAINER_NAME" >&2 || true
                    die "container has been down for $((consecutive_down * 5))s: state=${state:-unknown}"
                fi
            else
                die "container exited before becoming healthy"
            fi
        else
            consecutive_down=0
        fi
        sleep 5
    done
    "$DOCKER_BIN" logs --tail 120 "$CONTAINER_NAME" >&2 || true
    die "health check timed out; inspect: docker logs $CONTAINER_NAME"
fi
log "started; follow logs with: docker logs -f $CONTAINER_NAME"
log "watchdog log: tail -f $STATE_DIR/watchdog.log (if watchdog enabled)"
