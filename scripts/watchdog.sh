#!/bin/bash
# Watchdog for the persistent Qwen4 vLLM container.
#
# Docker's `--restart unless-stopped` policy restarts the container when the
# process exits, but Docker does NOT restart a container that is running yet
# reports `unhealthy`. This loop polls the container state and runs
# `docker restart` when it stays unhealthy (or is exited/dead), with a
# cooldown to avoid restart storms.
#
# Environment (from .env or the caller):
#   WATCHDOG_INTERVAL              seconds between checks (default 30)
#   WATCHDOG_FAILURE_THRESHOLD     consecutive bad checks before restart (default 1)
#   WATCHDOG_RESTART_COOLDOWN      seconds between restarts (default 60)
#   WATCHDOG_RESTART_TIMEOUT       docker stop timeout for restart (default 90)
#   WATCHDOG_ITERATIONS            stop after N checks; 0 = run forever (default 0)
#   WATCHDOG_PID_FILE              pid/lock location (default $STATE_DIR/watchdog.pid)
#   DRY_RUN=1                      print the restart action without running it
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-1x4090}"
WATCHDOG_INTERVAL="${WATCHDOG_INTERVAL:-30}"
WATCHDOG_FAILURE_THRESHOLD="${WATCHDOG_FAILURE_THRESHOLD:-1}"
WATCHDOG_RESTART_COOLDOWN="${WATCHDOG_RESTART_COOLDOWN:-60}"
WATCHDOG_RESTART_TIMEOUT="${WATCHDOG_RESTART_TIMEOUT:-90}"
WATCHDOG_ITERATIONS="${WATCHDOG_ITERATIONS:-0}"
WATCHDOG_PID_FILE="${WATCHDOG_PID_FILE:-$STATE_DIR/watchdog.pid}"
WATCHDOG_LOCK_FILE="${WATCHDOG_LOCK_FILE:-$WATCHDOG_PID_FILE.lock}"

[[ "$WATCHDOG_INTERVAL" =~ ^[0-9]+$ ]] || die "WATCHDOG_INTERVAL must be a non-negative integer"
[[ "$WATCHDOG_FAILURE_THRESHOLD" =~ ^[1-9][0-9]*$ ]] || die "WATCHDOG_FAILURE_THRESHOLD must be a positive integer"
[[ "$WATCHDOG_RESTART_COOLDOWN" =~ ^[0-9]+$ ]] || die "WATCHDOG_RESTART_COOLDOWN must be a non-negative integer"
[[ "$WATCHDOG_RESTART_TIMEOUT" =~ ^[0-9]+$ ]] || die "WATCHDOG_RESTART_TIMEOUT must be a non-negative integer"
[[ "$WATCHDOG_ITERATIONS" =~ ^[0-9]+$ ]] || die "WATCHDOG_ITERATIONS must be a non-negative integer"

mkdir -p "$(dirname "$WATCHDOG_PID_FILE")" "$(dirname "$WATCHDOG_LOCK_FILE")"
if command -v flock >/dev/null 2>&1; then
    exec 9>"$WATCHDOG_LOCK_FILE"
    flock -n 9 || die "another watchdog is already running for $CONTAINER_NAME (lock: $WATCHDOG_LOCK_FILE)"
elif watchdog_running; then
    die "another watchdog is already running for $CONTAINER_NAME (pid: $(watchdog_pid || true))"
fi

sleep_pid=""
cleanup() {
    if [[ -n "${sleep_pid:-}" ]]; then
        kill "$sleep_pid" 2>/dev/null || true
        wait "$sleep_pid" 2>/dev/null || true
        sleep_pid=""
    fi
    if [[ "$(head -n1 "$WATCHDOG_PID_FILE" 2>/dev/null || true)" == "$$" ]]; then
        rm -f "$WATCHDOG_PID_FILE"
    fi
}
trap cleanup EXIT
trap 'exit 0' INT TERM
printf '%s\n' "$$" >"$WATCHDOG_PID_FILE"

read_state() {
    local out
    if ! out="$("$DOCKER_BIN" inspect \
        -f '{{.State.Status}} {{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}} {{.RestartCount}}' \
        "$CONTAINER_NAME" 2>/dev/null)"; then
        printf 'missing none 0\n'
        return 1
    fi
    [[ -n "$out" ]] || out="missing none 0"
    printf '%s\n' "$out"
}

failures=0
restarts=0
last_restart=0
previous=""
iteration=0

log "watchdog started: container=$CONTAINER_NAME interval=${WATCHDOG_INTERVAL}s threshold=$WATCHDOG_FAILURE_THRESHOLD cooldown=${WATCHDOG_RESTART_COOLDOWN}s"

while :; do
    iteration=$((iteration + 1))
    if ! command -v "$DOCKER_BIN" >/dev/null 2>&1; then
        warn "docker binary not available: $DOCKER_BIN"
    else
        state="$(read_state || true)"
        read -r status health restart_count <<<"$state" || true
        [[ -n "${status:-}" ]] || status="missing"
        [[ -n "${health:-}" ]] || health="none"
        [[ "${restart_count:-}" =~ ^[0-9]+$ ]] || restart_count=0

        observation="$status/$health/restarts=$restart_count"
        if [[ "$observation" != "$previous" ]]; then
            log "state: $observation"
            previous="$observation"
        fi

        case "$status" in
            missing)
                failures=0
                ;;
            running)
                if [[ "$health" == "unhealthy" ]]; then
                    failures=$((failures + 1))
                    warn "container $CONTAINER_NAME unhealthy (failure $failures/$WATCHDOG_FAILURE_THRESHOLD)"
                else
                    failures=0
                fi
                ;;
            exited | dead)
                failures=$((failures + 1))
                warn "container $CONTAINER_NAME is $status (failure $failures/$WATCHDOG_FAILURE_THRESHOLD)"
                ;;
            restarting | created)
                failures=0
                ;;
            *)
                failures=0
                ;;
        esac

        if (( failures >= WATCHDOG_FAILURE_THRESHOLD )); then
            now="$(date +%s)"
            since=$((now - last_restart))
            if (( last_restart != 0 && since < WATCHDOG_RESTART_COOLDOWN )); then
                warn "restart cooldown active (${since}s < ${WATCHDOG_RESTART_COOLDOWN}s); skipping"
            elif [[ "${DRY_RUN:-0}" == "1" ]]; then
                log "DRY_RUN: would restart container $CONTAINER_NAME (status=$status health=$health)"
            else
                log "restarting container $CONTAINER_NAME (status=$status health=$health)"
                if "$DOCKER_BIN" restart -t "$WATCHDOG_RESTART_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1; then
                    restarts=$((restarts + 1))
                    last_restart="$now"
                    failures=0
                else
                    warn "restart command failed; will retry"
                fi
            fi
        fi
    fi

    if (( WATCHDOG_ITERATIONS > 0 && iteration >= WATCHDOG_ITERATIONS )); then
        break
    fi
    sleep "$WATCHDOG_INTERVAL" &
    sleep_pid=$!
    wait "$sleep_pid" || true
    sleep_pid=""
done

log "watchdog stopped after $iteration iteration(s); restarts=$restarts"
