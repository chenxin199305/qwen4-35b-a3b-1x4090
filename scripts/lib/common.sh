#!/bin/bash
# Shared helpers. Source from scripts; do not execute directly.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${ENV_FILE:-$REPO_DIR/.env}"

if [[ -f "$ENV_FILE" ]]; then
    # Caller-supplied environment variables (e.g. START_WATCHDOG=0 ./start.sh)
    # take precedence over values in .env.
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

DOCKER_BIN="${DOCKER_BIN:-docker}"
LOG_DIR="${LOG_DIR:-${HOME:-/tmp}/.local/state/qwen4-35b-a3b-1x4090}"
STATE_DIR="${STATE_DIR:-$LOG_DIR}"
WATCHDOG_PID_FILE="${WATCHDOG_PID_FILE:-$STATE_DIR/watchdog.pid}"
WATCHDOG_SERVICE="${WATCHDOG_SERVICE:-qwen4-watchdog.service}"

log()  { printf '\n==> %s\n' "$*"; }
warn() { printf '!! %s\n' "$*" >&2; }
die()  { printf '!! %s\n' "$*" >&2; exit 1; }

require_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "missing command: $1"
}

need_file() { [[ -e "$1" ]] || die "missing file: $1"; }
need_dir()  { [[ -d "$1" ]] || die "missing directory: $1"; }

host_bind() {
    local host="${BIND_HOST:-127.0.0.1}"
    [[ "$host" == "0.0.0.0" ]] && host="127.0.0.1"
    printf '%s\n' "$host"
}

api_key() {
    if [[ -n "${API_KEY_FILE:-}" ]]; then
        [[ -r "$API_KEY_FILE" ]] || die "API_KEY_FILE is not readable: $API_KEY_FILE"
        head -n1 "$API_KEY_FILE"
    elif [[ -n "${VLLM_API_KEY:-}" ]]; then
        printf '%s\n' "$VLLM_API_KEY"
    fi
}

validate_bind_auth() {
    local key="${1:-}"
    local host="${BIND_HOST:-127.0.0.1}"
    if [[ "$host" != "127.0.0.1" && "$host" != "localhost" && -z "$key" && "${ALLOW_INSECURE:-0}" != "1" ]]; then
        die "refusing to bind $host without an API key; set API_KEY_FILE or ALLOW_INSECURE=1"
    fi
}

port_in_use() {
    local port="$1"
    if command -v ss >/dev/null 2>&1; then
        ss -ltn "sport = :$port" 2>/dev/null | grep -q LISTEN
    elif command -v netstat >/dev/null 2>&1; then
        netstat -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$port$"
    else
        (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null
    fi
}

container_running() {
    command -v "$DOCKER_BIN" >/dev/null 2>&1 || return 1
    [[ "$("$DOCKER_BIN" inspect -f '{{.State.Running}}' "$1" 2>/dev/null || true)" == "true" ]]
}

container_exists() {
    command -v "$DOCKER_BIN" >/dev/null 2>&1 || return 1
    "$DOCKER_BIN" inspect "$1" >/dev/null 2>&1
}

watchdog_pid() {
    local pid_file="${WATCHDOG_PID_FILE:-}" pid
    [[ -n "$pid_file" && -r "$pid_file" ]] || return 1
    pid="$(head -n1 "$pid_file" 2>/dev/null | tr -cd '0-9')"
    [[ -n "$pid" ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    if [[ -r "/proc/$pid/cmdline" ]] && ! tr '\0' ' ' <"/proc/$pid/cmdline" | grep -q "watchdog.sh"; then
        return 1
    fi
    printf '%s\n' "$pid"
}

watchdog_running() {
    watchdog_pid >/dev/null 2>&1
}
