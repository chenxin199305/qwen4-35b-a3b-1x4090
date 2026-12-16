#!/bin/bash
# Shared helpers. Source from scripts; do not execute directly.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${ENV_FILE:-$REPO_DIR/.env}"

if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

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
    command -v docker >/dev/null 2>&1 || return 1
    [[ "$(docker inspect -f '{{.State.Running}}' "$1" 2>/dev/null || true)" == "true" ]]
}

container_exists() {
    command -v docker >/dev/null 2>&1 || return 1
    docker inspect "$1" >/dev/null 2>&1
}
