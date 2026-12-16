#!/bin/bash
# Safe frontend for compose.yaml.
#
# Sources .env (caller environment wins), enforces the same non-loopback
# API-key guard as serve.sh, resolves API_KEY_FILE (or VLLM_API_KEY) into the
# VLLM_API_KEY environment variable consumed by compose.yaml, then runs
# `docker compose -f compose.yaml "$@"`.
#
# Usage: ./scripts/compose.sh up -d | ps | logs -f | down
# DRY_RUN=1 prints the docker compose command (API key redacted).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

BIND_HOST="${BIND_HOST:-127.0.0.1}"
API_KEY="$(api_key || true)"
validate_bind_auth "$API_KEY"
if [[ -n "$API_KEY" ]]; then
    export VLLM_API_KEY="$API_KEY"
fi

COMPOSE_FILE="${COMPOSE_FILE:-$REPO_DIR/compose.yaml}"
[[ -f "$COMPOSE_FILE" ]] || die "missing compose file: $COMPOSE_FILE"
COMPOSE_CMD=("$DOCKER_BIN" compose -f "$COMPOSE_FILE" "$@")

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    log "DRY_RUN=1: compose bind=$BIND_HOST"
    if [[ -n "$API_KEY" ]]; then
        printf 'VLLM_API_KEY=<redacted> '
    fi
    printf '%q ' "${COMPOSE_CMD[@]}"
    printf '\n'
    exit 0
fi

require_cmd "$DOCKER_BIN"
exec "${COMPOSE_CMD[@]}"
