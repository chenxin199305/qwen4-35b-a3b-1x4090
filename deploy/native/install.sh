#!/bin/bash
# Install the native Qwen4-35B-A3B-FP8 vLLM deployment under QWEN4_HOME
# (default /opt/qwen4). Idempotent; never overwrites an existing .env.
# DRY_RUN=1 prints the planned actions.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QWEN4_HOME="${QWEN4_HOME:-/opt/qwen4}"
SUPERVISOR_HOME="${SUPERVISOR_HOME:-${HOME:-/root}}"
SUPERVISOR_TZ="${SUPERVISOR_TZ:-${TZ:-Asia/Shanghai}}"
SUPERVISOR_LINK_DIR="${SUPERVISOR_LINK_DIR:-/etc/supervisor/conf.d}"
INSTALL_SUPERVISOR_LINK="${INSTALL_SUPERVISOR_LINK:-0}"
INSTALL_ENV="${INSTALL_ENV:-1}"

log() { printf '==> %s\n' "$*"; }
die() { printf '!! %s\n' "$*" >&2; exit 1; }

[[ "$QWEN4_HOME" = /* ]] || die "QWEN4_HOME must be an absolute path: $QWEN4_HOME"
for _src in serve-qwen4.sh supervised supervisor-qwen4-vllm.conf.in env.sample; do
    [[ -f "$SCRIPT_DIR/$_src" ]] || die "missing native deploy source file: $SCRIPT_DIR/$_src"
done
unset _src

render_conf() {
    sed \
        -e "s|@QWEN4_HOME@|${QWEN4_HOME}|g" \
        -e "s|@SUPERVISOR_HOME@|${SUPERVISOR_HOME}|g" \
        -e "s|@SUPERVISOR_TZ@|${SUPERVISOR_TZ}|g" \
        "$SCRIPT_DIR/supervisor-qwen4-vllm.conf.in"
}

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    log "DRY_RUN=1: would install native deployment into $QWEN4_HOME"
    printf 'mkdir -p %q %q\n' "$QWEN4_HOME/bin" "$QWEN4_HOME/logs"
    printf 'install -m 0755 %q %q\n' "$SCRIPT_DIR/serve-qwen4.sh" "$QWEN4_HOME/bin/serve-qwen4.sh"
    printf 'install -m 0755 %q %q\n' "$SCRIPT_DIR/supervised" "$QWEN4_HOME/bin/supervised"
    printf 'render %q -> %q\n' "$SCRIPT_DIR/supervisor-qwen4-vllm.conf.in" "$QWEN4_HOME/supervisor-qwen4-vllm.conf"
    if [[ "$INSTALL_ENV" == "1" ]]; then
        if [[ -e "$QWEN4_HOME/.env" ]]; then
            printf 'keep existing %q\n' "$QWEN4_HOME/.env"
        else
            printf 'install -m 0600 %q %q\n' "$SCRIPT_DIR/env.sample" "$QWEN4_HOME/.env"
        fi
    fi
    if [[ "$INSTALL_SUPERVISOR_LINK" == "1" ]]; then
        printf 'ln -sfn %q %q\n' "$QWEN4_HOME/supervisor-qwen4-vllm.conf" "$SUPERVISOR_LINK_DIR/qwen4-vllm.conf"
    fi
    exit 0
fi

mkdir -p "$QWEN4_HOME/bin" "$QWEN4_HOME/logs"
install -m 0755 "$SCRIPT_DIR/serve-qwen4.sh" "$QWEN4_HOME/bin/serve-qwen4.sh"
install -m 0755 "$SCRIPT_DIR/supervised" "$QWEN4_HOME/bin/supervised"
render_conf > "$QWEN4_HOME/supervisor-qwen4-vllm.conf"
if [[ "$INSTALL_ENV" == "1" ]]; then
    if [[ -e "$QWEN4_HOME/.env" ]]; then
        log "keeping existing $QWEN4_HOME/.env"
    else
        install -m 0600 "$SCRIPT_DIR/env.sample" "$QWEN4_HOME/.env"
        log "created $QWEN4_HOME/.env from env.sample (edit paths/port before starting)"
    fi
fi
if [[ "$INSTALL_SUPERVISOR_LINK" == "1" ]]; then
    mkdir -p "$SUPERVISOR_LINK_DIR"
    ln -sfn "$QWEN4_HOME/supervisor-qwen4-vllm.conf" "$SUPERVISOR_LINK_DIR/qwen4-vllm.conf"
    log "linked $SUPERVISOR_LINK_DIR/qwen4-vllm.conf -> $QWEN4_HOME/supervisor-qwen4-vllm.conf"
fi
log "installed native deployment into $QWEN4_HOME"
printf 'next: supervisorctl reread && supervisorctl update qwen4-vllm\n'
