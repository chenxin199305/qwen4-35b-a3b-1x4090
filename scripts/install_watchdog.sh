#!/bin/bash
# Install or uninstall the systemd user unit that runs scripts/watchdog.sh.
# Usage: ./scripts/install_watchdog.sh [--uninstall]
# DRY_RUN=1 prints the rendered unit and commands without changing anything.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

UNIT_NAME="${WATCHDOG_SERVICE}"
TEMPLATE="$REPO_DIR/deploy/systemd/qwen4-watchdog.service.in"
UNIT_DIR="${XDG_CONFIG_HOME:-${HOME:-/tmp}/.config}/systemd/user"
UNIT_PATH="$UNIT_DIR/$UNIT_NAME"

[[ -f "$TEMPLATE" ]] || die "missing unit template: $TEMPLATE"

if [[ "${1:-}" == "--uninstall" ]]; then
    [[ $# -eq 1 ]] || die "usage: ./scripts/install_watchdog.sh [--uninstall]"
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        log "DRY_RUN: would stop/disable $UNIT_NAME and remove $UNIT_PATH"
        exit 0
    fi
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user disable --now "$UNIT_NAME" >/dev/null 2>&1 || true
    fi
    rm -f "$UNIT_PATH"
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user daemon-reload >/dev/null 2>&1 || true
    fi
    log "uninstalled $UNIT_PATH"
    exit 0
fi
[[ $# -eq 0 ]] || die "usage: ./scripts/install_watchdog.sh [--uninstall]"

CONTENT="$(sed "s|@REPO_DIR@|$REPO_DIR|g" "$TEMPLATE")"
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    log "DRY_RUN: would write $UNIT_PATH"
    printf '%s\n' "$CONTENT"
    log "DRY_RUN: would run: systemctl --user daemon-reload && systemctl --user enable --now $UNIT_NAME"
    exit 0
fi

mkdir -p "$UNIT_DIR"
printf '%s\n' "$CONTENT" >"$UNIT_PATH"
if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user enable --now "$UNIT_NAME"
    log "installed and started $UNIT_NAME"
    log "enable boot start without login: loginctl enable-linger ${USER:-$(id -un)}"
else
    warn "systemctl not found; unit written to $UNIT_PATH"
fi
