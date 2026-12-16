#!/bin/bash
# Download the official Qwen4-35B-A3B-FP8 checkpoint (~60.2 GB) and verify sizes.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib/common.sh"

MODEL_ID="${MODEL_ID:-Qwen/Qwen4-35B-A3B-FP8}"
MODEL_DIR="${MODEL_DIR:-/tmp/models/Qwen4-35B-A3B-FP8}"
WORKERS="${DOWNLOAD_WORKERS:-4}"

mkdir -p "$MODEL_DIR"
log "download $MODEL_ID from ModelScope into $MODEL_DIR (workers=$WORKERS)"
python3 "$SCRIPT_DIR/download.py" \
    --model-id "$MODEL_ID" \
    --local-dir "$MODEL_DIR" \
    --workers "$WORKERS"
