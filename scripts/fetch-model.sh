#!/bin/sh
# Download the target model: BitCPM4-0.5B ternary (1.58-bit), TQ2_0 GGUF (~245 MB).
# Idempotent: resumes a partial download (-C -).
#
# Model: openbmb/BitCPM-CANN-0.5B-gguf  (note: "CANN" = Huawei Ascend training
#        platform, NOT Canaan/K230 — the GGUF is hardware-agnostic for inference.)
set -e

HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/models"
FILE="bitcpm4-0.5b-tq2_0.gguf"
URL="https://huggingface.co/openbmb/BitCPM-CANN-0.5B-gguf/resolve/main/$FILE"

mkdir -p "$DEST"
echo ">> Downloading $FILE (~245 MB) -> $DEST"
curl -L -C - --retry 5 --retry-delay 2 -o "$DEST/$FILE" "$URL"
echo ">> Done:"; ls -la "$DEST/$FILE"

# Optional larger/better-quality alternatives (won't be needed for 1 GB board):
#   bitcpm4-0.5b-bf16.gguf  (~870 MB, too big for 1 GB RAM)
#   1B ternary variant from openbmb/BitCPM-CANN-1B-gguf (stretch goal)
