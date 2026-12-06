#!/bin/bash
# Fetch extra GGUF weights from Hugging Face for bench sweep matrices.
# (bootstrap.sh already fetches the shipped serving pair — LFM3-1.7B QAD-Q4_0
# plus its DSpark-Q8_0 drafter; this is for the additional quant/drafter
# variants used by bench/matrix.sh and the LFM3 quant sweep.)
#
# Usage:
#   ./scripts/fetch-models.sh LFM3-1.7B-Q6_K.gguf LFM3-1.7B-DSpark-Q8_0.gguf
#
# Files resolve against these repos (first hit wins):
#   LiquidAI/LFM3-1.7B-GGUF
#   rasyosef/LFM3-1.7B-DSpark-GGUF
#   LiquidAI/LFM2.5-2.6B-GGUF, LiquidAI/LFM2.5-2.6B-DSpark-GGUF (historical)
#   LiquidAI/LFM2.5-8B-A1B-GGUF, LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF (historical)
#   unsloth/LFM2.5-8B-A1B-GGUF (historical, Unsloth Dynamic quants, UD-*)
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-/var/lib/super-soaker/models}"
REPOS=(
    "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main"
    "https://huggingface.co/rasyosef/LFM3-1.7B-DSpark-GGUF/resolve/main"
    "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/main"
    "https://huggingface.co/LiquidAI/LFM2.5-2.6B-DSpark-GGUF/resolve/main"
    "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/resolve/main"
    "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-DSpark-GGUF/resolve/main"
    "https://huggingface.co/unsloth/LFM2.5-8B-A1B-GGUF/resolve/main"
)

mkdir -p "$MODELS_DIR"

download() {
    local name="$1" out="$MODELS_DIR/$1"
    if [ -f "$out" ] && [ -s "$out" ]; then
        echo "have $out"
        return 0
    fi
    for base in "${REPOS[@]}"; do
        echo "downloading $name"
        if curl -fL --retry 5 --retry-delay 3 -C - -o "$out.part" "$base/$name"; then
            mv "$out.part" "$out"
            return 0
        fi
    done
    echo "ERROR: could not fetch $name from any known GGUF repo" >&2
    return 1
}

if [ $# -eq 0 ]; then
    set -- LFM3-1.7B-QAD-Q4_0.gguf LFM3-1.7B-DSpark-Q8_0.gguf
fi
for f in "$@"; do download "$f"; done
echo "done -> $MODELS_DIR"