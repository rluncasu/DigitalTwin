#!/usr/bin/env bash
# Run on your Mac after downloading the trained model from Colab.
# Usage: ./convert_to_mlx.sh /path/to/downloaded_hf_model [output_dir]

set -e
HF_PATH="${1:?Usage: $0 /path/to/downloaded_hf_model [output_dir]}"
OUTPUT_DIR="${2:-./adapters/digital_twin_mlx}"

echo "Converting $HF_PATH to MLX (4-bit) at $OUTPUT_DIR"
python -m mlx_lm.convert --hf-path "$HF_PATH" -q -o "$OUTPUT_DIR"
echo "Done. Use $OUTPUT_DIR as model path in test_twin or LM Studio."
