#!/usr/bin/env zsh

set -euo pipefail

usage() {
  print -u2 "Usage: $0 <model_path> <k> [batch_size=8] [output_dir=retrieved/compressed-ours]"
}

if [[ $# -lt 2 ]]; then
  usage
  exit 1
fi

MODEL_PATH="${1%/}"
K="$2"
BATCH_SIZE="${3:-8}"
OUTPUT_DIR="${4:-retrieved/compressed-ours}"

SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR"

if ! command -v conda >/dev/null 2>&1; then
  print -u2 "Error: conda is not available on PATH."
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate 312

mkdir -p "$OUTPUT_DIR"

run_one() {
  local dataset_name="$1"
  local input_path="$2"
  local output_path="$3"

  print -r -- "Running ${dataset_name} -> ${output_path}"
  python compress2json.py \
    -i "$input_path" \
    -o "$output_path" \
    -k "$K" \
    -b "$BATCH_SIZE" \
    -m "$MODEL_PATH"
}

run_one "HotpotQA" "retrieved/contriever-msmarco_HotpotQA/dev.json" "$OUTPUT_DIR/ours_k${K}_HotpotQA.json"
run_one "TQA" "retrieved/contriever-msmarco_TQA/test.json" "$OUTPUT_DIR/ours_k${K}_TQA.json"
run_one "NQ" "retrieved/contriever-msmarco_NQ/dev.json" "$OUTPUT_DIR/ours_k${K}_NQ.json"
run_one "2wikimultihop" "retrieved/contriever-msmarco_2wikimultihop/dev.json" "$OUTPUT_DIR/ours_k${K}_2wikimultihop.json"
run_one "musique" "retrieved/contriever-msmarco_musique/dev.json" "$OUTPUT_DIR/ours_k${K}_musique.json"