#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <fused_model_path> [output_dir]"
  exit 1
fi

MODEL_PATH="$1"
OUTPUT_DIR="${2:-artifacts/benchmarks/$(date -u +%Y%m%dT%H%M%SZ)}"
TASKS="${TASKS:-hellaswag,arc_easy,winogrande}"
BATCH_SIZE="${BATCH_SIZE:-1}"

python -m pip install -U "lm-eval>=0.4.0"
mkdir -p "$OUTPUT_DIR"

lm_eval \
  --model hf \
  --model_args "pretrained=$MODEL_PATH,dtype=auto,trust_remote_code=True" \
  --tasks "$TASKS" \
  --batch_size "$BATCH_SIZE" \
  --output_path "$OUTPUT_DIR"

echo "Benchmark results saved to $OUTPUT_DIR"
