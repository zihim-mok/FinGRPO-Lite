#!/usr/bin/env bash
set -uo pipefail
FIN_DATA_ROOT=/root/rivermind-data
source "$FIN_DATA_ROOT/venv/bin/activate"
cd "$FIN_DATA_ROOT/code" || exit 1
export HF_HUB_OFFLINE=1 HF_HOME="$FIN_DATA_ROOT/hf" HF_DATASETS_CACHE="$FIN_DATA_ROOT/cache/datasets" XDG_CACHE_HOME="$FIN_DATA_ROOT/cache" TMPDIR="$FIN_DATA_ROOT/cache" PYTHONPATH="$FIN_DATA_ROOT/code"
TWIN="$FIN_DATA_ROOT/finqa/data/twinfinqa_dev.jsonl"
VAL="$FIN_DATA_ROOT/finqa/processed_v2/validation.jsonl"
OUT="$FIN_DATA_ROOT/results/phase4"
LOGS="$FIN_DATA_ROOT/logs"
mkdir -p "$OUT"

echo "=== dev eval e4 $(date) ==="
python -m src.evaluate --config configs/fcar_e4.yaml \
  --model "$FIN_DATA_ROOT/training/e4_fcar_dense/adapter" \
  --data "$VAL" --limit 100 --samples 1 \
  --output "$OUT/e4_dev.json" > "$LOGS/e4_dev_eval.log" 2>&1
echo "done e4 dev rc=$?"

echo "=== cf eval e4 $(date) ==="
python -m src.counterfactual_eval --model "$FIN_DATA_ROOT/training/e4_fcar_dense/adapter" \
  --data "$TWIN" --config configs/fcar_e4.yaml \
  --output "$OUT/cf_e4.json" > "$LOGS/cf_e4_eval.log" 2>&1
echo "done cf e4 rc=$?"

echo "E4_EVALS_DONE $(date)"
