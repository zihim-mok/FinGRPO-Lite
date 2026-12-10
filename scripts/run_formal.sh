#!/usr/bin/env bash
# Formal E1/E2 comparison run. Usage: bash run_formal.sh <steps> <wall_minutes>
# Both arms start fresh from the same base model; smoke checkpoint is NOT reused.
set -uo pipefail
STEPS="${1:-100}"
WALL="${2:-70}"
export FIN_DATA_ROOT=/root/rivermind-data
source "$FIN_DATA_ROOT/venv/bin/activate"
cd "$FIN_DATA_ROOT/code"
export HF_HUB_OFFLINE=1 HF_HOME="$FIN_DATA_ROOT/hf" \
  HF_DATASETS_CACHE="$FIN_DATA_ROOT/cache/datasets" \
  XDG_CACHE_HOME="$FIN_DATA_ROOT/cache" TMPDIR="$FIN_DATA_ROOT/cache"

echo "=== E1 binary: $STEPS steps, wall limit ${WALL}min ==="
date
python -m src.train --config configs/binary.yaml \
  --data "$FIN_DATA_ROOT/finqa/processed/train.jsonl" \
  --output "$FIN_DATA_ROOT/training/e1_binary" \
  --max-steps "$STEPS" --wall-clock-minutes "$WALL" > "$FIN_DATA_ROOT/logs/e1_train.log" 2>&1
echo "E1_EXIT=$? $(date)"

echo "=== E2 UAR: $STEPS steps, wall limit ${WALL}min ==="
date
python -m src.train --config configs/uar.yaml \
  --data "$FIN_DATA_ROOT/finqa/processed/train.jsonl" \
  --output "$FIN_DATA_ROOT/training/e2_uar" \
  --max-steps "$STEPS" --wall-clock-minutes "$WALL" > "$FIN_DATA_ROOT/logs/e2_train.log" 2>&1
echo "E2_EXIT=$? $(date)"

echo "=== dev evaluation 100 items each ==="
python -m src.evaluate --config configs/uar.yaml \
  --model "$FIN_DATA_ROOT/training/e1_binary/adapter" \
  --data "$FIN_DATA_ROOT/finqa/processed/validation.jsonl" \
  --limit 100 --samples 1 \
  --output "$FIN_DATA_ROOT/results/e1_dev.json" > "$FIN_DATA_ROOT/logs/e1_eval.log" 2>&1
echo "E1_EVAL_EXIT=$? $(date)"
python -m src.evaluate --config configs/uar.yaml \
  --model "$FIN_DATA_ROOT/training/e2_uar/adapter" \
  --data "$FIN_DATA_ROOT/finqa/processed/validation.jsonl" \
  --limit 100 --samples 1 \
  --output "$FIN_DATA_ROOT/results/e2_dev.json" > "$FIN_DATA_ROOT/logs/e2_eval.log" 2>&1
echo "E2_EVAL_EXIT=$? $(date)"

echo "=== baseline reference already saved: smoke_baseline.json (no re-run needed) ==="
date
echo "FORMAL_ALL_DONE"
