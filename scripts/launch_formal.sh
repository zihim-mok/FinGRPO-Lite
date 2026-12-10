#!/usr/bin/env bash
# Launch formal E0/E1/E2 with correct cwd and env. Usage: bash launch_formal.sh <steps> <wall>
set -uo pipefail
STEPS="${1:-50}"
WALL="${2:-55}"
export FIN_DATA_ROOT=/root/rivermind-data
source "$FIN_DATA_ROOT/venv/bin/activate"
cd "$FIN_DATA_ROOT/code" || exit 1
export HF_HUB_OFFLINE=1 HF_HOME="$FIN_DATA_ROOT/hf" \
  HF_DATASETS_CACHE="$FIN_DATA_ROOT/cache/datasets" \
  XDG_CACHE_HOME="$FIN_DATA_ROOT/cache" TMPDIR="$FIN_DATA_ROOT/cache" \
  PYTHONPATH="$FIN_DATA_ROOT/code"
MP="$FIN_DATA_ROOT/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master"

nohup python -m src.train --config configs/binary.yaml \
  --data "$FIN_DATA_ROOT/finqa/processed_v2/train.jsonl" \
  --output "$FIN_DATA_ROOT/training/e1_binary" \
  --max-steps "$STEPS" --wall-clock-minutes "$WALL" \
  > "$FIN_DATA_ROOT/logs/e1_train.log" 2>&1 &
echo "E1_PID_$!"

nohup python -m src.train --config configs/uar.yaml \
  --data "$FIN_DATA_ROOT/finqa/processed_v2/train.jsonl" \
  --output "$FIN_DATA_ROOT/training/e2_uar" \
  --max-steps "$STEPS" --wall-clock-minutes "$WALL" \
  > "$FIN_DATA_ROOT/logs/e2_train.log" 2>&1 &
echo "E2_PID_$!"

nohup python -m src.evaluate --config configs/uar.yaml \
  --model "$MP" \
  --data "$FIN_DATA_ROOT/finqa/processed_v2/validation.jsonl" \
  --limit 100 --samples 1 \
  --output "$FIN_DATA_ROOT/results/e0_dev.json" \
  > "$FIN_DATA_ROOT/logs/e0_eval.log" 2>&1 &
echo "E0_PID_$!"

echo "LAUNCHED $(date)"
