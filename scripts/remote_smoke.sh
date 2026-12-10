#!/usr/bin/env bash
# Phase 1-2 GPU smoke test: baseline rollout + 10-step GRPO + checkpoint reload.
set -euo pipefail
export FIN_DATA_ROOT=/root/rivermind-data
source "$FIN_DATA_ROOT/venv/bin/activate"
cd "$FIN_DATA_ROOT/code"
export HF_HOME="$FIN_DATA_ROOT/hf"
export HF_DATASETS_CACHE="$FIN_DATA_ROOT/cache/datasets"
export XDG_CACHE_HOME="$FIN_DATA_ROOT/cache"
export TMPDIR="$FIN_DATA_ROOT/cache"
export HF_HUB_OFFLINE=1
MODEL_PATH="$FIN_DATA_ROOT/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master"

echo "=== STEP 1: baseline rollout (32 prompts x 4 samples, paired rewards) ==="
date
python -m src.evaluate --config configs/smoke.yaml \
  --model "$MODEL_PATH" \
  --data "$FIN_DATA_ROOT/finqa/processed/train.jsonl" \
  --limit 32 --samples 4 \
  --output "$FIN_DATA_ROOT/results/smoke_baseline.json" 2>&1 | tail -30
echo "=== STEP 1 done ==="
date

echo "=== STEP 2: GRPO 10-step training (binary reward) ==="
date
python -m src.train --config configs/smoke.yaml \
  --data "$FIN_DATA_ROOT/finqa/processed/train.jsonl" \
  --output "$FIN_DATA_ROOT/training/smoke" \
  --max-steps 10 --wall-clock-minutes 25 2>&1 | tail -40
echo "=== STEP 2 done ==="
date

echo "=== STEP 3: checkpoint reload verification ==="
date
python -m src.evaluate --config configs/smoke.yaml \
  --model "$FIN_DATA_ROOT/training/smoke/adapter" \
  --data "$FIN_DATA_ROOT/finqa/processed/validation.jsonl" \
  --limit 4 --samples 1 \
  --output "$FIN_DATA_ROOT/results/smoke_checkpoint_reload.json" 2>&1 | tail -20
echo "=== STEP 3 done ==="
date
echo "SMOKE_TEST_COMPLETE"
