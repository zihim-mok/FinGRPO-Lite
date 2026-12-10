#!/usr/bin/env bash
set -euo pipefail
: "${FIN_DATA_ROOT:?Set FIN_DATA_ROOT to the verified persistent data-disk mount}"
export HF_HOME="$FIN_DATA_ROOT/hf"
export HF_DATASETS_CACHE="$FIN_DATA_ROOT/cache/datasets"
export XDG_CACHE_HOME="$FIN_DATA_ROOT/cache"
export TMPDIR="$FIN_DATA_ROOT/cache"
python -m pytest -q
python -m src.evaluate --config configs/smoke.yaml --data "$FIN_DATA_ROOT/finqa/processed/train.jsonl" \
  --limit 32 --samples 4 --output results/smoke_baseline.json
python -m src.train --config configs/smoke.yaml --data "$FIN_DATA_ROOT/finqa/processed/train.jsonl" \
  --output "$FIN_DATA_ROOT/training/smoke" --max-steps 10 --wall-clock-minutes 30
python -m src.evaluate --config configs/smoke.yaml --data "$FIN_DATA_ROOT/finqa/processed/validation.jsonl" \
  --model "$FIN_DATA_ROOT/training/smoke/adapter" --limit 4 --samples 1 \
  --output results/smoke_checkpoint_reload.json
