#!/usr/bin/env bash
set -euo pipefail
: "${FIN_DATA_ROOT:?Set FIN_DATA_ROOT to the verified persistent data-disk mount}"
export HF_HOME="$FIN_DATA_ROOT/hf"
export XDG_CACHE_HOME="$FIN_DATA_ROOT/cache"
model="${1:?Pass base model ID or adapter path as first argument}"
output="${2:?Pass result JSON path as second argument}"
python -m src.evaluate --data "$FIN_DATA_ROOT/finqa/processed/validation.jsonl" \
  --model "$model" --output "$output" --limit 100 --samples 1
