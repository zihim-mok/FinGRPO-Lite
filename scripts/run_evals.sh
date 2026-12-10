#!/usr/bin/env bash
# Phase 4B batch evaluation: dev evals (E1/E2/E3) + counterfactual evals (base/E1/E2/E3).
set -uo pipefail
FIN_DATA_ROOT=/root/rivermind-data
source "$FIN_DATA_ROOT/venv/bin/activate"
cd "$FIN_DATA_ROOT/code" || exit 1
export HF_HUB_OFFLINE=1 HF_HOME="$FIN_DATA_ROOT/hf" \
  HF_DATASETS_CACHE="$FIN_DATA_ROOT/cache/datasets" \
  XDG_CACHE_HOME="$FIN_DATA_ROOT/cache" TMPDIR="$FIN_DATA_ROOT/cache" \
  PYTHONPATH="$FIN_DATA_ROOT/code"
MP="$FIN_DATA_ROOT/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master"
TWIN="$FIN_DATA_ROOT/finqa/data/twinfinqa_dev.jsonl"
VAL="$FIN_DATA_ROOT/finqa/processed_v2/validation.jsonl"
OUT="$FIN_DATA_ROOT/results/phase4"
LOGS="$FIN_DATA_ROOT/logs"
mkdir -p "$OUT"

A1="$FIN_DATA_ROOT/training/e1_binary/adapter"
A2="$FIN_DATA_ROOT/training/e2_uar/adapter"
A3="$FIN_DATA_ROOT/training/e3_fcar/adapter"

for name in e1:e1_binary e2:e2_uar e3:e3_fcar; do
  tag="${name%%:*}"; dir="${name##*:}"
  echo "=== dev eval $tag $(date) ==="
  python -m src.evaluate --config configs/uar.yaml \
    --model "$FIN_DATA_ROOT/training/$dir/adapter" \
    --data "$VAL" --limit 100 --samples 1 \
    --output "$OUT/${tag}_dev.json" > "$LOGS/${tag}_dev_eval.log" 2>&1
  echo "done $tag dev rc=$?"
done

for name in base:"$MP" e1:"$A1" e2:"$A2" e3:"$A3"; do
  tag="${name%%:*}"; model="${name#*:}"
  echo "=== cf eval $tag $(date) ==="
  python -m src.counterfactual_eval --model "$model" \
    --data "$TWIN" --config configs/uar.yaml \
    --output "$OUT/cf_${tag}.json" > "$LOGS/cf_${tag}_eval.log" 2>&1
  echo "done cf $tag rc=$?"
done

echo "ALL_EVALS_DONE $(date)"
