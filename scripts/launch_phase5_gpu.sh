#!/usr/bin/env bash
# Phase 5 GPU sequence: P0 eval -> P1 SFT -> P1 eval -> P2 GRPO -> P3 GRPO -> P2/P3 evals.
# Fair-comparison invariants:
#   - P2/P3 both start from the SAME P1 adapter (configs/grpo_grounded.yaml)
#   - P2/P3 share one data pool (data/grounded_train_grpo.jsonl), same steps/seed/lr
#   - identical eval set (data/grounded_dev_eval.jsonl) for P0-P3
# Budget note (~70 min): P0 ~6m, P1 ~18m, P2/P3 ~9m each, 4 evals ~6m each.
set -uo pipefail
FIN_DATA_ROOT=/root/rivermind-data
P5=$FIN_DATA_ROOT/phase5
CODE=$FIN_DATA_ROOT/code
source "$FIN_DATA_ROOT/venv/bin/activate"
cd "$CODE" || exit 1
export HF_HUB_OFFLINE=1 HF_HOME="$FIN_DATA_ROOT/hf" HF_DATASETS_CACHE="$FIN_DATA_ROOT/cache/datasets" \
       XDG_CACHE_HOME="$FIN_DATA_ROOT/cache" TMPDIR="$FIN_DATA_ROOT/cache" PYTHONPATH="$CODE"
MP="$FIN_DATA_ROOT/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master"
DATA=$P5/data
RES=$P5/results
LOGS=$P5/logs
STEPS="${PHASE5_STEPS:-30}"
mkdir -p "$RES" "$LOGS" "$DATA"

echo "=== [P0] base-model grounded eval $(date) ==="
python -m src.eval_grounded --model "$MP" --data "$DATA/grounded_dev_eval.jsonl" \
  --output "$RES/p0_base_eval.json" > "$LOGS/p0_eval.log" 2>&1
echo "P0 rc=$? $(date)"

echo "=== [P1] program SFT $(date) ==="
python -m src.sft --config configs/sft_grounded.yaml --data "$DATA/sft_grounded_train.jsonl" \
  --output "$P5/p1_sft" > "$LOGS/p1_sft.log" 2>&1
echo "P1 rc=$? $(date)"

P1_ADAPTER=$P5/p1_sft/adapter
echo "=== [P1] eval $(date) ==="
python -m src.eval_grounded --model "$MP" --adapter "$P1_ADAPTER" \
  --data "$DATA/grounded_dev_eval.jsonl" --output "$RES/p1_sft_eval.json" > "$LOGS/p1_eval.log" 2>&1
echo "P1 eval rc=$? $(date)"

echo "=== [P2] GRPO binary_exec ($STEPS steps) $(date) ==="
python -m src.train_grounded --config configs/grpo_grounded.yaml --mode binary_exec \
  --data "$DATA/grounded_train_grpo.jsonl" --output "$P5/p2_binary_exec" \
  --max-steps "$STEPS" > "$LOGS/p2_grpo.log" 2>&1
echo "P2 rc=$? $(date)"

echo "=== [P2] eval $(date) ==="
python -m src.eval_grounded --model "$MP" --adapter "$P5/p2_binary_exec/adapter" \
  --data "$DATA/grounded_dev_eval.jsonl" --output "$RES/p2_binary_eval.json" > "$LOGS/p2_eval.log" 2>&1
echo "P2 eval rc=$? $(date)"

echo "=== [P3] GRPO cger ($STEPS steps) $(date) ==="
python -m src.train_grounded --config configs/grpo_grounded.yaml --mode cger \
  --data "$DATA/grounded_train_grpo.jsonl" --output "$P5/p3_cger" \
  --max-steps "$STEPS" > "$LOGS/p3_grpo.log" 2>&1
echo "P3 rc=$? $(date)"

echo "=== [P3] eval $(date) ==="
python -m src.eval_grounded --model "$MP" --adapter "$P5/p3_cger/adapter" \
  --data "$DATA/grounded_dev_eval.jsonl" --output "$RES/p3_cger_eval.json" > "$LOGS/p3_eval.log" 2>&1
echo "P3 eval rc=$? $(date)"

echo "=== PHASE5_GPU_DONE $(date) ==="
ls -la "$RES"
