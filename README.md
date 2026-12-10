# FinGRPO-Lite

**Reward Shaping and Counterfactual Evaluation for Financial Numerical Reasoning on a Single GPU**

One research question, answered honestly: with Qwen2.5-1.5B-Instruct + LoRA on one RTX 4090 and a ~180 GPU-minute budget, does RLVR reward shaping move accuracy on FinQA — and if not, what does?

![architecture](docs/assets/fig01_architecture.svg)

## Headline results (all numbers recomputed from raw artifacts, see [audit](results/final/metric_audit.md))

| Question | Answer |
|---|---|
| Does graded reward shaping (UAR/FCAR) improve direct-answer accuracy? | **No.** E0–E4 all stay at 4.0% strict accuracy (dev n=100). Graded rewards *do* widen the learning-signal channel: nonzero-variance GRPO groups 2.5% → 37.5%. |
| Does the E4 recipe (pool+lr+steps raised together) improve scores? | Direction only: UAR mean score 0.079 → 0.109 (+38% relative), paired 95% CI **[−0.011, +0.070] includes zero**. Not a significant improvement claim. |
| What actually works? | **Grounded programs + 3.6-minute SFT**: execution accuracy on an 88-question grounded dev subset goes **0% → 53.4%** (McNemar p ≈ 1.4e-14), valid evidence-reference rate 98.9%. |
| Does CGER (counterfactual execution reward) beat Binary-Exec? | **Undetermined at this budget.** 30 GRPO steps each, shared SFT adapter, identical pool/seed: greedy completions 96.6% byte-identical, all paired differences zero, graded-reward events 3/480. |

The project keeps every negative result: failures, null outcomes, and pipeline incidents are documented, not hidden.

## What the model actually does

The model does not free-form numbers. It emits a restricted program over positional evidence references that a whitelist interpreter executes — no arbitrary Python, no bare literals, hardcoded answers score zero:

```
PROGRAM: divide(C2, C20), multiply(#0, CONST_100)
```

The same program is re-executed in counterfactually perturbed environments (TwinFinQA: CF-R relevant / CF-D distractor / CF-U unit-invariance variants, each independently re-verified) — that is both the evaluation (counterfactual robustness) and the reward (CGER = 0.5·original + 0.5·mean counterfactual), at zero extra model calls.

![two routes](docs/assets/fig02_two_routes.svg)

## Quick Start

```bash
# 1. environment (designed for an offline server; see scripts/setup.sh)
bash scripts/setup.sh
bash scripts/download_finqa.sh          # official FinQA @ 0f16e286, md5-checked

# 2. data + tests (CPU only)
python -m src.data --raw-dir $FIN_DATA_ROOT/finqa/raw \
  --output-dir $FIN_DATA_ROOT/finqa/processed_v2 --train-size 512 --validation-size 100 --variant p2
pytest -q                               # 68 tests

# 3. Phase 5 grounded pipeline (scan + variants are CPU-only)
python scripts/grounded_scan.py
python scripts/build_grounded_gpu_data.py

# 4. GPU training/eval (about 27 minutes for the full Phase 5 suite)
bash scripts/launch_phase5_gpu.sh

# 5. analysis + figures
python scripts/build_phase5_analysis.py
python scripts/final_audit.py           # recompute every reported metric
```

Demo CLI (no GPU required if you load from local checkpoints; see `demo/`):

```bash
python demo/run_demo.py --adapter results/phase5_p1_sft_adapter --case 2
```

## Results

### Phase 1–4: direct answering (dev n=100)

![E0-E4](docs/assets/fig07_e0_e4.svg)

### Phase 5: grounded programs (grounded dev n=88)

![P0-P3](docs/assets/fig08_p0_p3.svg)

Joint-accuracy denominator conventions and conditional false-positive rates are stated explicitly in the [metric audit](results/final/metric_audit.md) — including the fact that the official FinQA train/dev split shares 197 documents (same company/year across splits), which we disclose rather than hide.

## Methodology

- **Rewards**: Binary / UAR (±0.1%/±1%/±20% bands) / FCAR (verified program-mutation hard negatives) for direct answering; Binary-Exec / CGER for grounded programs. [Reward flow](docs/assets/fig04_reward_flow.svg) · [One rollout, many executions](docs/assets/fig05_one_rollout_many_exec.svg)
- **Data**: unit-explicit FinQA subset (8.2% of official train converts; skip ledger preserved). Evidence binding gives every table/text number a positional ID; variants must survive re-execution and layout checks. [Pipeline](docs/assets/fig06_data_pipeline.svg) · [Data card](docs/counterfactual_data_card.md)
- **Statistics**: per-sample paired McNemar + 10,000-resample bootstrap (seed 42); CF comparisons cluster-resampled by question. Full method in the [technical report](docs/TECHNICAL_REPORT.md).

## Failure analysis (kept on purpose)

- Direct-answer GRPO never improved strict accuracy, despite 2.5%→37.5% nonzero-variance groups — dense rewards widen the gradient channel but don't teach a 1.5B model to compute.
- CGER graded rewards fired on 3/480 training rollouts; offline re-scoring found 1/88 dev divergences. Post-SFT programs are almost always fully consistent or fully wrong — the partially-correct regime where counterfactual grading pays off is rare. [Trigger analysis](docs/assets/fig12_cger_trigger.svg)
- Rollout completions were not persisted during GRPO (process flaw, recorded); the 3 graded events cannot be case-reconstructed.
- Pipeline incidents (TRL completion-format crash, Decimal scientific-notation bug, percent-variant scale bug) are documented with fixes in the reports.

![reward sparsity](docs/assets/fig09_reward_sparsity.svg)

## Compute budget

![GPU](docs/assets/fig11_gpu_vs_perf.svg)

178.6 GPU-minutes total (sum of runs; ≈158 wall-clock minutes with E1/E2 concurrent) against a 180-minute budget. The single most cost-effective intervention was the 3.6-minute SFT. Peak memory 9.0 GB on a 48 GB card.

## Model checkpoints

The three LoRA adapters (P1 SFT / P2 Binary-Exec / P3 CGER) are too large for
the repo tree and ship as [GitHub Release v1.0.0](https://github.com/zihim-mok/FinGRPO-Lite/releases/tag/v1.0.0)
assets (~90 MB each, r16/a32, BF16). Unzip so the path is
`results/phase5_<name>_adapter/` to match the eval artifacts, then:

```bash
python demo/run_demo.py --case demo/cases/case1_success_multi_cf.json \
  --model /path/to/Qwen2.5-1.5B-Instruct --adapter results/phase5_p1_sft_adapter
```

Reproduce from scratch with `configs/sft_grounded.yaml` / `configs/grpo_grounded.yaml`.

## Repository structure

```
src/
  data.py prompts.py numerical_parser.py finqa_program.py hard_negatives.py
  rewards.py train.py evaluate.py counterfactual.py counterfactual_eval.py reward_audit.py
  evidence_binding.py grounded_program.py grounded_rewards.py sft.py train_grounded.py eval_grounded.py
configs/            # one YAML per arm; P2/P3 differ only in reward_mode
scripts/            # data, training/eval orchestration, analysis, final audit
tests/              # 68 unit tests
results/            # eval JSONs, per-sample predictions, training summaries, logs, figures
  final/            # metric_audit.md, verified_metrics.csv, audit_detail.json, SHA256SUMS
data/               # grounded manifest + JSONL packs (FinQA raw not committed)
docs/               # TECHNICAL_REPORT.md, counterfactual_data_card.md, assets/ (12 SVGs)
demo/               # inference demo CLI + cases
```

## Reproducibility

Every number in this README can be recomputed: `python scripts/final_audit.py` regenerates `results/final/verified_metrics.csv` and `audit_detail.json` from the committed raw artifacts. Freeze protocol, config hashes, and the (not-yet-run) held-out test command are in [TECHNICAL_REPORT.md §18](docs/TECHNICAL_REPORT.md). Adapters referenced in results were trained on a rented instance; reproduce them with the configs under `configs/`.

## License and dataset attribution

- **FinQA** (Chen et al., EMNLP 2021): [MIT License](https://github.com/czyssrs/FinQA), © 2021 Zhiyu Chen. Pinned revision `0f16e286`. Company filings inside FinQA remain the property of their publishers.
- **Qwen2.5-1.5B-Instruct**: Apache 2.0 (Qwen team).
- **This repository's code and derived data**: MIT.
- Pre-publication checklist: verify FinQA redistribution terms for derived variant data, run the secret-scan (`results/final/SHA256SUMS.txt` covers integrity), and do **not** publish model weights or push the repo without explicit owner confirmation.

## Known limitations

1. Dev-only results (n=100 / n=88), single seed; **no test-set numbers exist** — the budget was exhausted before a frozen held-out evaluation (command provided for future runs).
2. Selected FinQA subset; no full-FinQA performance claims.
3. Official train/dev document overlap (197 docs) — cross-split leakage risk inherent to the official split.
4. CGER vs Binary-Exec undetermined at 30 steps; training rollouts not persisted.
5. Positional (not semantic) evidence binding; counterfactual verification is programmatic, not expert-reviewed.
6. Single model family/scale (Qwen2.5-1.5B, LoRA-only).

## References

- FinQA: A Dataset of Numerical Reasoning over Financial Data (EMNLP 2021) — [github.com/czyssrs/FinQA](https://github.com/czyssrs/FinQA)
- DeepSeekMath / GRPO — arXiv:2402.03300 · TRL GRPOTrainer — [docs](https://huggingface.co/docs/trl/grpo_trainer)
- Qwen2.5 Technical Report — arXiv:2412.15115
