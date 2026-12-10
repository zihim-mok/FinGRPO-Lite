# FinGRPO-Lite: Reward Shaping and Counterfactual Evaluation for Small-Budget Financial Reasoning

*Technical Report — Final Version (Phase 6 audit), December 2026*

> 中文说明：本文档为项目最终技术报告，以英文为主。所有数字均经 Phase 6 审计重算复核（`results/final/metric_audit.md`）；与早期报告口径冲突时，以本文与审计文件为准。

## Authors

FinGRPO-Lite project team (single contributor + AI assistant), executed on a single consumer GPU.

## 1. Abstract

We study reinforcement learning with verifiable rewards (RLVR) for financial numerical reasoning on FinQA under a tightly constrained compute budget: one RTX 4090, ~180 GPU-minutes total, Qwen2.5-1.5B-Instruct with LoRA. Across four controlled GRPO arms (E0–E4) with binary, unit-aware (UAR), and financial-calculation-aware (FCAR) rewards, direct numerical answering never exceeded 4% strict accuracy on a 100-question development set, although graded rewards improved the share of rollout groups that carry learning signal (nonzero-variance groups 2.5% → 37.5%). An E4 "recipe" arm (training pool + learning rate + steps changed simultaneously) raised UAR mean score from 0.079 to 0.109 (+38% relative), but the paired bootstrap 95% CI [−0.011, +0.070] includes zero, so we do not claim a significant improvement.

The decisive result came from changing the output representation instead of the reward: constraining the model to emit a restricted grounded program — operators over positional evidence references (C1/C2/…), with evidence binding into annotated contexts — plus a 4-minute cold-start LoRA SFT on 489 examples lifted execution accuracy on an 88-question grounded dev subset from 0% (base model, greedy) to 53.4%. We further built TwinFinQA, a counterfactually perturbed evaluation suite (CF-R relevant / CF-D distractor / CF-U unit-invariance variants, independently re-verified), and CGER, a counterfactual grounded execution reward (R = 0.5·original + 0.5·mean counterfactual) computed by re-executing the same generated program in perturbed environments at negligible CPU cost. Under the remaining budget (30 GRPO steps each, shared SFT adapter, identical pool/seed), CGER and Binary-Execution GRPO were statistically indistinguishable (greedy completions 96.6% byte-identical; all paired differences zero); graded-reward divergence events occurred in 3/480 rollouts, and the offline re-scoring audit found exactly 1/88 dev completions where CGER ≠ Binary. We therefore report CGER vs Binary as *undetermined at this budget*, not as either an improvement or a failure. The project's negative and null results are retained in full.

## 2. Motivation

Financial numerical reasoning is a natural RLVR target: correctness of a computed number is checkable without human preference labels. Two practical questions motivated this project:

1. **Reward granularity.** Binary all-or-nothing rewards give a small policy no signal about *where* a numeric answer went wrong. Financial errors are structured (unit mix-ups, base-period confusion, percent-vs-ratio slips); a reward that recognizes this structure might train more efficiently on a small budget.
2. **Truthfulness of gains.** A few points of accuracy can come from surface heuristics rather than table-grounded computation. We wanted an evaluation instrument that distinguishes real grounded computation from memorized or coincidental answers.

A third question emerged mid-project and turned out to be the most important one: **is the failure mode the reward, or the output representation itself?** A 1.5B model asked to free-form a number produces unparseable, truncated, ungrounded text; no reward can fix what the evaluator cannot parse.

## 3. Related Work

- **FinQA** (Chen et al., 2021): financial QA over earnings reports with gold numerical programs. We use the official splits and follow its task definition on a unit-explicit subset.
- **GRPO** (Shao et al., 2024, DeepSeekMath): group-relative policy optimization; our zero-variance group diagnostics follow its advantage formulation.
- **RLVR** (e.g., DeepSeek-R1): reinforcement learning with verifiable rewards. Our binary/UAR/FCAR/CGER arms are all instances of verifiable numeric rewards.
- **Process reward and counterfactual testing** in math reasoning (e.g., PRM-style step rewards) motivated CGER's "grade the same program across environments" design; we are not aware of an identical construction, but we do **not** claim novelty or SOTA — the contribution is the negative-space documentation and the budget-scale recipe.
- **Program-aided LMs** (PAL, PoT): our grounded-program representation is a restricted, evidence-cited variant; execution replaces free-form arithmetic.

## 4. Dataset and Task Definition

Official FinQA (repo `czyssrs/FinQA`, pinned `0f16e286`). Records with answers carrying an explicit `%`, `$`, or thousand/million/billion suffix are kept; bare numeric values are excluded (their scale may live only in a table heading). Prompts above the tokenizer budget are dropped. seed=42 sampling.

| split | official | qualifying | used | main exclusions |
|---|---|---|---|---|
| train | 6251 | 3539 | 512 (RL pool) | ambiguous_unit 2465 / nonnumeric 199 / missing_answer 48 |
| validation | 883 | 500 | 100 (dev) | ambiguous_unit 356 / nonnumeric 15 / missing_answer 12 |
| test | 1147 | 659 | **never used** | — |

- **Phase 1–4 task**: direct numerical answering; primary metric is rounding-aware strict accuracy (±0.1%) against `qa.answer`; auxiliary graded score UAR (1 / 0.5 / 0.2 / 0 at ±0.1% / ±1% / ±20%).
- **Phase 5 task**: grounded program generation. The model emits `PROGRAM: op(arg,arg); ...` over a whitelist (`add/subtract/multiply/divide/exp`), positional evidence references (`C3`, `#0`), and a `CONST_100` percent patch. Execution runs in a restricted interpreter; no arbitrary Python is ever executed.
- **Grounded subset conversion**: of the official train set, 3762 records were scanned (cap-stopped) and 512 converted (13.6% of scanned; **8.2% of the full official train set** — do not conflate the two denominators). 472/512 carry verified counterfactual variants. Dev: 100 kept (13.0% of 767 scanned), 89 with variants; 88 formed the grounded dev eval set.
- **Split integrity**: train/dev ID overlap is 0, but the official FinQA split has **document (ticker/year) overlap: 197 documents appear in both train and dev**, with 18 duplicated normalized questions. This is an official-split property; all dev results carry this caveat. Test labels were never accessed.

## 5. Initial Direct-Answer GRPO (E0–E4)

Setup: Qwen2.5-1.5B-Instruct + LoRA (r16/α32, BF16), GRPO (TRL 1.19.0), 4 prompts × 4 generations per step, lr 5e-6 (E1–E3). Prompt protocol P2 (answer-first, no LaTeX, `<answer>` tag) was calibrated offline: parse rate 26% → 87.5%, truncation 19.3% → 3.6%.

| arm | reward | steps | dev strict acc (n=100) |
|---|---|---|---|
| E0 | — (base) | 0 | 4.0% |
| E1 | Binary | 50 | 4.0% |
| E2 | UAR | 50 | 4.0% |
| E3 | FCAR | 50 | 4.0% |
| E4 | FCAR × dense pool × lr 1.5e-5 × 100 steps | 100 | 4.0% |

Strict accuracy never moved. Training-side diagnostics did: mean reward over the last 10 steps rose 0.006 → 0.028 → 0.049 (E1→E2→E3) and nonzero-variance group share rose 2.5% → 30% → 37.5%. E4 vs E0 paired tests (10,000-sample bootstrap, seed 42): UAR mean score diff +0.030, 95% CI [−0.011, +0.070] — **includes zero**; McNemar exact p = 1.0 on strict accuracy. E4 changed three factors simultaneously (pool 512→161, lr ×3, steps ×2), so no single-factor attribution is possible.

**We state plainly: initial direct-answer GRPO did not improve strict accuracy, and graded rewards improved the training signal without demonstrated downstream accuracy gains.**

## 6. Unit-Aware Reward (UAR)

UAR grades relative error bands: 1.0 within ±0.1%, 0.5 within ±1%, 0.2 within ±20%, else 0 (absolute cutoffs near zero; ratio→percent conversion only for percent-labeled targets, one-directional, logged per sample). Its measured effect is on the *reward distribution*: E2's nonzero-variance group share is 12× E1's. That is a real change in learning signal availability — and equally real is that 50 steps of it produced zero strict-accuracy movement. Dense rewards widen the gradient channel; they do not by themselves make a 1.5B model compute the right number.

## 7. Financial Calculation-Aware Reward (FCAR)

FCAR = strict correct → 1.0; answer matches any verified hard negative (±1% tolerance) → 0.0; otherwise fall back to UAR. Hard negatives are generated by mutating the gold program with five signatures (operand swap M1, reciprocal M2, base-period denominator M3, operator flip M4, percent↔ratio slip M5), each verified (finite, unit-compatible, outside strict tolerance, non-duplicate). Coverage: 31.5% of the pool (programs the interpreter cannot express produce no negatives). FCAR additionally cut the zero-variance share to 62.5% and concentrated reward mass on *confusable* wrong answers — the intended anti-guessing property. Downstream dev accuracy remained 4.0%.

## 8. TwinFinQA (Counterfactual Evaluation)

Programmatic variants of dev questions, each verified by re-executing the gold program and independently recomputing the correct answer (details and limitations in `docs/counterfactual_data_card.md`):

- **CF-R** (n=30 in the Phase-3-4 suite; 535 verified events in the Phase-5 pool): perturb the unique constant used by the computation; answer changes accordingly.
- **CF-D** (n=29; 550 events): perturb a distractor number; answer unchanged.
- **CF-U** (n=5; 92 events): scale all units million→thousand with program constants; ratio answers unchanged.

Result (E0–E4, direct answering): overall CF strict accuracy 3.1% for every arm; CF-D and CF-U essentially zero everywhere. The models' outputs did not depend on the perturbed evidence — a behavioral failure signal, reported as such without causal claims. The full Phase-5 grounded funnel (608 CF-R generated → 535 verified on train, etc.) and skip-reason ledger are in the data card.

## 9. Grounded Program Representation

Phase 5 changed the *output contract*. Each example is converted into an annotated context: every table/text number gets a positional ID (C1, C2, …), rendered into the prompt, and the model must emit a program over those IDs. Anti-cheating properties:

- The validator rejects any reference outside the environment, unknown operators, and bare-literal programs ("hardcoded" answers score 0).
- A program using **no C-reference at all** is rejected (pure-constant output).
- Correctness is decided by execution + numeric comparison, never by string-matching the gold program.
- Original and counterfactual environments share the same IDs, so one generated program executes in both.

Conversion coverage is the honest cost: only the subset above converts; skip reasons are fully logged. Year headers occupying reference slots are kept deliberately as distractors.

## 10. Program Cold-Start SFT

P1: LoRA SFT on 489 grounded examples (assistant-only loss, audited), 2 epochs, lr 1e-4, **3.6 minutes** on the RTX 4090. Results on the 88-question grounded dev set (greedy):

| metric | P0 base | P1 SFT |
|---|---|---|
| parse rate | 100% | 100% |
| valid-reference rate | 17.0% | **98.9%** |
| execution accuracy | **0%** | **53.4%** |
| Mode A CF transfer accuracy | 0% | 54.7% |
| false-positive program rate (cond.) | — | 0% |

P0 → P1 is decisive: 47/88 discordant pairs all favor P1, McNemar p ≈ 1.4e-14. One implementation incident is on record: TRL 1.19 requires conversational completions as message lists; the first SFT launch crashed and was fixed before any P0 result was affected.

**The main performance gain of this project comes from grounded programs + tiny SFT — not from reward shaping.** This comparison is descriptive: different output format and a filtered subset, not the same benchmark as §5.

## 11. Counterfactual Grounded Execution Reward (CGER)

CGER re-uses the same generated program: R = 0.5 × original-execution reward + 0.5 × mean reward over the sample's verified counterfactual environments (interpreter re-runs on CPU, milliseconds; zero extra model calls). If the original execution fails, CGER returns 0 without CF re-runs, hence **CGER ≤ Binary always**; divergence requires "original correct but ≥1 CF wrong."

Training comparison P2 vs P3 (both: 30 GRPO steps, lr 5e-6, identical 451-example pool, seed, and shared P1 adapter; only `reward_mode` differs):

- P3 graded events: reward distribution {0.0×277, 1.0×200, 0.5×2, 0.75×1} — **3/480 completions (0.6%)** diverged from Binary.
- Rollout-level completions were not persisted (a process flaw, recorded here), so the 3 events cannot be case-reconstructed. Offline re-scoring of all 88 dev completions under both rewards: P1 → 0 divergences; P3 → exactly 1 (`MRO/2015/page_18.pdf-4`, original correct, both Mode-A CFs wrong: Binary 1.0 vs CGER 0.5) — the only recoverable real case.
- Zero-variance groups: P2 76/120 vs P3 79/120; the arms' rollouts are independent samples, so this ±3 difference is not causally attributable group-by-group.
- Dev outcomes: accuracy 54.5% both arms; all paired differences zero; greedy completions 96.6% byte-identical.

**Conclusion: under this budget CGER vs Binary is undetermined.** Graded rewards fired rarely because post-SFT programs are mostly either fully consistent or fully wrong (P1 conditional FP 0%) — the regime where counterfactual grading has discriminative value (partially-correct programs) was rare.

## 12. Experimental Setup

- Hardware: single RTX 4090 48GB (consumer rental), 128 vCPU host; peak training memory 8.2–9.0 GB.
- Software: Python 3.12, torch 2.12.1+cu130 (host), transformers 4.57.1, trl 1.19.0, peft 0.22.0, datasets 4.4.1 (pinned; 5.x blocked by offline CUDA-kernel downloads), ModelScope for weights.
- Determinism: seed 42 everywhere; greedy decoding for all evals; identical prompts/configs across arms; P2/P3 share everything except `reward_mode`.
- Statistical method: per-sample paired analysis; exact McNemar; paired bootstrap 10,000 resamples (seed 42); CF-level comparisons cluster-resampled by original question ID (77 clusters).

## 13. Results

All numbers recomputed in the Phase 6 audit (`results/final/verified_metrics.csv`, `audit_detail.json`).

**Phase 1–4 (direct answering, dev n=100):** strict accuracy 4.0% for E0–E4; UAR mean score 0.079 → 0.109 (E4, CI includes zero); CF overall 3.1% for all arms; nonzero-variance groups 2.5% / 30% / 37.5% / 72.5% (E1/E2/E3/E4 last-10-step).

**Phase 5 (grounded dev n=88):**

| metric | P0 | P1 | P2 | P3 |
|---|---|---|---|---|
| valid ref / exec rate | 17.0% | 98.9% | 98.9% | 98.9% |
| original execution accuracy | 0% | 53.4% | 54.5% | 54.5% |
| joint (orig ∧ Mode-A CF all correct) / 88† | 0% | 47.7% | 47.7% | 47.7% |
| same, / 77 with-CF denominator | 0% | 54.5% | 54.5% | 54.5% |
| Mode A / Mode B CF accuracy | 0% | 54.7% / 53.4% | 54.7% / 54.1% | 54.7% / 54.1% |
| FP rate: /88 (cond. /orig-correct-with-CF) | 0% | 0% (0%) | 1.1% (2.3%) | 1.1% (2.3%) |

† no-CF originals count as failures in the /88 convention; both denominators are stated, neither is hidden.

Paired tests: P0→P1 +53.4pt [43.2, 63.6], p≈1.4e-14; P1→P2 +1.1pt [−2.3, +5.7], p=1.0; P2→P3 zero everywhere. Mode A (54.7%) ≈ original accuracy → SFT learned computation logic, not numeric priors. CF-D variants in grounded mode pass stably (unlike direct answering), and Mode A ≈ Mode B indicates no strong per-variant adaptation.

## 14. Reward Signal Diagnostics

| arm | mean reward (last 10 steps) | nonzero-variance groups |
|---|---|---|
| E1 Binary | 0.006 | 2.5% |
| E2 UAR | 0.028 | 30.0% |
| E3 FCAR | 0.049 | 37.5% |
| E4 | 0.083 | 27.5% (different pool/lr) |
| P2 Binary-Exec | — | 36.7% (76/120) |
| P3 CGER | — | 34.2% (79/120)* |

\* shares differ from P2 by 3 groups; arms use independent rollouts, not a paired comparison. Calibration (48 prompts × 4): binary zero-variance 89.6% vs UAR 87.5% at P0; 93.8% vs 56.3% at P2 prompts — the prompt format alone changed UAR's group variance dramatically. Coverage ≠ signal: FCAR's 31.5% hard-negative coverage is an upper bound on its extra discriminative signal, not the signal itself.

## 15. Ablation and Failure Analysis

- **Failure of direct answering**: parse failure (75.8% of baseline candidates), truncation (17.2%→3.6% after P2 prompt), and evidence-free outputs; CF-D/CF-U failures show context-insensitivity. Kept verbatim in reports.
- **E4 confound**: three simultaneous changes; direction-only observation.
- **CGER sparsity**: 3/480 events; single recoverable case; group-level effect unmeasurable.
- **FP drift**: P2/P3 introduced 1 false-positive program (orig-correct, CF-wrong) absent in P1 — a mild fragility drift consistent with Binary-only grading; CGER did not measurably counter it at this budget.
- **Data coverage**: conversion 8.2% of official train; skip ledger preserved (1639 nonnumeric/bare, 1312 binding/verification failures, 299 non-executable programs).
- **Pipeline incidents** (all documented, none affecting P0 results): TRL completion-format crash; `Decimal.normalize()` scientific-notation bug (fixed; coverage 60→64 variants); percent-variant scale-direction bug in the scanner (fixed); failed evaluations from a missing script (fast-failed, no pollution).

## 16. Compute Efficiency

GPU ledger recomputed from logs (sum of runs; E1/E2 ran concurrently, so wall clock ≈ 20 min less):

| phase | train | eval | total |
|---|---|---|---|
| 1–2 (smoke + calibration) | 3.4 | 14.3 | 17.7 |
| 3–4 (E1–E4 + evals) | 85.4 | 48.2 | 133.6 |
| 5 (SFT + P2/P3 + evals) | 10.6 | 16.7 | 27.2 |
| **project total** | **99.4** | **79.2** | **178.6 / 180 budget** |

The single most efficient intervention: P1 SFT, 3.6 minutes, +53.4 points execution accuracy on the grounded dev subset. All GRPO arms combined (E1–E4 + P2 + P3 ≈ 92 training minutes) produced no measurable accuracy movement on their respective dev sets.

## 17. Limitations

1. Single seed, small dev sets (100 / 88), dev-only results; no test-set numbers exist (budget exhausted; instance stopped).
2. Selected FinQA subset (8.2% of train converted); no claims about full-FinQA performance.
3. Official train/dev **document overlap (197 documents)** — same-report questions may appear across splits; a known FinQA property we disclose rather than hide.
4. CGER vs Binary undetermined at 30 steps; rollout completions not persisted.
5. Positional (not semantic) evidence binding; year headers occupy reference slots.
6. Counterfactual verification is programmatic, not expert-reviewed; perturbed values may be financially implausible.
7. Single model family/scale (Qwen2.5-1.5B); LoRA-only.

## 18. Reproducibility

```bash
# environment (offline server; see scripts/setup.sh)
export FIN_DATA_ROOT=/root/rivermind-data
bash scripts/setup.sh && source "$FIN_DATA_ROOT/venv/bin/activate"
bash scripts/download_finqa.sh                      # pinned 0f16e286, md5-checked
python -m src.data --raw-dir $FIN_DATA_ROOT/finqa/raw \
  --output-dir $FIN_DATA_ROOT/finqa/processed_v2 --train-size 512 --validation-size 100 --variant p2
pytest -q                                           # 68 tests

# Phase 3-4 arms
python -m src.train --config configs/{binary,uar,fcar}.yaml --data ... --output ...
bash scripts/run_evals.sh && python scripts/build_phase4_analysis.py

# Phase 5 grounded pipeline (CPU parts runnable without GPU)
python scripts/grounded_scan.py --cap 512           # build manifest + variants
python scripts/build_grounded_gpu_data.py           # SFT/GRPO/eval packs
python -m src.sft --config configs/sft_grounded.yaml ...
python -m src.train_grounded --config configs/grpo_grounded.yaml --mode binary_exec ...   # P2
python -m src.train_grounded --config configs/grpo_grounded.yaml --mode cger ...          # P3
python -m src.eval_grounded --adapter <p{0..3}> ... # 11-metric eval, Mode A/B

# Held-out test evaluation (NOT executed in this project; budget exhausted).
# Freeze protocol: model/parser/interpreter/filtering/prompt/decoding/thresholds/CF rules
# fixed before any test inference; record config hashes. CPU data construction:
python scripts/build_grounded_test.py --seed 42 --target 150   # to be run when budget allows
# then eval P1/P2/P3 (+P0) on the frozen set; report raw/scanned/qualifying/evaluated counts.
```

Artifacts: adapters, per-sample predictions, eval JSONs, training summaries, logs, manifests, this report, and the audit files are all committed under `results/`, `data/`, `docs/`. Config hashes and the artifact SHA256 manifest: `results/final/SHA256SUMS.txt`.

## 19. Conclusion

On a 180-minute single-GPU budget, the binding constraint on RLVR for a 1.5B financial model was not reward granularity but the output representation: the same model stuck at 4% strict accuracy in direct answering reached 53.4% execution accuracy once constrained to emit evidence-cited programs after 3.6 minutes of SFT. Graded rewards (UAR, FCAR) reliably improved training-signal availability (nonzero-variance groups 2.5% → 37.5%) without demonstrated accuracy gains; the E4 recipe's +38% relative UAR-mean movement has a CI including zero. Counterfactual evaluation (TwinFinQA) exposed context-insensitivity in direct answering and — inverted into a reward — became CGER, whose advantage over binary execution rewards remains undetermined at this budget (3/480 graded events; 96.6% identical greedy completions; 1/88 offline divergences). We release all numbers, negative results included, with per-sample artifacts, so every claim here can be recomputed from the repository.

## References

1. Chen, Z. et al. FinQA: A Dataset of Numerical Reasoning over Financial Data. EMNLP 2021. https://github.com/czyssrs/FinQA
2. Shao, Z. et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. arXiv:2402.03300
3. DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. 2025.
4. TRL Documentation — GRPO Trainer. https://huggingface.co/docs/trl/grpo_trainer
5. Qwen2.5 Technical Report. arXiv:2412.15115
6. Gao, L. et al. PAL: Program-aided Language Models. ICML 2023.

*License notes: FinQA is distributed under the terms of its repository (research use; verify before redistribution); Qwen2.5-1.5B-Instruct under the Apache-2.0-based Qwen license; model weights used here via ModelScope snapshots at the pinned revision. No test labels were accessed. See README for the pre-publication license checklist.*
