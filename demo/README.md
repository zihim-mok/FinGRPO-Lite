# FinGRPO-Lite Inference Demo

A minimal CLI that runs the grounded-program pipeline on real FinQA questions and
prints every intermediate artifact: the annotated evidence table, the generated
program, legality validation, a step-by-step execution trace, the final value,
and counterfactual re-execution results.

Safety: model-generated text is never executed as Python. All arithmetic goes
through the whitelist interpreter (`src/grounded_program.py` -> `src/finqa_program.py`),
which has no `eval`/`exec`, no I/O, and rejects bare literals and unknown operators.

## Modes

**Replay (CPU-only, fully reproducible):** uses the exact completions recorded in
`results/phase5_predictions/*.jsonl` for the same question IDs — clearly labelled
as replay, never presented as live model output:

```bash
python demo/run_demo.py --case demo/cases/case1_success_multi_cf.json --replay
```

**Live generation:** loads the base model and (optionally) a P1/P3 LoRA adapter:

```bash
python demo/run_demo.py --case demo/cases/case1_success_multi_cf.json \
  --model /path/to/Qwen2.5-1.5B-Instruct \
  --adapter /path/to/phase5/p1_sft/adapter     # or .../p3_cger/adapter
```

Default recommendation is the P1 SFT checkpoint (dev-stage default; the demo does
not pick a model based on test performance).

## Cases (all built from real project artifacts by `scripts/make_demo_cases.py`)

| file | sample | what it shows |
|---|---|---|
| `case1_success_multi_cf.json` | AOS/2004 | P1 success; program + both CF variants pass |
| `case2_success_single_cf.json` | GIS/2012 | P1 success with rounding-aware strict match (78.25% vs 78.3%) |
| `case3_model_failure.json` | ETR/2004 | P1 failure: legal program, wrong quantity; CF also fails |
| `case4_cger_divergence.json` | MRO/2015 | the only recoverable CGER-vs-Binary divergence: original correct, both CF wrong (Binary 1.0 vs CGER 0.5) |
| `case5_base_model_guards.json` | PNC/2013 | base model without SFT: malformed program rejected by validation (anti-cheat) |

Case files contain only the data record (context, environments, gold value) — no
prediction is hardcoded; outputs come from the model or the recorded artifacts.
