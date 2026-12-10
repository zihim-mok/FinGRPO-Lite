"""Build Phase 5 GPU-ready data files from the grounded scan output.

Inputs:  data/grounded_train.jsonl, data/grounded_dev.jsonl  (from grounded_scan.py)
Outputs:
  data/sft_grounded_train.jsonl  - prompt/completion rows for P1 SFT
  data/grounded_train_grpo.jsonl - prompt + grounded_json rows for P2/P3 GRPO
  data/grounded_dev_eval.jsonl   - grounded_spec rows for eval_grounded.py
Token budget: rows whose annotated context exceeds --max-chars are dropped and
counted (server tokenizer check still applied before training).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.prompts import messages_grounded


def completion_of(rec: dict) -> str:
    return "PROGRAM: " + ", ".join(rec["grounded_program"])


def grpo_row(rec: dict) -> dict:
    spec = {
        "id": rec["id"],
        "question": rec["question"],
        "gold_value": rec["gold_answer"],
        "grounded_context": rec["grounded_context"],
        "env_original": rec["env_original"],
        "variants": [{"env": v["env"], "target": v["target_value"],
                      "grounded_context": v["grounded_context"],
                      "variant_type": v["variant_type"]}
                     for v in rec.get("variants_cf_r_d", [])],
    }
    return {"id": rec["id"], "prompt": messages_grounded(rec["grounded_context"], rec["question"]),
            "grounded_json": json.dumps(spec, ensure_ascii=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=6000,
                    help="annotated-context character budget (~2048 tokens)")
    args = ap.parse_args()

    data = ROOT / "data"
    dropped = {"sft": 0, "grpo": 0, "eval": 0}

    # ---- SFT rows (P1): all grounded train samples ----
    sft_rows = []
    for line in (data / "grounded_train.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if len(rec["grounded_context"]) > args.max_chars:
            dropped["sft"] += 1
            continue
        sft_rows.append({"id": rec["id"],
                         "prompt": messages_grounded(rec["grounded_context"], rec["question"]),
                         "completion": completion_of(rec)})
    with (data / "sft_grounded_train.jsonl").open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- GRPO rows (P2 binary exec uses the same pool as P3 CGER for fairness:
    # keep only samples WITH verified CF variants in BOTH arms) ----
    grpo_rows = []
    for line in (data / "grounded_train.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if len(rec["grounded_context"]) > args.max_chars:
            dropped["grpo"] += 1
            continue
        if not rec.get("variants_cf_r_d"):
            continue
        grpo_rows.append(grpo_row(rec))
    with (data / "grounded_train_grpo.jsonl").open("w", encoding="utf-8") as f:
        for r in grpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- dev eval rows (P0-P3) ----
    eval_rows = []
    for line in (data / "grounded_dev.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if len(rec["grounded_context"]) > args.max_chars:
            dropped["eval"] += 1
            continue
        eval_rows.append({
            "id": rec["id"], "question": rec["question"],
            "gold_value": rec["gold_answer"],
            "grounded_context": rec["grounded_context"],
            "env_original": rec["env_original"],
            "variants": [{"env": v["env"], "target": v["target_value"],
                          "grounded_context": v["grounded_context"],
                          "variant_type": v["variant_type"]}
                         for v in rec.get("variants_cf_r_d", [])],
        })
    with (data / "grounded_dev_eval.jsonl").open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps({"sft_rows": len(sft_rows), "grpo_rows": len(grpo_rows),
                      "eval_rows": len(eval_rows), "dropped_over_budget": dropped}, indent=1))


if __name__ == "__main__":
    main()
