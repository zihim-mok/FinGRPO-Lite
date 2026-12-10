"""Build demo case files from REAL project artifacts (no hardcoded predictions).

Each case file contains only the data record (context, environments, gold value);
the model output comes either from live generation or from the recorded
prediction artifacts at replay time.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "demo" / "cases"
CASES.mkdir(parents=True, exist_ok=True)

dev = {r["id"]: r for r in map(json.loads, (ROOT / "data/grounded_dev_eval.jsonl").open(encoding="utf-8"))}

def pred(arm):
    return {r["id"]: r for r in map(json.loads,
            (ROOT / "results/phase5_predictions" / f"{arm}.jsonl").open(encoding="utf-8"))}

P1, P0, P3 = pred("p1_sft"), pred("p0_base"), pred("p3_cger")

SELECTION = [
    ("case1_success_multi_cf.json", "AOS/2004/page_11.pdf-2", "p1_sft",
     "P1 SFT success: original correct, both CF variants correct"),
    ("case2_success_single_cf.json", "GIS/2012/page_64.pdf-2", "p1_sft",
     "P1 SFT success with one CF variant"),
    ("case3_model_failure.json", "ETR/2004/page_213.pdf-2", "p1_sft",
     "P1 SFT failure: generated program computes the wrong quantity"),
    ("case4_cger_divergence.json", "MRO/2015/page_18.pdf-4", "p3_cger",
     "The only recoverable CGER-vs-Binary divergence: original correct, both CF wrong"),
    ("case5_base_model_guards.json", "PNC/2013/page_207.pdf-1", "p0_base",
     "Base model without SFT: anti-cheat guards in action (invalid/ungrounded output)"),
]

for fname, qid, arm, note in SELECTION:
    rec = dev[qid]
    case = {
        "id": qid,
        "note": note,
        "default_replay_arm": arm,
        "question": rec["question"],
        "gold_value": rec["gold_value"],
        "grounded_context": rec["grounded_context"],
        "env_original": rec["env_original"],
        "variants": rec.get("variants", []),
    }
    (CASES / fname).write_text(json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
    p = (P1 if arm == "p1_sft" else P3 if arm == "p3_cger" else P0)[qid]
    print(f"{fname}: {qid}  [{arm}]  orig_correct={p['original']['correct']} "
          f"status={p['original']['status']} program={p['program']}")
print("case files written to", CASES)
