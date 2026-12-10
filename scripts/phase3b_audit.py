"""Phase 3B: audit qa.answer vs qa.exe_ans alignment on 30 sampled records.

Decides and locks the primary accuracy metric. CPU-only.
"""
import json
import random
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, "/root/rivermind-data/code")
from src.numerical_parser import parse_quantity  # noqa: E402
from src.rewards import Thresholds  # noqa: E402

th = Thresholds()
raw = json.load(open("/root/rivermind-data/finqa/raw/train.json"))

# deterministic 30-record sample from the 512-record train pool (same derivation family)
processed_ids = [json.loads(l)["id"] for l in
                 Path("/root/rivermind-data/finqa/processed_v2/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
by_id = {r["id"]: r for r in raw if isinstance(r, dict)}
pool = [by_id[i] for i in processed_ids if i in by_id]
rng = random.Random("42:audit30")
rng.shuffle(pool)
sample = pool[:30]

out_rows = []
n_exact = n_rounding = n_mismatch = n_noexe = 0
for rec in sample:
    qa = rec["qa"]
    ans_q = parse_quantity(qa.get("answer") or "")
    exe = qa.get("exe_ans")
    row = {"id": rec["id"], "answer": qa.get("answer"), "exe_ans": exe,
           "program": qa.get("program"), "question": qa.get("question")}
    try:
        exe_d = Decimal(str(exe))
    except Exception:
        row["alignment"] = "exe_not_numeric"
        n_noexe += 1
        out_rows.append(row)
        continue
    if ans_q is None:
        row["alignment"] = "answer_not_numeric"
        n_noexe += 1
        out_rows.append(row)
        continue
    rel = abs(exe_d - ans_q.value) / max(abs(ans_q.value), Decimal("0.000001"))
    # exe_ans for percent questions is usually the raw ratio; normalize before comparing
    rel_pct = abs(exe_d * 100 - ans_q.value) / max(abs(ans_q.value), Decimal("0.000001")) \
        if ans_q.kind == "percent" else None
    if rel <= th.strict_relative or (rel_pct is not None and rel_pct <= th.strict_relative):
        row["alignment"] = "exact"
        row["rel_diff"] = float(min(rel, rel_pct) if rel_pct is not None else rel)
        n_exact += 1
    elif rel <= Decimal("0.01") or (rel_pct is not None and rel_pct <= Decimal("0.01")):
        row["alignment"] = "rounding"
        row["rel_diff"] = float(min(rel, rel_pct) if rel_pct is not None else rel)
        n_rounding += 1
    else:
        row["alignment"] = "mismatch"
        row["rel_diff"] = float(min(rel, rel_pct) if rel_pct is not None else rel)
        n_mismatch += 1
    if rel_pct is not None:
        row["exe_is_ratio_form"] = rel_pct < rel
    out_rows.append(row)

Path("/root/rivermind-data/results/phase3").mkdir(parents=True, exist_ok=True)
Path("/root/rivermind-data/results/phase3/answer_exe_audit.json").write_text(
    json.dumps({"n": len(out_rows), "exact": n_exact, "rounding": n_rounding,
                "mismatch": n_mismatch, "non_numeric": n_noexe, "rows": out_rows},
               ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"n": len(out_rows), "exact": n_exact, "rounding": n_rounding,
                  "mismatch": n_mismatch, "non_numeric": n_noexe}, indent=2))
