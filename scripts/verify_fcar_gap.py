"""Verify FCAR==UAR zero-match is a real result, not a plumbing bug."""
import json
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, "/root/rivermind-data/code")
from src.numerical_parser import extract_answer, parse_quantity, normalize_pair  # noqa: E402
from src.reward_audit import load_negatives_map  # noqa: E402

neg_map = load_negatives_map(Path("/root/rivermind-data/finqa/hard_negatives_train.jsonl"))
data = json.loads(Path("/root/rivermind-data/results/calibration/p2.json").read_text(encoding="utf-8"))

n_rows_with_neg = 0
n_cands = 0
n_distinct_preds = set()
closest = []
for row in data["rows"]:
    negs = neg_map.get(row["id"], [])
    if not negs:
        continue
    n_rows_with_neg += 1
    gold_q = parse_quantity(row["answer"])
    allow = gold_q is not None and gold_q.kind == "percent"
    for cand in row["candidates"]:
        n_cands += 1
        ex = extract_answer(cand["text"])
        pred = parse_quantity(ex) if ex else None
        if pred is None:
            continue
        n_distinct_preds.add(str(pred.value))
        for neg in negs:
            nq = parse_quantity(neg)
            if nq is None:
                continue
            nn = normalize_pair(pred, nq, allow_ratio=allow)
            if nn is None:
                continue
            x, y = nn
            if x * y < 0:
                continue
            rel = abs(x - y) / max(abs(y), Decimal("0.000001"))
            closest.append((rel, row["id"], ex, neg))
closest.sort(key=lambda t: t[0])
print(f"rows with negatives: {n_rows_with_neg}, candidates: {n_cands}, distinct preds: {len(n_distinct_preds)}")
print("closest 8 pred-vs-negative relative gaps:")
for rel, sid, pred, neg in closest[:8]:
    print(f"  rel={rel:.4f} id={sid} pred={pred} neg={neg}")
print("negatives_map size:", len(neg_map))
