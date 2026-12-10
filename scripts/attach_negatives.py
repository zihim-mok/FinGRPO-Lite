"""Attach negatives_json column to processed jsonl + generate dev negatives."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/root/rivermind-data/code")
from src.hard_negatives import build_for_raw_dir  # noqa: E402

BASE = Path("/root/rivermind-data")
RAW = BASE / "finqa" / "raw"
V2 = BASE / "finqa" / "processed_v2"

# dev negatives too (for offline FCAR audit / eval-time scoring)
stats_dev = build_for_raw_dir(RAW, V2, BASE / "finqa" / "hard_negatives_dev.jsonl", split="validation", raw_filename="dev.json")
print("dev:", stats_dev)


def load_neg(path):
    m = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        m.setdefault(rec["sample_id"], []).append(rec["negative_answer"])
    return m


for split, hn_file in [("train", "hard_negatives_train.jsonl"), ("validation", "hard_negatives_dev.jsonl")]:
    neg = load_neg(BASE / "finqa" / hn_file)
    src = V2 / f"{split}.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    n_with = 0
    for row in rows:
        negs = neg.get(row["id"], [])
        if negs:
            n_with += 1
        row["negatives_json"] = json.dumps(negs, ensure_ascii=False)
        out.append(row)
    with src.open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{split}: {n_with}/{len(out)} records carry negatives")
