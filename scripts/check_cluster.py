"""Check whether negative-carrying records cluster in pool positions."""
import json
from pathlib import Path

neg_keys = set()
for line in Path("/root/rivermind-data/finqa/hard_negatives_train.jsonl").read_text().splitlines():
    if line.strip():
        neg_keys.add(json.loads(line)["sample_id"])

pool_ids = [json.loads(l)["id"] for l in Path("/root/rivermind-data/finqa/processed_v2/train.jsonl").read_text().splitlines() if l.strip()]
positions = [i for i, sid in enumerate(pool_ids) if sid in neg_keys]
print("pool size:", len(pool_ids), "neg records:", len(positions))
print("positions head:", positions[:30])
print("positions tail:", positions[-10:])
print("mean position:", sum(positions) / len(positions))

# how many of the FIRST 48 pool positions have negatives?
first48 = sum(1 for p in positions if p < 48)
print("neg records within first 48 pool positions:", first48)
