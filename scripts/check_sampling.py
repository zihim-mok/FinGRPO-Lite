"""Reproduce calibration sampling and check positions."""
import json
import random
from pathlib import Path

records = [json.loads(l) for l in Path("/root/rivermind-data/finqa/processed_v2/train.jsonl").read_text().splitlines() if l.strip()]
idx = list(range(len(records)))
rng = random.Random("42:calibration")
rng.shuffle(idx)
chosen_positions = sorted(idx[:48])
neg_keys = set()
for line in Path("/root/rivermind-data/finqa/hard_negatives_train.jsonl").read_text().splitlines():
    if line.strip():
        neg_keys.add(json.loads(line)["sample_id"])

ids = [r["id"] for r in records]
hits = sum(1 for p in chosen_positions if ids[p] in neg_keys)
print("chosen positions head:", chosen_positions[:15])
print("chosen positions tail:", chosen_positions[-5:])
print("hits:", hits)
