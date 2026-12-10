"""Diff calibration p2.json ids vs reproduced ids."""
import json
from pathlib import Path

p2 = json.loads(Path("/root/rivermind-data/results/calibration/p2.json").read_text())
calib_ids = [r["id"] for r in p2["rows"]]

records = [json.loads(l) for l in Path("/root/rivermind-data/finqa/processed_v2/train.jsonl").read_text().splitlines() if l.strip()]
idx = list(range(len(records)))
rng = random.Random("42:calibration") if False else None

import random
rng = random.Random("42:calibration")
idx = list(range(len(records)))
rng.shuffle(idx)
repro_ids = [records[i]["id"] for i in sorted(idx[:48])]

same = sum(1 for a, b in zip(calib_ids, repro_ids) if a == b)
print("matching positions:", same, "/ 48")
print("p2   head:", calib_ids[:5])
print("repro head:", repro_ids[:5])

# also check v1 order
v1 = [json.loads(l)["id"] for l in Path("/root/rivermind-data/finqa/processed/train.jsonl").read_text().splitlines() if l.strip()]
rng = random.Random("42:calibration")
idx = list(range(len(v1)))
rng.shuffle(idx)
repro_v1 = [v1[i] for i in sorted(idx[:48])]
same_v1 = sum(1 for a, b in zip(calib_ids, repro_v1) if a == b)
print("v1-based matching positions:", same_v1, "/ 48")
