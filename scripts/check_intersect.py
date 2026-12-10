"""Check intersection between calibration ids and hard-negative ids."""
import json
from pathlib import Path

neg_keys = set()
for line in Path("/root/rivermind-data/finqa/hard_negatives_train.jsonl").read_text().splitlines():
    if line.strip():
        neg_keys.add(json.loads(line)["sample_id"])
calib_ids = [r["id"] for r in json.loads(Path("/root/rivermind-data/results/calibration/p2.json").read_text())["rows"]]
inter = set(calib_ids) & neg_keys
print("calib ids:", len(calib_ids), "neg keys:", len(neg_keys), "intersection:", len(inter))
print("first 5 calib ids:", calib_ids[:5])
print("first 5 neg keys:", sorted(neg_keys)[:5])
