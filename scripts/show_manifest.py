"""Print preprocessing manifest statistics."""
import json

m = json.load(open("/root/rivermind-data/finqa/processed/manifest.json"))
print("seed:", m["seed"], "| context_budget:", m["context_budget"])
for name, s in m["splits"].items():
    print(f"{name}: raw={s['raw_count']} eligible={s['eligible_count']} selected={s['selected_count']}")
    for reason, count in s["filtered"].items():
        print(f"  filtered[{reason}] = {count}")
