"""Inspect raw FinQA structure for program field."""
import json

raw = json.load(open("/root/rivermind-data/finqa/raw/train.json"))
item = raw[0]
qa = item["qa"]
for k, v in qa.items():
    if isinstance(v, str):
        print(k, "=", v[:120])
    elif isinstance(v, list):
        print(k, "= list len", len(v), "first:", json.dumps(v[0], ensure_ascii=False)[:120] if v else None)
    else:
        print(k, "=", type(v).__name__, str(v)[:80])
