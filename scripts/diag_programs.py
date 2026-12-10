"""Diagnose FinQA gold-program coverage for the restricted interpreter."""
import json
import sys
from collections import Counter

sys.path.insert(0, "/root/rivermind-data/code")
from src.finqa_program import execute_program  # noqa: E402
from src.numerical_parser import parse_quantity  # noqa: E402
from src.rewards import Thresholds  # noqa: E402

raw = json.load(open("/root/rivermind-data/finqa/raw/train.json"))
th = Thresholds()
status = Counter()
ops = Counter()
aligned = 0
checked = 0
examples = []
for item in raw[:400]:
    qa = item.get("qa", {})
    prog = qa.get("program")
    if not isinstance(prog, list) or not prog:
        continue
    checked += 1
    for elem in prog:
        if isinstance(elem, str):
            ops[elem.split("(")[0]] += 1
    r = execute_program(prog)
    status[r.status] += 1
    if r.status == "ok":
        q = parse_quantity(qa.get("answer") or "")
        if q is not None:
            ok = abs(r.value - q.value) / max(abs(q.value), Decimal("0.000001")) <= th.strict_relative
            if not ok and q.kind == "percent":
                ok = abs(r.value * 100 - q.value) / abs(q.value) <= th.strict_relative
            if ok:
                aligned += 1
            elif len(examples) < 5:
                examples.append({"id": item["id"], "prog": prog, "exe": str(r.value), "ans": qa.get("answer")})
print("checked:", checked)
print("status:", dict(status))
print("aligned:", aligned)
print("top ops:", ops.most_common(15))
print("misaligned examples:")
for e in examples:
    print(" ", json.dumps(e, ensure_ascii=False)[:220])
