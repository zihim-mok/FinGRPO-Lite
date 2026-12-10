"""Debug why M1-M4 mutants are not registering."""
import json
import sys

sys.path.insert(0, "/root/rivermind-data/code")
from src.finqa_program import execute_program, mutate  # noqa: E402
from src.hard_negatives import generate_hard_negatives  # noqa: E402
from src.numerical_parser import parse_quantity  # noqa: E402

raw = json.load(open("/root/rivermind-data/finqa/raw/train.json"))
programs = {}
for item in raw:
    qa = item.get("qa", {})
    if isinstance(qa, dict) and qa.get("program") is not None:
        programs[item["id"]] = {"id": item["id"], "answer": qa.get("answer"), "program": qa["program"]}

# find records that produced M5 only
shown = 0
for sid, rec in list(programs.items()):
    negs = generate_hard_negatives(rec)
    if negs and all(n["mutation_type"] == "M5" for n in negs) and shown < 3:
        shown += 1
        prog = rec["program"]
        print("=" * 70)
        print("id:", sid, "| answer:", rec["answer"])
        print("program:", prog)
        r = execute_program(prog)
        print("exec:", r.status, str(r.value))
        for mut in ["M1", "M2", "M3", "M4"]:
            m = mutate(prog if isinstance(prog, list) else None, mut)
            print(f"  {mut}: mutate->", m)
            if m:
                rr = execute_program(m)
                print(f"  {mut}: exec->", rr.status, str(rr.value))
    if shown >= 3:
        break
