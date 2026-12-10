"""Phase 6: counterfactual data card statistics + representative case extraction.

Outputs:
  results/final/cf_cases.json      - 18 representative cases (mixed types/arms)
Used to build docs/counterfactual_data_card.md (human-reviewable document).
"""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"

recs = []
for f, split in [("data/grounded_train.jsonl", "train"), ("data/grounded_dev.jsonl", "dev")]:
    for l in (ROOT / f).open(encoding="utf-8"):
        recs.append(json.loads(l))

stats = {
    "records": len(recs),
    "by_split": Counter(r["split"] for r in recs),
    "with_cf": sum(1 for r in recs if r["has_cf_variant"]),
    "variant_events_by_type": Counter(),
    "verified_variant_events": Counter(),
    "cf_u_events": 0,
    "records_with_only_cf_u": 0,
}
for r in recs:
    types = [v["variant_type"] for v in r["variants"]]
    stats["variant_events_by_type"].update(types)
    if types and all(t == "CF-U" for t in types):
        stats["records_with_only_cf_u"] += 1

# case selection: 6 CF-R, 6 CF-D, 2 CF-U, 4 multi-variant records; spread over companies
cases = []
seen_docs = set()
buckets = {"CF-R": [], "CF-D": [], "CF-U": []}
for r in recs:
    for v in r["variants"]:
        buckets[v["variant_type"]].append((r, v))

def pick(bucket, n, rng_offset=0):
    out, i = [], rng_offset
    for r, v in bucket:
        doc = r["id"].split("/")[0]
        if doc in seen_docs:
            continue
        out.append((r, v)); seen_docs.add(doc); i += 1
        if len(out) >= n:
            break
    return out, i

def render(r, v):
    # find which env slots changed
    changed = {k: (r["env_original"].get(k), v["env"].get(k))
               for k in v["env"] if v["env"].get(k) != r["env_original"].get(k)}
    return {
        "id": v["variant_id"],
        "original_id": r["id"],
        "split": r["split"],
        "question": r["question"],
        "gold_answer": r["gold_answer"],
        "gold_program_grounded": r["grounded_program"],
        "variant_type": v["variant_type"],
        "changed_slots": changed,
        "new_answer": v["new_answer"],
        "n_evidence_refs": r["n_evidence_refs"],
        "context_head": r["grounded_context"][:600],
    }

sel, i = pick(buckets["CF-R"], 6)
sel += pick(buckets["CF-D"], 6, i)[0]
sel += pick(buckets["CF-U"], 2, i)[0]
for r, v in sel:
    cases.append(render(r, v))
# multi-variant records
multi = [r for r in recs if len(r["variants"]) >= 2][:4]
for r in multi:
    cases.append({
        "id": r["id"] + "::multi",
        "original_id": r["id"], "split": r["split"], "question": r["question"],
        "gold_answer": r["gold_answer"], "gold_program_grounded": r["grounded_program"],
        "variant_type": "MULTI", "n_variants": len(r["variants"]),
        "variant_ids": [v["variant_id"] for v in r["variants"]],
        "new_answers": [v["new_answer"] for v in r["variants"]],
        "n_evidence_refs": r["n_evidence_refs"],
        "context_head": r["grounded_context"][:600],
    })

(OUT / "cf_cases.json").write_text(json.dumps(
    {"stats": {k: dict(v) if isinstance(v, Counter) else v for k, v in stats.items()},
     "cases": cases}, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"stats": {k: dict(v) if isinstance(v, Counter) else v for k, v in stats.items()},
                  "n_cases": len(cases)}, ensure_ascii=False, indent=1))
