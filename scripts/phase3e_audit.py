"""Phase 3E: offline reward audit on calibration outputs (P2). CPU-only."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/root/rivermind-data/code")
from src.reward_audit import audit_completions, load_negatives_map  # noqa: E402

BASE = Path("/root/rivermind-data")
neg_map = load_negatives_map(BASE / "finqa" / "hard_negatives_train.jsonl")

rows_all = []
for variant in ["p0", "p1", "p2"]:
    data = json.loads((BASE / "results" / "calibration" / f"{variant}.json").read_text(encoding="utf-8"))
    for row in data["rows"]:
        # allow_ratio not stored in calibration rows; recompute from gold string form
        from src.numerical_parser import parse_quantity

        q = parse_quantity(row["answer"])
        rows_all.append({"variant": variant, "id": row["id"], "answer": row["answer"],
                         "allow_ratio": q is not None and q.kind == "percent",
                         "candidates": row["candidates"]})

out = {}
for variant in ["p0", "p1", "p2"]:
    rows = [r for r in rows_all if r["variant"] == variant]
    res = audit_completions(rows, neg_map, match_tolerance=0.01)
    out[variant] = res

(BASE / "results" / "reward_audit").mkdir(parents=True, exist_ok=True)
(BASE / "results" / "reward_audit" / "calibration_reward_audit.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for variant, res in out.items():
    print(f"== {variant} ==")
    print("reward_mean:", res["reward_mean"], "| nonzero_ratio:", res["nonzero_reward_ratio"])
    print("zero_var:", res["zero_variance_group_ratio"], "| hn_match_rate:", res["hard_negative_match_rate"],
          "| partial_cancelled:", res["uar_partial_cancelled_by_fcar"],
          "| order_changes:", res["pairwise_order_changes_uar_vs_fcar"])
print("explainable cases:", len(out["p2"]["explainable_cases"]))
