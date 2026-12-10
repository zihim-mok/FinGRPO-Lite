"""Phase 3E: offline reward audit — score existing completions with Binary/UAR/FCAR."""
import json
from collections import Counter
from pathlib import Path

from .rewards import Thresholds, score


def audit_completions(rows: list[dict], negatives_map: dict[str, list[str]],
                      thresholds: Thresholds | None = None,
                      match_tolerance=0.01) -> dict:
    """rows: [{id, answer, allow_ratio, candidates: [{text, ...}]}]"""
    th = thresholds or Thresholds()
    from decimal import Decimal

    tol = Decimal(str(match_tolerance))
    per_row = []
    dist = {"binary": Counter(), "uar": Counter(), "fcar": Counter()}
    zero_var = {"binary": 0, "uar": 0, "fcar": 0}
    nonzero_var_groups = {"binary": 0, "uar": 0, "fcar": 0}
    hn_match = 0
    uar_partial_cancelled = 0
    order_changes = 0
    groups = 0
    cases = []
    hn_matched_total = 0
    for row in rows:
        gold = row["answer"]
        allow = row.get("allow_ratio", False)
        negs = negatives_map.get(row["id"], [])
        scores = {m: [] for m in dist}
        for cand in row["candidates"]:
            text = cand["text"] if isinstance(cand, dict) else cand
            for mode in dist:
                s = score(text, gold, mode, allow_ratio=allow, thresholds=th,
                          negatives=negs, match_tolerance=tol)
                scores[mode].append(s)
                dist[mode][s] += 1
        groups += 1
        for mode in dist:
            if len(set(scores[mode])) == 1:
                zero_var[mode] += 1
            else:
                nonzero_var_groups[mode] += 1
        # hard-negative matches and partial-cancel count under FCAR
        for cand, s_uar, s_fcar in zip(row["candidates"], scores["uar"], scores["fcar"]):
            text = cand["text"] if isinstance(cand, dict) else cand
            matched = False
            if negs:
                from .numerical_parser import extract_answer, parse_quantity, normalize_pair

                ex = extract_answer(text)
                pred = parse_quantity(ex) if ex else None
                if pred is not None:
                    for neg in negs:
                        nq = parse_quantity(neg)
                        if nq is None:
                            continue
                        nn = normalize_pair(pred, nq, allow_ratio=allow)
                        if nn is None:
                            continue
                        x, y = nn
                        if x * y >= 0 and abs(x - y) / max(abs(y), Decimal("0.000001")) <= tol:
                            matched = True
                            break
            if matched:
                hn_match += 1
                if s_uar > 0 and s_fcar == 0:
                    uar_partial_cancelled += 1
                    if len(cases) < 12:
                        cases.append({"id": row["id"], "gold": gold, "negatives": negs,
                                      "prediction": extract_answer(text), "uar": s_uar, "fcar": s_fcar,
                                      "text_tail": (text[-160:] if isinstance(text, str) else "")})
        # pairwise order change between UAR and FCAR over candidate pairs
        for i in range(len(scores["uar"])):
            for j in range(i + 1, len(scores["uar"])):
                a_u, b_u = scores["uar"][i], scores["uar"][j]
                a_f, b_f = scores["fcar"][i], scores["fcar"][j]
                if (a_u > b_u) != (a_f > b_f) or (a_u < b_u) != (a_f < b_f):
                    order_changes += 1
        per_row.append({"id": row["id"], "scores": scores})
    total = sum(dist["binary"].values())
    return {
        "total_candidates": total, "total_groups": groups,
        "reward_distribution": {m: {str(k): v for k, v in c.items()} for m, c in dist.items()},
        "reward_mean": {m: round(sum(k * v for k, v in c.items()) / total, 4) for m, c in dist.items()},
        "nonzero_reward_ratio": {m: round(sum(v for k, v in c.items() if k > 0) / total, 4) for m, c in dist.items()},
        "zero_variance_group_ratio": {m: round(zero_var[m] / groups, 4) for m in dist},
        "nonzero_variance_groups": nonzero_var_groups,
        "hard_negative_match_rate": round(hn_match / total, 4) if total else None,
        "uar_partial_cancelled_by_fcar": uar_partial_cancelled,
        "pairwise_order_changes_uar_vs_fcar": order_changes,
        "explainable_cases": cases,
    }


def load_negatives_map(path: Path) -> dict[str, list[str]]:
    m: dict[str, list[str]] = {}
    if not path.is_file():
        return m
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        m.setdefault(rec["sample_id"], []).append(rec["negative_answer"])
    return m
