"""Phase 3A: offline audit of all 128 baseline candidates. No GPU, no regeneration.

Classifies each candidate with multi-label error taxonomy plus a mutually exclusive
primary failure. Includes a conservative final-answer fallback extractor that runs
BEFORE any gold answer is consulted (extracts only from explicit final-answer markers).
"""
import json
import re
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.numerical_parser import parse_quantity  # noqa: E402

BASELINE = Path(__file__).resolve().parent.parent / "results" / "smoke_baseline.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "phase3"

_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)
_ANY_TAG = re.compile(r"</?answer\b", re.I)

# Conservative final-answer fallback markers (diagnosis only, never used for rewards).
_MARKERS = [
    re.compile(r"final answer[:\s]*[:\-]?\s*(?P<v>[^.\n]+)", re.I),
    re.compile(r"answer[:\s]+is[:\s]*(?P<v>[^.\n]+)", re.I),
    re.compile(r"therefore[,:]\s*(?P<v>[^.\n]+)", re.I),
    re.compile(r"^answer[:\s]*[:\-]?\s*(?P<v>[^.\n]+)", re.I | re.M),
]
_VALUE = re.compile(
    r"(?P<opening>\()?\s*(?P<sign>-)?\s*(?P<currency>\$)?\s*"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?P<exp>[eE][+-]?\d+)?\s*(?P<scale>thousand|million|billion)?\s*"
    r"(?P<pct>%|percent)?\s*(?P<closing>\))?",
    re.I,
)


def fallback_extract(text: str) -> str | None:
    """Conservative extractor: last explicit final-answer statement, first value after it."""
    if not isinstance(text, str):
        return None
    best = None
    for marker in _MARKERS:
        for m in marker.finditer(text):
            tail = m.group("v")
            vm = _VALUE.search(tail)
            if vm:
                candidate = vm.group(0).strip().rstrip(".")
                best = candidate  # keep the LAST marker occurrence in the text
    return best


def classify_candidate(text: str, gold: str, allow_ratio: bool, binary_reward: float) -> dict:
    labels: set[str] = set()
    parsed = None
    n_tags = len(_TAG.findall(text)) if isinstance(text, str) else 0
    n_any = len(_ANY_TAG.findall(text)) if isinstance(text, str) else 0
    if n_tags >= 1:
        parsed_values = [v.strip() for v in _TAG.findall(text)]
        parsed_qs = [parse_quantity(v) for v in parsed_values]
        valid = [q for q in parsed_qs if q is not None]
        if len(parsed_values) > 1:
            labels.add("multiple_conflicting_answers")
        if n_any != 2 * n_tags or (n_tags == 1 and not valid):
            labels.add("malformed_answer_tag")
        if n_tags == 1 and valid:
            parsed = parsed_values[0]
            pred_q = valid[0]
        elif valid:
            parsed = parsed_values[-1]
            pred_q = valid[-1]
    if not labels and parsed is None:
        labels.add("missing_answer_tag")

    # numeric-level labels only when a prediction is available
    pred_kind = None
    if parsed is not None:
        pred_q2 = parse_quantity(parsed)
        gold_q = parse_quantity(gold)
        if pred_q2 is not None and gold_q is not None:
            pred_kind = pred_q2.kind
            from src.rewards import score

            strict = score(f"<answer>{parsed}</answer>", gold, "binary", allow_ratio=allow_ratio)
            if strict == 1.0:
                labels.add("strict_correct")
            else:
                labels.add("numeric_error")
                if pred_q2.value * gold_q.value < 0:
                    labels.add("sign_error")
                # percent scaling: pred bare ratio vs gold percent (or vice versa magnitude slip)
                if gold_q.kind == "percent" and pred_q2.kind == "number" and abs(pred_q2.value) <= 1:
                    labels.add("percent_scaling_error")
                elif gold_q.kind == "percent" and pred_q2.kind == "percent":
                    pass
                elif pred_q2.kind != gold_q.kind and pred_kind is not None:
                    labels.add("unit_mismatch")
                if gold_q.kind in ("percent", "currency") and pred_q2.kind == "number" and abs(pred_q2.value) > 1:
                    labels.add("missing_unit")

    if isinstance(text, str) and not labels & {"strict_correct"}:
        # truncation label regardless of tag presence
        pass
    return {"labels": sorted(labels), "parsed_value": parsed, "fallback_value": None}


def primary_failure(labels: set[str], truncated: bool, has_usable_pred: bool) -> str:
    if "strict_correct" in labels:
        return "Strict Correct"
    if truncated and "missing_answer_tag" in labels:
        return "Truncated Completion"
    if "missing_answer_tag" in labels:
        return "Missing Answer Tag"
    if "malformed_answer_tag" in labels:
        return "Malformed Answer Tag"
    if "multiple_conflicting_answers" in labels:
        return "Multiple Conflicting Answers"
    if "sign_error" in labels:
        return "Sign Error"
    if "percent_scaling_error" in labels:
        return "Percent Scaling Error"
    if "unit_mismatch" in labels:
        return "Unit Mismatch"
    if "missing_unit" in labels:
        return "Missing Unit"
    if "numeric_error" in labels:
        return "Numeric Error"
    return "Unresolved"


def main():
    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    rows = data["rows"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    audit_rows = []
    for row in rows:
        gold = row["answer"]
        for ci, cand in enumerate(row["candidates"]):
            text = cand["text"]
            info = classify_candidate(text, gold, None, cand["binary_reward"])
            labels = set(info["labels"])
            has_pred = info["parsed_value"] is not None
            fallback = None
            fallback_q = None
            if not has_pred:
                fallback = fallback_extract(text)
                if fallback:
                    fallback_q = parse_quantity(fallback)
            primary = primary_failure(labels, cand["truncated"], has_pred)
            audit_rows.append({
                "id": row["id"], "candidate_index": ci, "gold": gold,
                "parsed_value": info["parsed_value"], "fallback_value": fallback,
                "fallback_parseable": fallback_q is not None,
                "labels": info["labels"], "primary_failure": primary,
                "truncated": cand["truncated"], "completion_tokens": cand["completion_tokens"],
                "binary_reward": cand["binary_reward"], "uar_reward": cand["uar_reward"],
                "text": text,
            })

    # write jsonl (full audit incl. text)
    with (OUT_DIR / "output_audit.jsonl").open("w", encoding="utf-8") as f:
        for r in audit_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # taxonomy CSV (without text)
    import csv

    primary_counts = Counter(r["primary_failure"] for r in audit_rows)
    label_counts = Counter(l for r in audit_rows for l in r["labels"])
    with (OUT_DIR / "error_taxonomy.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["primary_failure", "count", "share"])
        for k, v in primary_counts.most_common():
            w.writerow([k, v, round(v / len(audit_rows), 4)])
        w.writerow([])
        w.writerow(["label", "count", "share"])
        for k, v in label_counts.most_common():
            w.writerow([k, v, round(v / len(audit_rows), 4)])

    # fallback recovery analysis (extractor ran BEFORE consulting gold; scoring happens now)
    failed = [r for r in audit_rows if r["primary_failure"] not in ("Strict Correct",)]
    recovered = [r for r in failed if r["fallback_parseable"]]
    from src.rewards import Thresholds, score

    th = Thresholds()
    rec_correct = rec_wrong = 0
    for r in recovered:
        s = score(f"<answer>{r['fallback_value']}</answer>", r["gold"], "binary", allow_ratio=None)
        if s == 1.0:
            rec_correct += 1
        else:
            rec_wrong += 1
            r["recovered_wrong"] = True

    stats = {
        "total_candidates": len(audit_rows),
        "strict_parser_success": sum(1 for r in audit_rows if r["parsed_value"] is not None),
        "old_parse_rate": round(sum(1 for r in audit_rows if r["parsed_value"] is not None) / len(audit_rows), 4),
        "fallback_recovered": len(recovered),
        "recovery_rate_over_failures": round(len(recovered) / len(failed), 4) if failed else None,
        "recovered_strict_correct": rec_correct,
        "recovered_numeric_wrong": rec_wrong,
        "primary_failure_counts": dict(primary_counts),
        "label_counts": dict(label_counts),
        "truncated_count": sum(1 for r in audit_rows if r["truncated"]),
    }
    (OUT_DIR / "audit_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
