"""Deterministic hard-negative generation from validated gold programs.

Mutations M1-M4 operate on programs; M5 operates on the canonical percent answer.
Every negative is validated: finite, unit-compatible, outside the strict-correct
tolerance of the gold answer, and not a duplicate. Records with unsupported
programs produce no negatives (FCAR degrades to UAR there).
"""
import json
from decimal import Decimal
from pathlib import Path

from .finqa_program import execute_program, mutate, parse_program
from .numerical_parser import parse_quantity
from .rewards import Thresholds

MUTATIONS = ["M1", "M2", "M3", "M4", "M5"]


def _percent_ratio_value(q) -> Decimal | None:
    """M5: percent answer expressed as its raw ratio (25% -> 0.25) or vice versa."""
    if q is None or q.kind != "percent":
        return None
    ratio = q.value / Decimal(100)
    return ratio if ratio.copy_abs() <= 1 else None


def _close(a: Decimal, b: Decimal, th: Thresholds) -> bool:
    if a * b < 0:
        return False
    delta = abs(a - b)
    if abs(b) <= th.zero_cutoff:
        return delta <= th.strict_absolute
    return delta / max(abs(b), th.epsilon) <= th.strict_relative


def generate_hard_negatives(record: dict, th: Thresholds | None = None) -> list[dict]:
    """record: {id, answer, program} with program as list or comma-separated string."""
    th = th or Thresholds()
    out = []
    program = parse_program(record.get("program"))
    gold_q = parse_quantity(record.get("answer") or "")
    if program is None or gold_q is None:
        return out
    exec_result = execute_program(program)
    if exec_result.status != "ok" or exec_result.value is None:
        return out
    prog_value = exec_result.value
    # validate gold program against the canonical answer, accepting ratio<->percent form
    aligned = _close(prog_value, gold_q.value, th)
    scale = Decimal(1)
    if not aligned and gold_q.kind == "percent":
        aligned = _close(prog_value * Decimal(100), gold_q.value, th)
        if aligned:
            scale = Decimal(100)  # program computes raw ratio; canonical is percent points
    if not aligned:
        return out
    canonical_value = gold_q.value
    canonical_unit = gold_q.kind

    seen_values: list[Decimal] = [canonical_value]

    def display(value: Decimal) -> str:
        """Format a negative in the canonical unit space so parse_quantity restores kind."""
        if canonical_unit == "percent":
            return f"{value}%"
        if canonical_unit == "currency":
            return f"${value}"
        return str(value)

    def register(mut_type, mutated_program, neg_value):
        if neg_value is None or not neg_value.is_finite():
            return
        if any(_close(neg_value, v, th) for v in seen_values):
            return  # collides with gold or an existing negative
        seen_values.append(neg_value)
        out.append({
            "sample_id": record["id"],
            "canonical_gold": record["answer"],
            "mutated_program": mutated_program,
            "mutation_type": mut_type,
            "negative_answer": display(neg_value),
            "canonical_unit": canonical_unit,
            "validation_status": "validated",
        })

    for mut in MUTATIONS[:4]:
        mutated = mutate(program, mut)
        if mutated is None:
            continue
        r = execute_program(mutated)
        if r.status != "ok" or r.value is None:
            continue
        register(mut, mutated, r.value * scale)  # same scale direction as gold validation

    # M5: ratio/percent slip on the canonical answer itself
    if canonical_unit == "percent":
        ratio_value = _percent_ratio_value(gold_q)
        if ratio_value is not None:
            register("M5", list(program), ratio_value)
    return out


def build_for_raw_dir(raw_dir: Path, processed_dir: Path, output_path: Path,
                      split: str = "train", raw_filename: str | None = None) -> dict:
    """Generate negatives for every processed record that has a validated program."""
    fname = raw_filename or f"{split}.json"
    raw = json.loads((raw_dir / fname).read_text(encoding="utf-8"))
    programs = {}
    for item in raw:
        qa = item.get("qa", {})
        if isinstance(qa, dict) and qa.get("program") is not None:
            programs[item["id"]] = {"id": item["id"], "answer": qa.get("answer"),
                                    "program": qa["program"]}
    processed_ids = [json.loads(l)["id"] for l in (processed_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    th = Thresholds()
    negatives = []
    covered = 0
    for sid in processed_ids:
        rec = programs.get(sid)
        if rec is None:
            continue
        hn = generate_hard_negatives(rec, th)
        if hn:
            covered += 1
        negatives.extend(hn)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for n in negatives:
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    stats = {"split": split, "processed_records": len(processed_ids),
             "records_with_validated_program": covered,
             "coverage_ratio": round(covered / len(processed_ids), 4) if processed_ids else None,
             "total_negatives": len(negatives),
             "by_mutation": {}}
    for n in negatives:
        stats["by_mutation"][n["mutation_type"]] = stats["by_mutation"].get(n["mutation_type"], 0) + 1
    return stats
