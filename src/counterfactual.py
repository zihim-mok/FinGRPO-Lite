"""TwinFinQA: counterfactual financial numerical reasoning variants.

CF-R: perturb a number that participates in the gold program (constant located in
      exactly one context position); recompute the program for the new answer.
CF-D: perturb a unique context number that does not participate in the program;
      the gold answer must remain unchanged.
CF-U: unit rescaling (millions -> thousands) applied consistently to the table,
      header tokens and program constants; ratio answers must stay invariant.

All transformations are deterministic (seeded), program-verified, and skip any
sample that cannot be modified unambiguously. Gold programs and answers are used
only by the generator/evaluator, never shown to the model.
"""
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
from pathlib import Path
import json
import re

from .data import context_text
from .finqa_program import execute_program, parse_program
from .numerical_parser import parse_quantity
from .prompts import messages

_MULTS_CF_R = [Decimal("1.5"), Decimal("2"), Decimal("0.5"), Decimal("1.25"), Decimal("3"), Decimal("0.8")]
_MULTS_CF_D = [Decimal("2"), Decimal("1.5"), Decimal("3")]
_SCALE_TOKENS = re.compile(r"\b(millions?)\b", re.I)
_NUM_IN_TEXT = re.compile(r"-?\$?\(?\d[\d,]*(?:\.\d+)?\)?%?")


def _plain(d: Decimal) -> str:
    """Decimal -> plain string, never scientific notation, no trailing zeros."""
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def _render(value: Decimal, template: str) -> str:
    """Format value the same way an original context token was formatted."""
    if value is None:
        return template
    neg = value < 0
    s = f"{abs(value):f}".rstrip("0").rstrip(".") if "." in f"{value:f}" else f"{abs(value):f}"
    if "," in template:
        int_part, _, frac = s.partition(".")
        groups = []
        while len(int_part) > 3:
            groups.insert(0, int_part[-3:])
            int_part = int_part[:-3]
        s = ",".join([int_part] + groups) + (("." + frac) if frac else "")
    out = s
    if "$" in template:
        out = "$" + out
    if "(" in template and ")" in template:
        out = f"({out})"
    if neg:
        out = "-" + out if not out.startswith("(") else out
    if "%" in template:
        out = out + "%"
    return out


def _variants_of(token: str) -> list[str]:
    """Generate plausible context renderings of a program constant token."""
    q = parse_quantity(token)
    if q is None:
        return [token]
    v = q.value
    if v is None:
        return [token]
    norm = f"{v:f}"
    outs = {token.strip(), norm, str(int(v)) if v == v.to_integral_value() else str(v.normalize())}
    base = norm.rstrip("0").rstrip(".") if "." in norm else norm
    outs.add(f"{int(v):,}" if v == v.to_integral_value() else format(Decimal(base), ","))
    for cand in list(outs):
        outs.add("$" + cand)
    return [o for o in outs if o]


def _find_unique_location(record: dict, token: str):
    """Return ('table', row, col, cell, renderings) or ('text', which, line) if the
    token renders in exactly one context location; else None."""
    renderings = _variants_of(token)
    hits = []
    table = record.get("table") or []
    for ri, row in enumerate(table):
        for ci, cell in enumerate(row):
            cell_s = str(cell)
            for r in renderings:
                if r in cell_s:
                    hits.append(("table", ri, ci, cell_s, r))
                    break
    for which, key in (("pre", "pre_text"), ("post", "post_text")):
        for li, line in enumerate(record.get(key) or []):
            line_s = str(line)
            for r in renderings:
                if r in line_s:
                    hits.append(("text", f"{which}:{li}", line_s, r))
                    break
    if len(hits) != 1:
        return None
    return hits[0]


def _replace_in_cell(cell: str, old: str, new: str) -> str:
    return str(cell).replace(old, new, 1)


def _program_constants(program: list[str]) -> list[Decimal]:
    consts = []
    for elem in program:
        inner = elem[elem.find("(") + 1:elem.rfind(")")]
        depth = 0
        cur = ""
        parts = []
        for ch in inner:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(cur)
                cur = ""
                continue
            cur += ch
        parts.append(cur)
        for p in parts:
            p = p.strip()
            if p.startswith("#") or "(" in p or not p:
                continue
            q = parse_quantity(p)
            if q is not None:
                consts.append(q.value)
    return consts


def _hash_context(record: dict) -> str:
    return hashlib.sha256(context_text(record).encode("utf-8")).hexdigest()[:16]


def _apply_cf_r(record: dict, program: list[str], gold_q) -> dict | None:
    """Perturb one program constant found uniquely in the context."""
    consts = _program_constants(program)
    for const in consts:
        loc = _find_unique_location(record, _plain(const))
        if loc is None:
            continue
        for mult in _MULTS_CF_R:
            new_val = const * mult
            if new_val == const:
                continue
            new_token = _plain(new_val)
            # uniqueness: the new value must not already exist anywhere in context
            if _find_unique_location(record, new_token) is not None:
                clash = False
                for ri, row in enumerate(record["table"]):
                    for ci, cell in enumerate(row):
                        if new_token in str(cell):
                            clash = True
                if clash:
                    continue
            new_program = [e.replace(_plain(const), new_token) for e in program]
            r = execute_program(new_program)
            if r.status != "ok" or r.value is None:
                continue
            new_answer = _format_answer(r.value * _scale_for(record, program, gold_q), gold_q)
            if new_answer is None:
                continue
            old_answer = _format_answer(_exec_gold(record, program, gold_q), gold_q)
            if old_answer is None or parse_quantity(new_answer) is None:
                continue
            if abs(parse_quantity(new_answer).value - parse_quantity(old_answer).value) <= abs(
                    parse_quantity(old_answer).value) * Decimal("0.001"):
                continue  # perturbation had no effect
            modified = _clone_record(record)
            if loc[0] == "table":
                _, ri, ci, cell, render = loc
                modified["table"][ri][ci] = _replace_in_cell(cell, render, _render(new_val, render))
                where = {"table_row": ri, "table_col": ci, "old": render, "new": _render(new_val, render)}
            else:
                _, key, line, render = loc
                target = modified["pre_text"] if key.startswith("pre") else modified["post_text"]
                li = int(key.split(":")[1])
                target[li] = str(line).replace(render, _render(new_val, render), 1)
                where = {"text": key, "old": render, "new": _render(new_val, render)}
            return {"mutation": "CF-R", "constant": _plain(const), "new_constant": new_token,
                    "mutated_program": new_program, "new_answer": new_answer,
                    "old_answer": old_answer, "location": where,
                    "mutated_record": modified, "multiplier": str(mult)}
    return None


def _exec_gold(record: dict, program: list[str], gold_q) -> Decimal | None:
    r = execute_program(program)
    if r.status != "ok" or r.value is None:
        return None
    return r.value * _scale_for(record, program, gold_q)


def _scale_for(record: dict, program: list[str], gold_q) -> Decimal:
    """Detect the ratio<->percent direction from the validated gold program."""
    r = execute_program(program)
    if r.status != "ok" or r.value is None or gold_q is None:
        return Decimal(1)
    if gold_q.kind == "percent" and abs(r.value) <= 1:
        return Decimal(100)
    return Decimal(1)


def _format_answer(value: Decimal, gold_q) -> str | None:
    if gold_q is None or value is None:
        return None
    if gold_q.kind == "percent":
        return f"{value.normalize():f}%"
    if gold_q.kind == "currency":
        return f"${value.normalize():f}"
    return f"{value.normalize():f}"


def _clone_record(record: dict) -> dict:
    return json.loads(json.dumps(record))


def _apply_cf_d(record: dict, program: list[str], gold_q) -> dict | None:
    """Perturb a unique context number that is NOT a program constant."""
    consts = {_plain(c) for c in _program_constants(program)}
    table = record.get("table") or []
    gold_program_str = " ".join(program)
    for ri, row in enumerate(table):
        for ci, cell in enumerate(row):
            for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", str(cell)):
                token = m.group(0)
                q = parse_quantity(token)
                if q is None:
                    continue
                norm = _plain(q.value)
                if norm in consts:
                    continue
                if _find_unique_location(record, token) is None:
                    continue
                for mult in _MULTS_CF_D:
                    new_val = q.value * mult
                    new_token = _plain(new_val)
                    if new_token in gold_program_str:
                        continue
                    # must not collide with any other number in the context
                    if _context_contains(record, new_token):
                        continue
                    modified = _clone_record(record)
                    render = m.group(0)
                    modified["table"][ri][ci] = _replace_in_cell(str(cell), render, _render(new_val, render))
                    # program answer must be unchanged
                    old_answer = _format_answer(_exec_gold(record, program, gold_q), gold_q)
                    new_answer = _format_answer(_exec_gold(modified, program, gold_q), gold_q)
                    if old_answer is None or new_answer != old_answer:
                        continue
                    return {"mutation": "CF-D", "constant": token, "new_constant": new_token,
                            "mutated_program": list(program), "new_answer": new_answer,
                            "old_answer": old_answer,
                            "location": {"table_row": ri, "table_col": ci, "old": render,
                                         "new": _render(new_val, render)},
                            "mutated_record": modified, "multiplier": str(mult)}
    return None


def _context_contains(record: dict, token: str) -> bool:
    for row in record.get("table") or []:
        for cell in row:
            if token in str(cell):
                return True
    for key in ("pre_text", "post_text"):
        for line in record.get(key) or []:
            if token in str(line):
                return True
    return False


def _apply_cf_u(record: dict, program: list[str], gold_q) -> dict | None:
    """Scale the table millions -> thousands; ratio answers must stay invariant."""
    table = record.get("table") or []
    header_hits = sum(1 for row in table for cell in row if _SCALE_TOKENS.search(str(cell)))
    if header_hits == 0:
        return None
    consts = _program_constants(program)
    if not consts:
        return None
    # every program constant must be locatable in the table (table-only facts)
    for const in consts:
        locs = 0
        for row in table:
            for cell in row:
                for r in _variants_of(_plain(const)):
                    if r in str(cell):
                        locs += 1
        if locs == 0:
            return None
    modified = _clone_record(record)
    factor = Decimal(1000)
    for ri, row in enumerate(modified["table"]):
        for ci, cell in enumerate(row):
            cell_s = str(cell)
            new_cell = _SCALE_TOKENS.sub(lambda m: m.group(0).replace("million", "thousand").replace("Million", "Thousand"), cell_s)
            if cell_s == new_cell and re.search(r"\d", cell_s):
                def bump(m):
                    q = parse_quantity(m.group(0))
                    if q is None:
                        return m.group(0)
                    return _render(q.value * factor, m.group(0))
                new_cell = re.sub(r"-?\$?\(?\d[\d,]*(?:\.\d+)?\)?%?", bump, cell_s)
            modified["table"][ri][ci] = new_cell
    new_program = []
    for elem in program:
        for const in consts:
            for r in _variants_of(_plain(const)):
                elem = elem.replace(_plain(const), _plain(const * factor))
        new_program.append(elem)
    old_answer = _format_answer(_exec_gold(record, program, gold_q), gold_q)
    new_answer = _format_answer(_exec_gold(modified, new_program, gold_q), gold_q)
    if old_answer is None or new_answer is None:
        return None
    if abs(parse_quantity(new_answer).value - parse_quantity(old_answer).value) > abs(
            parse_quantity(old_answer).value) * Decimal("0.001"):
        return None  # not scale-invariant
    return {"mutation": "CF-U", "constant": "table-scale(million->thousand)",
            "new_constant": f"x{factor}", "mutated_program": new_program,
            "new_answer": new_answer, "old_answer": old_answer,
            "location": {"scope": "all table cells + headers", "old": "millions", "new": "thousands"},
            "mutated_record": modified, "multiplier": "1000"}


def build_variants(record: dict, raw_item: dict, variant: str, seed: int = 42) -> list[dict]:
    """Build validated variants for one sample. record = processed row (has prompt),
    raw_item = raw FinQA item (has table/pre_text/post_text/qa)."""
    gold_q = parse_quantity(raw_item.get("qa", {}).get("answer") or "")
    program = parse_program(raw_item.get("qa", {}).get("program"))
    if gold_q is None or program is None:
        return []
    r = execute_program(program)
    if r.status != "ok":
        return []
    builders = {"CF-R": _apply_cf_r, "CF-D": _apply_cf_d, "CF-U": _apply_cf_u}
    builder = builders.get(variant)
    if builder is None:
        return []
    result = builder(raw_item, program, gold_q)
    if result is None:
        return []
    modified = result["mutated_record"]
    # prompt for the modified context under the frozen P2 protocol
    ctx = context_text(modified)
    prompt = messages(ctx, raw_item["qa"]["question"], "p2")
    out = {
        "original_id": raw_item["id"],
        "variant_id": f"{raw_item['id']}::{variant}",
        "variant_type": variant,
        "question": raw_item["qa"]["question"],
        "original_answer": result["old_answer"],
        "new_answer": result["new_answer"],
        "changed": result["location"],
        "mutated_program": result["mutated_program"],
        "validation_status": "program_verified",
        "human_reviewed": False,
        "original_context_hash": _hash_context(raw_item),
        "modified_context_hash": _hash_context(modified),
        "modified_record": modified,
        "prompt": prompt,
    }
    return [out]


def generate_for_split(raw_dir: Path, processed_path: Path, output_path: Path,
                       variants=("CF-R", "CF-D", "CF-U"), target_originals: int = 30) -> dict:
    raw = json.loads((raw_dir / "dev.json").read_text(encoding="utf-8")) if "validation" in processed_path.name else json.loads((raw_dir / "train.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in raw if isinstance(r, dict)}
    records = [json.loads(l) for l in processed_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_rows = []
    originals_used = set()
    for rec in records:
        if len(originals_used) >= target_originals:
            break
        raw_item = by_id.get(rec["id"])
        if raw_item is None:
            continue
        for variant in variants:
            made = build_variants(rec, raw_item, variant)
            for m in made:
                m["split"] = "dev" if "validation" in processed_path.name else "train"
                out_rows.append(m)
            if made:
                originals_used.add(rec["id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_type: dict[str, int] = {}
    for row in out_rows:
        by_type[row["variant_type"]] = by_type.get(row["variant_type"], 0) + 1
    return {"originals": len(originals_used), "variants": len(out_rows), "by_type": by_type}
