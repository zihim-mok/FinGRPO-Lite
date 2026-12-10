"""Restricted FinQA gold-program interpreter.

Whitelist: add, subtract, multiply, divide, exp. Arguments are intermediate
references (#N) or numeric literals. Table operations are unsupported and make
the whole program unsupported (FCAR then degrades to UAR for that sample).
No eval/exec; no model-generated code is ever run.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

_OPS = {"add", "subtract", "multiply", "divide", "exp"}
_ELEM = re.compile(r"^(?P<op>[a-z_]+)\((?P<args>.*)\)$", re.I)


@dataclass
class ExecResult:
    value: Decimal | None
    status: str  # ok | unsupported | division_by_zero | invalid_reference | invalid_operand | non_finite | overflow | malformed
    detail: str | None = None


def _parse_operand(token: str, intermediates: list[Decimal]) -> Decimal | None:
    token = token.strip()
    if not token:
        return None
    if token.startswith("#"):
        try:
            idx = int(token[1:])
        except ValueError:
            return None
        if idx < 0 or idx >= len(intermediates):
            return None
        return intermediates[idx]
    try:
        value = Decimal(token.replace(",", ""))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _split_args(s: str) -> list[str]:
    """Split top-level commas respecting balanced parentheses."""
    parts: list[str] = []
    depth = 0
    cur = []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur).strip())
    return parts


def parse_program(program) -> list[str] | None:
    """Accept either a list of elements or a comma-separated string with nested parens."""
    if isinstance(program, list):
        return [str(x).strip() for x in program]
    if isinstance(program, str):
        return _split_args(program)
    return None


def execute_program(program, max_steps: int = 32) -> ExecResult:
    program = parse_program(program)
    if program is None or not program or len(program) > max_steps:
        return ExecResult(None, "malformed", "program not a non-empty list or too long")
    intermediates: list[Decimal] = []
    for raw in program:
        if not isinstance(raw, str):
            return ExecResult(None, "malformed", "non-string element")
        m = _ELEM.match(raw.strip())
        if m is None:
            return ExecResult(None, "unsupported", f"unrecognized element: {raw[:40]}")
        op = m["op"].lower()
        if op not in _OPS:
            return ExecResult(None, "unsupported", f"operator not whitelisted: {op}")
        raw_args = _split_args(m["args"])
        if len(raw_args) != 2:
            return ExecResult(None, "malformed", f"operator {op} expects 2 args")
        values: list[Decimal | None] = []
        for token in raw_args:
            if "(" in token:
                # nested whitelist operation evaluated inline
                nm = _ELEM.match(token.strip())
                if nm is None or nm["op"].lower() not in _OPS:
                    values.append(None)
                    continue
                nested = execute_program([token.strip()])
                values.append(nested.value if nested.status == "ok" else None)
            else:
                values.append(_parse_operand(token, intermediates))
        a, b = values
        if a is None or b is None:
            return ExecResult(None, "invalid_operand", f"args: {raw_args}")
        try:
            if op == "add":
                value = a + b
            elif op == "subtract":
                value = a - b
            elif op == "multiply":
                value = a * b
            elif op == "divide":
                if b == 0:
                    return ExecResult(None, "division_by_zero", str(raw_args))
                value = a / b
            elif op == "exp":
                if b.copy_abs() > 8 or (b != b.to_integral_value()):
                    return ExecResult(None, "unsupported", "exp restricted to small integer exponents")
                value = a ** int(b)
        except (InvalidOperation, OverflowError) as exc:
            return ExecResult(None, "overflow", str(exc)[:60])
        if not value.is_finite():
            return ExecResult(None, "non_finite", args=str(args))
        intermediates.append(value)
    return ExecResult(intermediates[-1], "ok")


def mutate(program: list[str], mutation: str) -> list[str] | None:
    """Deterministically mutate a validated program. Returns None if not applicable."""
    if mutation == "M1":  # swap subtract operands (first occurrence)
        for i, raw in enumerate(program):
            m = _ELEM.match(raw.strip())
            if m and m["op"].lower() == "subtract":
                args = [a.strip() for a in m["args"].split(",")]
                if len(args) == 2:
                    out = list(program)
                    out[i] = f"subtract({args[1]}, {args[0]})"
                    return out
        return None
    if mutation == "M2":  # invert divide operands (first occurrence)
        for i, raw in enumerate(program):
            m = _ELEM.match(raw.strip())
            if m and m["op"].lower() == "divide":
                args = [a.strip() for a in m["args"].split(",")]
                if len(args) == 2:
                    out = list(program)
                    out[i] = f"divide({args[1]}, {args[0]})"
                    return out
        return None
    if mutation == "M3":  # growth-rate denominator swap: divide(subtract(a,b), b) -> divide(..., a)
        for i, raw in enumerate(program):
            m = _ELEM.match(raw.strip())
            if not (m and m["op"].lower() == "divide"):
                continue
            args = [a.strip() for a in m["args"].split(",")]
            if len(args) != 2:
                continue
            # resolve the numerator: direct subtract element or a #N reference to one
            sub_elem = None
            if args[0].startswith("#"):
                try:
                    idx = int(args[0][1:])
                except ValueError:
                    continue
                if 0 <= idx < len(program):
                    sub_elem = program[idx].strip()
            else:
                sub_elem = args[0]
            m2 = _ELEM.match(sub_elem) if sub_elem else None
            if not (m2 and m2["op"].lower() == "subtract"):
                continue
            sargs = [a.strip() for a in m2["args"].split(",")]
            if len(sargs) == 2 and args[1] == sargs[1]:
                out = list(program)
                out[i] = f"divide({args[0]}, {sargs[0]})"
                return out
        return None
    if mutation == "M4":  # swap add<->subtract (first occurrence)
        for i, raw in enumerate(program):
            m = _ELEM.match(raw.strip())
            if m and m["op"].lower() in ("add", "subtract"):
                args = [a.strip() for a in m["args"].split(",")]
                if len(args) == 2:
                    flipped = "subtract" if m["op"].lower() == "add" else "add"
                    out = list(program)
                    out[i] = f"{flipped}({args[0]}, {args[1]})"
                    return out
        return None
    if mutation == "M5":  # percent/percentage-point slip: handled at answer level, not program level
        return None
    return None
