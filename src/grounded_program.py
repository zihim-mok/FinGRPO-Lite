"""Grounded financial programs: evidence-referenced execution over FinQA contexts.

A grounded program references context numbers only through stable evidence IDs
(C1, C2, ...), intermediate results through #N, and semantic whitelist constants
(CONST_100, CONST_1000). Bare numeric literals are rejected: the model cannot
hardcode answers; every operand must come from the evidence environment.

Execution reuses the existing restricted interpreter (src/finqa_program.py) after
substitution — no eval/exec, no arbitrary Python.
"""
from dataclasses import dataclass
from decimal import Decimal
import re

from .finqa_program import ExecResult, execute_program, parse_program
from .numerical_parser import parse_quantity

CONSTANTS: dict[str, Decimal] = {"CONST_100": Decimal(100), "CONST_1000": Decimal(1000)}
OPS = {"add", "subtract", "multiply", "divide", "exp", "greater", "max", "min", "table-op"}

_ELEM = re.compile(r"^\s*([A-Za-z_][A-Za-z_0-9]*)\s*\(\s*(.*?)\s*\)\s*$", re.S)
_CREF = re.compile(r"^C\d+$")
_IREF = re.compile(r"^#\d+$")
_CONST = re.compile(r"^CONST_(\d+)$")


@dataclass
class GroundedValidation:
    ok: bool
    error: str | None = None      # unknown_op | invalid_iref | invalid_cref | hardcoded_literal | malformed | div_zero | exec_failed
    detail: str = ""


def _split_args(argstr: str) -> list[str] | None:
    depth = 0
    cur = ""
    parts = []
    for ch in argstr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
            continue
        cur += ch
    parts.append(cur.strip())
    return [p for p in parts if p] or None


def validate_grounded(program: list[str], env_refs: set[str]) -> GroundedValidation:
    """Static validation. Rejects unknown ops, bad references, hardcoded numbers."""
    if not program:
        return GroundedValidation(False, "malformed", "empty program")
    for i, elem in enumerate(program):
        m = _ELEM.match(elem)
        if not m:
            return GroundedValidation(False, "malformed", f"step {i}: {elem!r}")
        op, argstr = m.group(1).lower(), m.group(2)
        if op not in OPS:
            return GroundedValidation(False, "unknown_op", f"step {i}: op {op!r}")
        args = _split_args(argstr)
        if not args:
            return GroundedValidation(False, "malformed", f"step {i}: no args")
        for a in args:
            if _CREF.match(a):
                if a not in env_refs:
                    return GroundedValidation(False, "invalid_cref", f"step {i}: {a} not in evidence env")
            elif _IREF.match(a):
                idx = int(a[1:])
                if idx >= i:
                    return GroundedValidation(False, "invalid_iref", f"step {i}: {a} not yet computed")
            elif a.upper() in CONSTANTS:
                continue
            elif a.upper().startswith("CONST_"):
                return GroundedValidation(False, "invalid_cref", f"step {i}: unknown constant {a}")
            elif parse_quantity(a) is not None:
                return GroundedValidation(False, "hardcoded_literal",
                                          f"step {i}: bare literal {a!r} (answers must cite evidence)")
            else:
                return GroundedValidation(False, "malformed", f"step {i}: bad token {a!r}")
        if op == "divide" and len(args) == 2:
            pass  # runtime zero check in execute
    return GroundedValidation(True)


def execute_grounded(program: list[str], env: dict[str, str | Decimal]) -> ExecResult:
    """Substitute references and run the restricted interpreter."""
    def resolve(tok: str) -> str:
        if _CREF.match(tok):
            v = env.get(tok)
            if v is None:
                return tok  # leave; executor will fail -> status != ok
            return format(v, "f") if isinstance(v, Decimal) else str(v)
        if _CONST.match(tok):
            return format(CONSTANTS[f"CONST_{_CONST.match(tok).group(1)}"], "f")
        return tok

    plain = []
    for elem in program:
        m = _ELEM.match(elem)
        if not m:
            return ExecResult(status="error", value=None, detail=f"malformed step {elem!r}")
        op = m.group(1)
        args = _split_args(m.group(2)) or []
        plain.append(f"{op}({', '.join(resolve(a) for a in args)})")
    return execute_program(plain)


def convert_to_grounded(program: list[str], index) -> tuple[list[str] | None, list[int], str | None]:
    """Convert a plain gold program to a grounded one.

    Numeric constants are replaced by evidence refs; a constant must bind to
    exactly one context position. Returns (grounded_program, patched_steps, None)
    or (None, [], skip_reason).
    """
    grounded = []
    for i, elem in enumerate(program):
        m = _ELEM.match(elem)
        if not m:
            return None, [], f"malformed_step_{i}"
        op = m.group(1)
        args = _split_args(m.group(2))
        if args is None:
            return None, [], f"malformed_args_{i}"
        new_args = []
        for a in args:
            if a.startswith("#") or not a:
                new_args.append(a)
                continue
            q = parse_quantity(a)
            if q is None:
                return None, [], f"nonnumeric_token_{i}_{a!r}"
            ref = index.bind_constant(q.value)
            if ref is None:
                return None, [], f"unbound_constant_{a}"
            new_args.append(ref.ref_id)
        grounded.append(f"{op}({', '.join(new_args)})")
    return grounded, [], None


def append_percent_patch(program: list[str]) -> list[str]:
    """Append multiply(#N, CONST_100) so a ratio program yields percent points."""
    last = len(program) - 1
    return list(program) + [f"multiply(#{last}, CONST_100)"]
