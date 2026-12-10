"""Phase 5 rewards: execution-based Binary and CGER over grounded programs.

Binary Execution Reward:
  program parses, validates (evidence refs only, no bare literals), executes in
  the ORIGINAL environment and matches the reference answer -> 1.0, else 0.0.

CGER (Counterfactual Grounded Execution Reward):
  R = 0.5 * OriginalExecutionReward + 0.5 * mean(CounterfactualExecutionReward)
  The SAME generated program is re-executed (CPU interpreter) in each verified
  counterfactual environment and compared against independently recomputed
  variant answers. One rollout, N interpreter runs; no extra model calls.

Anti-cheat guards shared by both:
  - unparseable / invalid references / unknown ops / bare literals -> 0
  - programs that use no C-reference at all (pure-constant output) -> 0
  - correctness is decided by execution + numeric comparison, never by exact
    string match against the gold program.
"""
from dataclasses import dataclass
from decimal import Decimal
import json
import re

from .finqa_program import parse_program
from .grounded_program import execute_grounded, validate_grounded
from .numerical_parser import parse_quantity
from .rewards import Thresholds

_PROGRAM_RE = re.compile(r"PROGRAM:\s*(.+)", re.I)
_CREF_USED = re.compile(r"C\d+")


def extract_grounded_program(text: str) -> list[str] | None:
    """Pull the program from the last 'PROGRAM:' line using the bracket-aware parser."""
    if not isinstance(text, str):
        text = text[0]["content"] if isinstance(text, list) and text else ""
    matches = _PROGRAM_RE.findall(text)
    if not matches:
        return None
    return parse_program(matches[-1].strip())


@dataclass
class ExecInfo:
    reward: float
    parse_ok: bool = False
    valid_ok: bool = False
    exec_ok: bool = False
    value: str | None = None
    error: str | None = None


def _close(a: Decimal | None, b: Decimal, t: Thresholds) -> bool:
    if a is None:
        return False
    if a * b < 0:
        return False
    delta = abs(a - b)
    if abs(b) <= t.zero_cutoff:
        return delta <= t.strict_absolute
    return delta / max(abs(b), t.epsilon) <= t.strict_relative


def _exec_once(program: list[str], env: dict, target: Decimal, t: Thresholds,
               env_refs: set[str] | None = None) -> ExecInfo:
    refs = env_refs if env_refs is not None else set(env.keys())
    v = validate_grounded(program, refs)
    if not v.ok:
        return ExecInfo(0.0, valid_ok=False, error=v.error)
    # anti-cheat: a program that never cites evidence cannot be grounded reasoning
    if not any(_CREF_USED.search(e) for e in program):
        return ExecInfo(0.0, valid_ok=True, error="no_evidence_reference")
    res = execute_grounded(program, env)
    if res.status != "ok" or res.value is None:
        return ExecInfo(0.0, valid_ok=True, exec_ok=False, error=f"exec_{res.status}")
    ok = _close(res.value, target, t)
    return ExecInfo(1.0 if ok else 0.0, valid_ok=True, exec_ok=True,
                    value=format(res.value, "f"))


def binary_execution_reward(text: str, env: dict, gold_value: str | Decimal,
                            thresholds: Thresholds | None = None) -> tuple[float, ExecInfo]:
    t = thresholds or Thresholds()
    program = extract_grounded_program(text)
    if program is None:
        return 0.0, ExecInfo(0.0, error="no_program")
    target = parse_quantity(str(gold_value))
    if target is None:
        return 0.0, ExecInfo(0.0, parse_ok=True, error="bad_reference_answer")
    info = _exec_once(program, env, target.value, t)
    return info.reward, info


def cger_reward(text: str, env_original: dict, variants: list[dict],
                gold_value: str | Decimal, thresholds: Thresholds | None = None
                ) -> tuple[float, dict]:
    """variants: [{env: {...}, target: <decimal string>}, ...] with STABLE ids —
    the same program executes in every environment."""
    t = thresholds or Thresholds()
    program = extract_grounded_program(text)
    if program is None:
        return 0.0, {"error": "no_program", "orig": ExecInfo(0.0).__dict__}
    target = parse_quantity(str(gold_value))
    if target is None:
        return 0.0, {"error": "bad_reference_answer"}

    orig = _exec_once(program, env_original, target.value, t)
    if orig.reward == 0.0:
        # invalid programs earn zero in every environment; skip pointless re-runs
        return 0.0, {"orig": orig.__dict__, "cf_rewards": [],
                     "cf_mean": None, "degraded": False}

    cf_rewards = []
    for var in variants:
        venv = var["env"]
        vtarget = parse_quantity(str(var["target"]))
        if vtarget is None:
            cf_rewards.append(0.0)
            continue
        # same env layout (stable IDs), so the original env_refs apply
        info_v = _exec_once(program, venv, vtarget.value, t)
        cf_rewards.append(info_v.reward)

    if not cf_rewards:
        # no verified counterfactual for this sample: degrade to execution-only
        return orig.reward, {"orig": orig.__dict__, "cf_rewards": [],
                             "cf_mean": None, "degraded": True}

    cf_mean = sum(cf_rewards) / len(cf_rewards)
    r = 0.5 * orig.reward + 0.5 * cf_mean
    return r, {"orig": orig.__dict__, "cf_rewards": cf_rewards,
               "cf_mean": cf_mean, "degraded": False}


def grounded_reward_fn(mode: str, thresholds: Thresholds | None = None):
    """TRL entry point. Each dataset row carries a grounded_json column:
    {env_original, variants: [{env, target}], gold_value}."""
    t = thresholds or Thresholds()

    def reward(completions, grounded_json, id=None, **kwargs):
        out = []
        for c, gj in zip(completions, grounded_json, strict=True):
            text = c if isinstance(c, str) else c[0]["content"]
            try:
                spec = json.loads(gj) if isinstance(gj, str) else gj
            except (ValueError, TypeError):
                out.append(0.0)
                continue
            if mode == "cger":
                r, _ = cger_reward(text, spec["env_original"], spec.get("variants", []),
                                   spec["gold_value"], t)
            elif mode == "binary_exec":
                r, _ = binary_execution_reward(text, spec["env_original"],
                                               spec["gold_value"], t)
            else:
                raise ValueError(f"Unknown grounded reward mode: {mode}")
            out.append(r)
        return out

    return reward
