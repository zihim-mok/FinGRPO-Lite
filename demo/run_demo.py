"""FinGRPO-Lite inference demo CLI.

Shows, for a real FinQA question:
  1. the annotated evidence table (positional IDs C1..Cn with values)
  2. the model's grounded program (live generation, or replayed from the
     recorded prediction artifacts when no GPU/model is available)
  3. legality validation (reference check, anti-cheat guards)
  4. step-by-step interpreter execution with intermediate results
  5. the final value vs the gold answer, plus counterfactual re-execution

SAFETY: the demo never executes model-generated Python. All computation goes
through src.grounded_program / src.finqa_program — a whitelist arithmetic
interpreter with no eval/exec and no filesystem or network access.

Usage:
  # CPU replay (uses recorded completions from results/phase5_predictions):
  python demo/run_demo.py --case cases/case1_success_multi_cf.json --replay

  # live generation with a local base model + LoRA adapter (P1 or P3):
  python demo/run_demo.py --case cases/case2_success_single_cf.json \
      --model /path/to/Qwen2.5-1.5B-Instruct \
      --adapter /path/to/phase5/p1_sft/adapter
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.grounded_program import execute_grounded, validate_grounded, _ELEM, _split_args, CONSTANTS
from src.grounded_rewards import extract_grounded_program
from src.numerical_parser import parse_quantity
from src.rewards import Thresholds

PROGRAM_RE = re.compile(r"PROGRAM:\s*(.+)", re.I)


def load_case(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def replay_completion(case: dict, arm: str) -> str:
    """Read the recorded completion for this exact sample from the committed
    prediction artifacts. Clearly labelled as replay, never presented as live."""
    f = ROOT / "results/phase5_predictions" / f"{arm}.jsonl"
    for line in f.open(encoding="utf-8"):
        rec = json.loads(line)
        if rec["id"] == case["id"]:
            return rec["completion"]
    raise SystemExit(f"[replay] no recorded completion for {case['id']} in {f.name}")


def generate_completion(case: dict, model_path: str, adapter: str | None) -> str:
    """Live generation. Imports torch/transformers/peft lazily (GPU or CPU)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.prompts import messages_grounded

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    msgs = messages_grounded(case["grounded_context"], case["question"])
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def show_evidence(env: dict) -> None:
    print(f"\n--- evidence table ({len(env)} positional slots) ---")
    for k in sorted(env, key=lambda x: int(x[1:])):
        v = str(env[k])
        print(f"  {k:<7} = {v[:60]}{' ...' if len(v) > 60 else ''}")


def show_execution(program: list[str], env: dict) -> Decimal | None:
    """Descriptive step-by-step trace (local Decimal arithmetic, display only).
    The authoritative result is computed afterwards by the restricted
    interpreter over the FULL program."""
    print("\n--- execution trace (descriptive; whitelist arithmetic on Decimal) ---")
    intermediates: list[Decimal] = []

    def resolve(tok: str) -> Decimal | None:
        if re.match(r"^C\d+$", tok):
            v = env.get(tok)
            return Decimal(str(v)) if v is not None else None
        if re.match(r"^CONST_(\d+)$", tok):
            return CONSTANTS[tok]
        if re.match(r"^#\d+$", tok):
            j = int(tok[1:])
            return intermediates[j] if j < len(intermediates) else None
        return None

    for i, elem in enumerate(program):
        m = _ELEM.match(elem)
        if not m:
            print(f"  step {i}: MALFORMED {elem!r}")
            return None
        op, args = m.group(1), _split_args(m.group(2)) or []
        vals = [resolve(a) for a in args]
        shown = [format(v, "f") if v is not None else repr(a) for v, a in zip(vals, args)]
        print(f"  step {i}: {op}({', '.join(shown)})", end="")
        if any(v is None for v in vals):
            print("  -> [unresolved operand]")
            return None
        try:
            if op == "add":
                out = vals[0] + vals[1]
            elif op == "subtract":
                out = vals[0] - vals[1]
            elif op == "multiply":
                out = vals[0] * vals[1]
            elif op == "divide":
                out = vals[0] / vals[1]
            elif op == "exp":
                out = vals[0] ** int(vals[1])
            else:
                print(f"  -> [op '{op}' outside demo trace ops]")
                return None
            print(f"  -> {format(out, 'f')}")
            intermediates.append(out)
        except Exception as e:  # division by zero etc.
            print(f"  -> [{type(e).__name__}: {e}]")
            return None
    return intermediates[-1] if intermediates else None


def judge(value: Decimal | None, gold: str, t: Thresholds) -> bool:
    target = parse_quantity(gold)
    if value is None or target is None:
        return False
    if value * target.value < 0:
        return False
    delta = abs(value - target.value)
    if abs(target.value) <= t.zero_cutoff:
        return delta <= t.strict_absolute
    return delta / max(abs(target.value), t.epsilon) <= t.strict_relative


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="path to a demo/cases/*.json file")
    ap.add_argument("--replay", action="store_true",
                    help="use the recorded completion from results/phase5_predictions (CPU-only)")
    ap.add_argument("--arm", default=None, choices=["p1_sft", "p3_cger", "p0_base"],
                    help="replay arm; defaults to the case's recorded arm")
    ap.add_argument("--model", default=None, help="base model path for live generation")
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter (P1 SFT or P3 CGER); omit for the bare base model")
    args = ap.parse_args()

    case = load_case(Path(args.case))
    arm = args.arm or case.get("default_replay_arm", "p1_sft")
    env = {k: Decimal(v) for k, v in case["env_original"].items()}
    t = Thresholds()

    print("=" * 74)
    print(f"FinGRPO-Lite demo  |  {case['id']}  |  {case['note']}")
    print("=" * 74)
    print(f"\nquestion : {case['question']}")
    print(f"gold     : {case['gold_value']}")

    show_evidence(case["env_original"])

    if args.replay or not args.model:
        if not args.replay:
            print("\n[no --model given -> falling back to replay mode]")
        completion = replay_completion(case, arm)
        print(f"\nprogram source: REPLAY of recorded completion (arm={arm}, artifact file)")
    else:
        completion = generate_completion(case, args.model, args.adapter)
        print(f"\nprogram source: LIVE generation ({args.model}"
              f"{', adapter=' + args.adapter if args.adapter else ', base model'})")
    prog_line = PROGRAM_RE.findall(completion)
    print(f"raw completion tail: ...{completion[-90:].strip()}")

    program = extract_grounded_program(completion)
    if program is None:
        print("\nRESULT: no PROGRAM: line found -> reward 0 (anti-cheat: unparseable)")
        return
    print(f"\nprogram  : {'; '.join(program)}")

    refs = set(env.keys())
    val = validate_grounded(program, refs)
    print(f"legality : {'PASS' if val.ok else 'REJECT'}"
          + ("" if val.ok else f"  [{val.error}] {val.detail}"))
    if not any(re.search(r"C\d+", e) for e in program):
        print("legality : REJECT  [no_evidence_reference] hardcoded answers score zero")
        return
    if not val.ok:
        print("\nRESULT: reward 0")
        return

    traced = show_execution(program, env)
    # authoritative execution: full program through the restricted interpreter
    res = execute_grounded(program, env)
    value = res.value if (res.status == "ok" and res.value is not None) else traced
    ok = judge(value, case["gold_value"], t)
    print(f"\nfinal value : {format(value, 'f') if value is not None else 'N/A'}")
    print(f"gold answer : {case['gold_value']}")
    print(f"verdict     : {'CORRECT (within +/-0.1% strict threshold)' if ok else 'WRONG'}")

    if case.get("variants"):
        print(f"\n--- counterfactual re-execution (same program, perturbed environments) ---")
        for v in case["variants"]:
            venv = {k: Decimal(x) for k, x in v["env"].items()}
            res = execute_grounded(program, venv)
            changed = {k for k in v["env"] if v["env"].get(k) != case["env_original"].get(k)}
            vok = judge(res.value if res.status == "ok" else None, v["target"], t)
            print(f"  {v['variant_type']:<5} changed={sorted(changed) or '-'} "
                  f"target={v['target'][:14]} -> value={res.value if res.status == 'ok' else res.status} "
                  f"[{'PASS' if vok else 'FAIL'}]")


if __name__ == "__main__":
    main()
