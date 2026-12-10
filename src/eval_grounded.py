"""Phase 5 evaluation: P0-P3 grounded-program evaluation on grounded dev.

Reports (per task spec section 11):
  - Program Parse Rate, Valid Evidence Reference Rate, Program Execution Rate
  - Original Execution Accuracy (greedy, n=1)
  - Counterfactual Execution Accuracy via Mode A (same-program transfer):
    the ORIGINAL-context program re-executed in verified CF environments
  - Mode B (independent regeneration): new program generated from the variant
    grounded context, executed against the variant answer
  - Original-and-Counterfactual Joint Accuracy, False Positive Program Rate
  - timing: generation seconds, interpreter seconds, total generated tokens

A and B are reported separately and never merged.
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.grounded_rewards import extract_grounded_program
from src.grounded_program import execute_grounded, validate_grounded
from src.numerical_parser import parse_quantity
from src.rewards import Thresholds


def load_model_and_tokenizer(model_name: str, adapter: str | None):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16,
                                                 device_map="cuda")
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


def generate_one(model, tok, messages, max_new_tokens: int = 160) -> str:
    import torch
    prompt = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                     return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    gen = out[0][prompt.shape[1]:]
    return tok.decode(gen, skip_special_tokens=True), int(gen.shape[0])


def _judge(program, env, target_str, refs, t: Thresholds) -> dict:
    """Static-validate + execute + compare. Returns detail dict."""
    if program is None:
        return {"status": "no_program", "correct": False}
    v = validate_grounded(program, refs)
    if not v.ok:
        return {"status": v.error, "correct": False}
    tgt = parse_quantity(str(target_str))
    if tgt is None:
        return {"status": "bad_target", "correct": False}
    res = execute_grounded(program, env)
    if res.status != "ok" or res.value is None:
        return {"status": f"exec_{res.status}", "correct": False}
    val = res.value
    tgt_v = tgt.value
    if val * tgt_v < 0:
        ok = False
    elif abs(tgt_v) <= t.zero_cutoff:
        ok = abs(val - tgt_v) <= t.strict_absolute
    else:
        ok = abs(val - tgt_v) / max(abs(tgt_v), t.epsilon) <= t.strict_relative
    return {"status": "ok", "value": format(val, "f"), "correct": bool(ok)}


def evaluate(model_name: str, adapter: str | None, data_path: Path, output_path: Path,
             max_new_tokens: int = 160) -> dict:
    t = Thresholds()
    rows = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines()
            if l.strip()]
    model, tok = load_model_and_tokenizer(model_name, adapter)

    from src.prompts import messages_grounded

    preds = []
    gen_seconds = 0.0
    interp_seconds = 0.0
    total_tokens = 0

    stats = Counter()
    stats_b = Counter()

    for i, row in enumerate(rows):
        spec = row["grounded_spec"] if "grounded_spec" in row else row
        env_o = {k: __import__("decimal").Decimal(v) for k, v in spec["env_original"].items()}
        refs = set(env_o.keys())

        msgs = messages_grounded(spec["grounded_context"], spec["question"])
        t0 = time.monotonic()
        text, n_tok = generate_one(model, tok, msgs, max_new_tokens)
        gen_seconds += time.monotonic() - t0
        total_tokens += n_tok

        t1 = time.monotonic()
        program = extract_grounded_program(text)
        orig = _judge(program, env_o, spec["gold_value"], refs, t)
        # Mode A: same program in each verified counterfactual environment
        mode_a = []
        for var in spec.get("variants", []):
            env_v = {k: __import__("decimal").Decimal(v) for k, v in var["env"].items()}
            mode_a.append(_judge(program, env_v, var["target"], refs, t))
        interp_seconds += time.monotonic() - t1

        stats["n"] += 1
        stats["parse"] += program is not None
        stats["valid"] += orig["status"] not in ("no_program", "invalid_cref", "unknown_op",
                                                 "hardcoded_literal", "invalid_iref",
                                                 "malformed", "no_evidence_reference")
        stats["exec"] += orig["status"] == "ok"
        stats["orig_acc"] += orig["correct"]
        if orig["correct"] and mode_a:
            stats["orig_and_all_cf"] += all(m["correct"] for m in mode_a)
        if orig["correct"] and any(not m["correct"] for m in mode_a):
            stats["false_positive"] += 1
        for m in mode_a:
            stats_b["a_n"] += 1
            stats_b["a_acc"] += m["correct"]

        # Mode B: independent regeneration on variant contexts
        mode_b = []
        for var in spec.get("variants", []):
            if not var.get("grounded_context"):
                continue
            msgs_v = messages_grounded(var["grounded_context"], spec["question"])
            t2 = time.monotonic()
            text_v, n_tok_v = generate_one(model, tok, msgs_v, max_new_tokens)
            gen_seconds += time.monotonic() - t2
            total_tokens += n_tok_v
            t3 = time.monotonic()
            prog_v = extract_grounded_program(text_v)
            env_v = {k: __import__("decimal").Decimal(v) for k, v in var["env"].items()}
            judge_v = _judge(prog_v, env_v, var["target"], refs, t)
            interp_seconds += time.monotonic() - t3
            mode_b.append(judge_v)
            stats_b["b_n"] += 1
            stats_b["b_acc"] += judge_v["correct"]

        preds.append({"id": spec.get("id", row.get("id")),
                      "completion": text, "program": program,
                      "original": orig, "mode_a": mode_a, "mode_b": mode_b})
        if (i + 1) % 25 == 0:
            print(f"  [{i + 1}/{len(rows)}] orig_acc={stats['orig_acc']}/{stats['n']}")

    n = max(1, stats["n"])
    metrics = {
        "model": model_name, "adapter": adapter, "n_samples": stats["n"],
        "parse_rate": stats["parse"] / n,
        "valid_ref_rate": stats["valid"] / n,
        "exec_rate": stats["exec"] / n,
        "original_exec_accuracy": stats["orig_acc"] / n,
        "joint_orig_all_cf_accuracy": stats["orig_and_all_cf"] / n,
        "false_positive_program_rate": stats["false_positive"] / n,
        "mode_a_cf_exec_accuracy": (stats_b["a_acc"] / stats_b["a_n"]) if stats_b["a_n"] else None,
        "mode_b_regen_cf_accuracy": (stats_b["b_acc"] / stats_b["b_n"]) if stats_b["b_n"] else None,
        "mode_a_cases": stats_b["a_n"], "mode_b_cases": stats_b["b_n"],
        "total_generated_tokens": total_tokens,
        "generation_seconds": round(gen_seconds, 1),
        "interpreter_seconds": round(interp_seconds, 4),
        "error_breakdown": dict(Counter(p["original"]["status"] for p in preds)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps({"metrics": metrics, "predictions": preds},
                                      ensure_ascii=False, indent=1), encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="base model path (default from config)")
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()
    metrics = evaluate(args.model, args.adapter, args.data, args.output,
                       max_new_tokens=args.max_new_tokens)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
