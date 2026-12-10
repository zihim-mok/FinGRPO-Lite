"""Phase 4B: counterfactual (TwinFinQA) evaluation under the frozen protocol."""
import argparse
import json
import time
from pathlib import Path

from src.numerical_parser import extract_answer, parse_quantity
from src.rewards import Thresholds, score
from src.utils import save_json


def load_model(model_name: str):
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter = (Path(model_name) / "adapter_config.json").is_file()
    base = PeftConfig.from_pretrained(model_name).base_model_name_or_path if adapter else model_name
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda:0")
    if adapter:
        model = PeftModel.from_pretrained(model, model_name)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate(model, tokenizer, prompt, max_new_tokens):
    import torch

    tokens = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                           return_tensors="pt").to(model.device)
    with torch.inference_mode():
        seq = model.generate(input_ids=tokens, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    gen = seq[0][tokens.shape[1]:].tolist()
    eos = tokenizer.eos_token_id
    truncated = eos not in gen and len(gen) >= max_new_tokens
    if eos in gen:
        gen = gen[:gen.index(eos)]
    return tokenizer.decode(gen, skip_special_tokens=True), len(gen), truncated


def run(model_name: str, data: Path, output: Path, *, max_new_tokens: int, seed: int = 42) -> dict:
    import torch
    from transformers import set_seed

    set_seed(seed)
    rows = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise ValueError("no counterfactual rows")
    model, tokenizer = load_model(model_name)
    th = Thresholds()
    results = []
    started = time.monotonic()
    for row in rows:
        text, n_tok, trunc = generate(model, tokenizer, row["prompt"], max_new_tokens)
        target_q = parse_quantity(row["new_answer"])
        allow = target_q is not None and target_q.kind == "percent"
        s = score(text, row["new_answer"], "binary", allow_ratio=allow, thresholds=th)
        results.append({
            "variant_id": row["variant_id"], "original_id": row["original_id"],
            "variant_type": row["variant_type"], "new_answer": row["new_answer"],
            "prediction": extract_answer(text), "strict_correct": s == 1.0,
            "completion_tokens": n_tok, "truncated": trunc,
        })
    elapsed = time.monotonic() - started
    by_type: dict[str, dict] = {}
    for vt in ("CF-R", "CF-D", "CF-U"):
        sub = [r for r in results if r["variant_type"] == vt]
        if sub:
            by_type[vt] = {"n": len(sub),
                           "strict_accuracy": sum(r["strict_correct"] for r in sub) / len(sub),
                           "parse_rate": sum(r["prediction"] is not None for r in sub) / len(sub),
                           "truncation_rate": sum(r["truncated"] for r in sub) / len(sub)}
    out = {"model": model_name, "dataset": str(data), "n": len(results),
           "elapsed_seconds": round(elapsed, 1), "by_type": by_type, "rows": results}
    save_json(output, out)
    print(json.dumps({"model": model_name, "n": len(results), "by_type": by_type}, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, default=Path("/root/rivermind-data/data/twinfinqa_dev.jsonl"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/uar.yaml"))
    args = ap.parse_args()
    import sys

    sys.path.insert(0, "/root/rivermind-data/code")
    from src.utils import read_config

    cfg = read_config(args.config)
    run(args.model, args.data, args.output, max_new_tokens=cfg["max_completion_length"])
