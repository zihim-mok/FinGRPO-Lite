"""Phase 3C: prompt calibration runner. One process per prompt variant.

Deterministic 48-sample calibration subset from the train pool (seed 42).
Same model / seed / temperature / top_p / candidates / completion budget per variant.
"""
import argparse
import json
import random
import time
from pathlib import Path

from src.numerical_parser import extract_answer
from src.rewards import Thresholds, distribution, score
from src.prompts import messages

CALIB_SEED = "42:calibration"
N_CALIB = 48


def load_calibration_samples(data_path: Path, context_budget: int = 4096):
    records = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    idx = list(range(len(records)))
    rng = random.Random(CALIB_SEED)
    rng.shuffle(idx)
    chosen = [records[i] for i in sorted(idx[:N_CALIB])]
    return chosen


def generate(model, tokenizer, prompt, samples, max_new_tokens):
    import torch

    tokens = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        seqs = model.generate(input_ids=tokens, max_new_tokens=max_new_tokens,
                              do_sample=samples > 1, temperature=0.8 if samples > 1 else None,
                              top_p=0.95 if samples > 1 else None, num_return_sequences=samples,
                              pad_token_id=tokenizer.pad_token_id)
    out = []
    for seq in seqs:
        gen = seq[tokens.shape[1]:].tolist()
        eos = tokenizer.eos_token_id
        truncated = eos not in gen and len(gen) >= max_new_tokens
        if eos in gen:
            gen = gen[:gen.index(eos)]
        out.append((tokenizer.decode(gen, skip_special_tokens=True), len(gen), truncated))
    return out


def run(variant, data_path, model_path, output, samples=4, max_new_tokens=256):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(42)
    records = load_calibration_samples(data_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    th = Thresholds()
    rows = []
    started = time.monotonic()
    for rec in records:
        # rebuild prompt with the variant under test; context comes from the stored P0 prompt
        stored = rec["prompt"]
        system = stored[0]["content"]
        user = stored[1]["content"]
        # stored user text = "<prefix>\n\nFinancial information:\n{ctx}\n\nQuestion: {q}"
        marker = "Financial information:\n"
        ctx = user.split(marker, 1)[1].split("\n\nQuestion: ", 1)[0]
        q = user.rsplit("Question: ", 1)[1]
        prompt = messages(ctx, q, variant)
        outs = generate(model, tokenizer, prompt, samples, max_new_tokens)
        cands = []
        for text, n_tok, trunc in outs:
            cands.append({
                "text": text, "answer": extract_answer(text), "parsed": extract_answer(text) is not None,
                "binary_reward": score(text, rec["answer"], "binary", allow_ratio=rec["allow_ratio"], thresholds=th),
                "uar_reward": score(text, rec["answer"], "uar", allow_ratio=rec["allow_ratio"], thresholds=th),
                "completion_tokens": n_tok, "truncated": trunc,
            })
        rows.append({"id": rec["id"], "answer": rec["answer"], "candidates": cands})
    elapsed = time.monotonic() - started
    flat = [c for r in rows for c in r["candidates"]]
    metrics = {
        "variant": variant, "num_prompts": len(rows), "num_candidates": len(flat),
        "elapsed_seconds": round(elapsed, 1), "seconds_per_prompt": round(elapsed / len(rows), 2),
        "parse_success_rate": sum(c["parsed"] for c in flat) / len(flat),
        "strict_accuracy": sum(c["binary_reward"] for c in flat) / len(flat),
        "binary_distribution": distribution([c["binary_reward"] for c in flat]),
        "uar_distribution": distribution([c["uar_reward"] for c in flat]),
        "zero_variance_binary_group_ratio": sum(len({c["binary_reward"] for c in r["candidates"]}) == 1 for r in rows) / len(rows),
        "zero_variance_uar_group_ratio": sum(len({c["uar_reward"] for c in r["candidates"]}) == 1 for r in rows) / len(rows),
        "mean_completion_tokens": sum(c["completion_tokens"] for c in flat) / len(flat),
        "truncation_rate": sum(c["truncated"] for c in flat) / len(flat),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"model": model_path, "metrics": metrics, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["p0", "p1", "p2"], required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    a = ap.parse_args()
    run(a.variant, a.data, a.model, a.output, a.samples, a.max_new_tokens)
