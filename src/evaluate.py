"""Deterministic dev/test evaluation and paired training-pool rollout."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from .numerical_parser import extract_answer
from .rewards import Thresholds, distribution, score
from .utils import read_config, read_jsonl, save_json


def load_model(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftConfig, PeftModel

    adapter = (Path(model_name) / "adapter_config.json").is_file()
    base = PeftConfig.from_pretrained(model_name).base_model_name_or_path if adapter else model_name
    tokenizer = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="auto")
    if adapter:
        model = PeftModel.from_pretrained(model, model_name)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def generate(model, tokenizer, prompt: list[dict], *, samples: int, max_new_tokens: int):
    import torch
    tokens = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt")
    tokens = tokens.to(model.device)
    with torch.inference_mode():
        sequences = model.generate(input_ids=tokens, max_new_tokens=max_new_tokens,
                                   do_sample=samples > 1, temperature=0.8 if samples > 1 else None,
                                   top_p=0.95 if samples > 1 else None, num_return_sequences=samples,
                                   pad_token_id=tokenizer.pad_token_id)
    results = []
    for seq in sequences:
        generated = seq[tokens.shape[1]:].tolist()
        eos = tokenizer.eos_token_id
        truncated = eos not in generated and len(generated) >= max_new_tokens
        if eos in generated:
            generated = generated[:generated.index(eos)]
        results.append((tokenizer.decode(generated, skip_special_tokens=True), len(generated), truncated))
    return results


def summarize(rows: list[dict], samples: int, elapsed: float) -> dict:
    flat = [c for row in rows for c in row["candidates"]]
    return {"num_prompts": len(rows), "num_candidates": len(flat), "elapsed_seconds": elapsed,
            "seconds_per_prompt": elapsed / len(rows) if rows else None,
            "parse_success_rate": sum(c["parsed"] for c in flat) / len(flat) if flat else None,
            "strict_accuracy": sum(c["binary_reward"] for c in flat) / len(flat) if flat else None,
            "binary_distribution": distribution([c["binary_reward"] for c in flat]),
            "uar_distribution": distribution([c["uar_reward"] for c in flat]),
            "zero_variance_binary_group_ratio": sum(len({c["binary_reward"] for c in row["candidates"]}) == 1 for row in rows) / len(rows) if rows else None,
            "zero_variance_uar_group_ratio": sum(len({c["uar_reward"] for c in row["candidates"]}) == 1 for row in rows) / len(rows) if rows else None,
            "mean_completion_tokens": sum(c["completion_tokens"] for c in flat) / len(flat) if flat else None,
            "truncation_rate": sum(c["truncated"] for c in flat) / len(flat) if flat else None}


def run(model_name: str, data: Path, output: Path, *, samples: int, limit: int, max_new_tokens: int,
        thresholds: Thresholds, seed: int = 42) -> dict:
    import torch
    from transformers import set_seed
    set_seed(seed)
    records = read_jsonl(data)[:limit]
    if not records:
        raise ValueError("No evaluation records")
    model, tokenizer = load_model(model_name)
    rows = []
    start = time.monotonic()
    for row in records:
        outputs = generate(model, tokenizer, row["prompt"], samples=samples, max_new_tokens=max_new_tokens)
        candidates = [{"text": text, "answer": extract_answer(text),
                       "parsed": extract_answer(text) is not None,
                       "binary_reward": score(text, row["answer"], "binary", allow_ratio=row["allow_ratio"], thresholds=thresholds),
                       "uar_reward": score(text, row["answer"], "uar", allow_ratio=row["allow_ratio"], thresholds=thresholds),
                       "completion_tokens": n_tokens, "truncated": truncated}
                      for text, n_tokens, truncated in outputs]
        rows.append({"id": row["id"], "answer": row["answer"], "candidates": candidates})
    elapsed = time.monotonic() - start
    result = {"model": model_name, "dataset": str(data), "seed": seed,
              "sampling": {"samples_per_prompt": samples, "max_new_tokens": max_new_tokens},
              "metrics": summarize(rows, samples, elapsed), "rows": rows,
              "peak_gpu_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
    save_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    config = read_config(args.config)
    result = run(args.model or config["model_name"], args.data, args.output,
                 samples=args.samples, limit=args.limit,
                 max_new_tokens=config["max_completion_length"],
                 thresholds=Thresholds.from_dict(config["reward"]), seed=config["seed"])
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
