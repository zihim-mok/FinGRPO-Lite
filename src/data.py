"""Validate, filter and sample the original FinQA splits without label leakage."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

from .numerical_parser import parse_quantity
from .prompts import messages
from .utils import save_json

SPLITS = {"train": "train.json", "validation": "dev.json", "test": "test.json"}


def context_text(record: dict) -> str:
    parts = [
        "Before table:\n" + "\n".join(str(x) for x in record["pre_text"]),
        "Table:\n" + "\n".join(" | ".join(str(cell) for cell in row) for row in record["table"]),
        "After table:\n" + "\n".join(str(x) for x in record["post_text"]),
    ]
    return "\n\n".join(parts)


def convert(record: dict, tokenizer, context_budget: int, variant: str = "p0") -> tuple[dict | None, str | None]:
    if not isinstance(record, dict) or not record.get("id"):
        return None, "missing_id"
    qa = record.get("qa", {})
    if not isinstance(qa, dict) or not isinstance(qa.get("question"), str):
        return None, "missing_question"
    answer = qa.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return None, "missing_answer"
    quantity = parse_quantity(answer)
    if quantity is None:
        return None, "nonnumeric_or_unsupported_answer"
    # A bare number may inherit an unstated scale from the source table. The
    # restricted benchmark admits only answers with an explicit unit marker.
    if quantity.kind == "number":
        return None, "ambiguous_unit"
    if any(not isinstance(record.get(key), list) for key in ("pre_text", "table", "post_text")):
        return None, "missing_context"
    prompt = messages(context_text(record), qa["question"], variant)
    tokens = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
    if len(tokens) > context_budget:
        return None, "over_context_budget"
    # Only these fields reach training or evaluation. Never pass gold_inds,
    # program, program_re, exe_ans, or supporting-fact labels to the prompt.
    return {"id": record["id"], "prompt": prompt, "answer": answer,
            "allow_ratio": quantity.kind == "percent", "prompt_tokens": len(tokens)}, None


def prepare_splits(raw_dir: Path, output_dir: Path, tokenizer, *, train_size: int = 512,
                   validation_size: int = 100, context_budget: int = 2048, seed: int = 42,
                   variant: str = "p0") -> dict:
    split_ids: dict[str, set[str]] = {}
    stats = {}
    sources = {}
    for name, filename in SPLITS.items():
        raw = json.loads((raw_dir / filename).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError(f"{filename} must be a JSON array")
        ids = [item["id"] for item in raw if isinstance(item, dict) and "id" in item]
        if len(ids) != len(raw) or len(set(ids)) != len(ids):
            raise ValueError(f"Missing or repeated sample ID in {filename}")
        sources[name] = raw
        split_ids[name] = set(ids)
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if split_ids[a] & split_ids[b]:
            raise ValueError(f"Raw splits overlap: {a} / {b}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, raw in sources.items():
        filtered = Counter()
        filtered_ids = {}
        candidates = []
        for item in raw:
            result, reason = convert(item, tokenizer, context_budget, variant)
            if reason:
                filtered[reason] += 1
                filtered_ids.setdefault(reason, []).append(item["id"])
            else:
                candidates.append(result)
        random.Random(f"{seed}:{name}").shuffle(candidates)
        requested = train_size if name == "train" else validation_size if name == "validation" else None
        if requested is not None and len(candidates) < requested:
            raise ValueError(f"{name}: only {len(candidates)} valid examples, requested {requested}")
        selected = candidates[:requested]
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for row in selected:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[name] = {"raw_count": len(raw), "eligible_count": len(candidates),
                       "selected_count": len(selected), "filtered": dict(filtered),
                       "filtered_ids_by_reason": filtered_ids,
                       "schema": {"fields": sorted(raw[0]), "qa_fields": sorted(raw[0].get("qa", {}))} if raw else {},
                       "raw_ids": sorted(split_ids[name]), "selected_ids": [row["id"] for row in selected]}
    manifest = {"seed": seed, "context_budget": context_budget, "prompt_variant": variant,
                "splits": stats,
                "restricted_task": "Explicit percent, currency, or scale answers only; no truncation."}
    save_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--train-size", type=int, default=512)
    parser.add_argument("--validation-size", type=int, default=100)
    parser.add_argument("--context-budget", type=int, default=2048)
    parser.add_argument("--variant", choices=["p0", "p1", "p2"], default="p0")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    manifest = prepare_splits(args.raw_dir, args.output_dir, tokenizer,
                              train_size=args.train_size, validation_size=args.validation_size,
                              context_budget=args.context_budget, variant=args.variant)
    print(json.dumps({k: {f: v for f, v in s.items() if not f.endswith("ids")}
                      for k, s in manifest["splits"].items()}, indent=2))


if __name__ == "__main__":
    main()
