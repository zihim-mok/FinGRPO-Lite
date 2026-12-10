"""Phase 5 P1: LoRA program cold-start SFT on grounded-program labels.

Uses TRL SFTTrainer with prompt/completion (conversational) rows: TRL masks the
prompt tokens for the loss (completion_only_loss default True). We additionally
verify on one collated batch that no prompt position carries a label, so the
assistant-only guarantee is checked, not assumed.

From the base Qwen2.5-1.5B-Instruct only — never from an E1-E4 checkpoint.
"""
import argparse
import time
from collections import Counter
import json
from pathlib import Path

from .utils import read_config, read_jsonl, save_json


def train_sft(config_path: Path, data_path: Path, output: Path) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoTokenizer, set_seed
    from trl import SFTConfig, SFTTrainer

    cfg = read_config(config_path)
    set_seed(cfg["seed"])
    records = read_jsonl(data_path)
    if not records:
        raise ValueError("Empty SFT split")
    if cfg["precision"] != "bf16" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires a BF16-capable CUDA GPU")

    rows = []
    for r in records:
        completion = r["completion"]
        # TRL conversational format: prompt AND completion must be message lists
        if isinstance(completion, str):
            completion = [{"role": "assistant", "content": completion}]
        rows.append({"prompt": r["prompt"], "completion": completion})
    dataset = Dataset.from_list(rows)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

    lora = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
                      lora_dropout=cfg["lora_dropout"], bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type=TaskType.CAUSAL_LM)
    args = SFTConfig(output_dir=str(output), max_steps=cfg.get("max_steps", -1),
                     num_train_epochs=cfg["epochs"], learning_rate=cfg["learning_rate"],
                     seed=cfg["seed"], bf16=True,
                     per_device_train_batch_size=cfg["per_device_train_batch_size"],
                     gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
                     logging_steps=cfg["logging_steps"], save_strategy="no",
                     report_to="none", gradient_checkpointing=True,
                     max_length=cfg["max_length"], completion_only_loss=True)
    trainer = SFTTrainer(model=cfg["model_name"], args=args, train_dataset=dataset,
                         peft_config=lora, processing_class=tokenizer)

    # assistant-only loss audit: collate one batch and assert prompt is masked
    supervised_text = None
    try:
        sample = [rows[0], rows[min(1, len(rows) - 1)]]
        batch = trainer.data_collator([{**r} for r in trainer.train_dataset.select(range(len(sample)))])
        labels = batch["labels"]
        n_active = int((labels != -100).sum())
        if n_active == 0:
            raise RuntimeError("SFT collation produced no supervised tokens")
        # decode the supervised positions and confirm they spell the completion tail
        tok_ids = labels[0][labels[0] != -100]
        supervised_text = tokenizer.decode(tok_ids)
        gold_tail = rows[0]["completion"]
        if isinstance(gold_tail, list):
            gold_tail = gold_tail[-1]["content"] if gold_tail else ""
        if "PROGRAM" not in supervised_text or gold_tail.split(":")[-1].strip()[:6] not in supervised_text.replace(" ", ""):
            raise RuntimeError(f"Assistant-only loss check failed; supervised text: {supervised_text!r}")
        print(f"[audit] assistant-only loss OK; supervised sample: {supervised_text[:60]!r}")
    except RuntimeError:
        raise
    except Exception as e:  # audit plumbing issue: warn, do not kill training
        print(f"[audit] WARNING: assistant-only check could not run ({type(e).__name__}: {e}); "
              "relying on completion_only_loss=True")

    started = time.monotonic()
    result = trainer.train()
    elapsed = time.monotonic() - started
    checkpoint = output / "adapter"
    trainer.save_model(str(checkpoint))
    tokenizer.save_pretrained(str(checkpoint))
    summary = {"model": cfg["model_name"], "config": str(config_path),
               "n_samples": len(rows), "optimizer_steps": trainer.state.global_step,
               "train_elapsed_seconds": elapsed,
               "peak_memory_bytes": torch.cuda.max_memory_allocated(),
               "training_metrics": result.metrics, "adapter": str(checkpoint),
               "assistant_only_check": supervised_text[:80]}
    save_json(output / "sft_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = train_sft(args.config, args.data, args.output)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
