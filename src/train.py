"""Bounded GRPO + LoRA training; never launches a full experiment implicitly."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import time

from .rewards import Thresholds, reward_fn
from .utils import read_config, read_jsonl, save_json


def gpu_utilization():
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=3, check=True).stdout
        return int(output.splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def train(config_path: Path, data_path: Path, output: Path, *, mode: str | None = None,
          max_steps: int | None = None, wall_clock_minutes: float | None = None,
          match_tolerance: float | None = None):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    cfg = read_config(config_path)
    mode = mode or cfg["reward_mode"]
    steps = max_steps if max_steps is not None else cfg["max_steps"]
    minutes = wall_clock_minutes if wall_clock_minutes is not None else cfg["wall_clock_minutes"]
    if steps < 1 or minutes <= 0:
        raise ValueError("Steps and wall time must be positive")
    if cfg["precision"] != "bf16" or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This configuration requires a BF16-capable CUDA GPU")
    if cfg["use_4bit"]:
        raise NotImplementedError("4-bit fallback requires a separate reviewed configuration")
    effective_batch = cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]
    if effective_batch % cfg["num_generations"]:
        raise ValueError("Effective GRPO batch must be divisible by num_generations")
    set_seed(cfg["seed"])
    records = read_jsonl(data_path)
    if not records:
        raise ValueError("Empty train split")
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    columns = ["prompt", "answer", "allow_ratio"]
    if mode == "fcar" and "negatives_json" in records[0]:
        columns += ["id", "negatives_json"]
    dataset = Dataset.from_list([{k: row[k] for k in columns} for row in records])

    class AuditCallback(TrainerCallback):
        def __init__(self):
            self.started = time.monotonic()
            self.step_started = self.started
            self.steps = []
            self.logs = []

        def on_step_begin(self, args, state, control, **kwargs):
            self.step_started = time.monotonic()
            if (self.step_started - self.started) / 60 >= minutes:
                control.should_training_stop = True
            return control

        def on_step_end(self, args, state, control, **kwargs):
            self.steps.append({"step": state.global_step, "elapsed_seconds": time.monotonic()-self.step_started,
                               "gpu_utilization_percent": gpu_utilization()})
            if (time.monotonic() - self.started) / 60 >= minutes:
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            self.logs.append({"step": state.global_step, **(logs or {})})

    callback = AuditCallback()
    thresholds = Thresholds.from_dict(cfg["reward"])
    rewards_seen = []
    zero_variance_groups = [0, 0]
    tol = match_tolerance if match_tolerance is not None else cfg.get("fcar_match_tolerance", 0.01)
    base_reward = reward_fn(mode, thresholds, match_tolerance=tol)

    def tracked_reward(completions, answer, allow_ratio, **kwargs):
        scores = base_reward(completions, answer, allow_ratio, **kwargs)
        rewards_seen.extend(scores)
        # GRPO returns completions grouped by prompt. Check grouping using
        # repeated gold-answer metadata to avoid reporting assumed groups.
        n = cfg["num_generations"]
        for i in range(0, len(scores), n):
            group = scores[i:i+n]
            if len(group) == n and len(set(answer[i:i+n])) == 1:
                zero_variance_groups[1] += 1
                zero_variance_groups[0] += len(set(group)) == 1
        return scores

    lora = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
                      lora_dropout=cfg["lora_dropout"], bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type=TaskType.CAUSAL_LM)
    arguments = GRPOConfig(output_dir=str(output), max_steps=steps,
                           learning_rate=cfg["learning_rate"], seed=cfg["seed"], bf16=True,
                           per_device_train_batch_size=cfg["per_device_train_batch_size"],
                           gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
                           num_generations=cfg["num_generations"],
                           max_completion_length=cfg["max_completion_length"],
                           logging_steps=cfg["logging_steps"], save_strategy="no", report_to="none",
                           gradient_checkpointing=True, remove_unused_columns=False,
                           model_init_kwargs={"dtype": torch.bfloat16})
    trainer = GRPOTrainer(model=cfg["model_name"], args=arguments, train_dataset=dataset,
                          reward_funcs=tracked_reward, peft_config=lora, processing_class=tokenizer,
                          callbacks=[callback])
    trainable = {name: param.detach().float().cpu().clone() for name, param in trainer.model.named_parameters() if param.requires_grad and "lora_" in name}
    if not trainable:
        raise RuntimeError("No LoRA trainable parameters were found")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    train_result = trainer.train()
    elapsed = time.monotonic()-started
    changed = sum(not torch.equal(before, dict(trainer.model.named_parameters())[name].detach().float().cpu())
                  for name, before in trainable.items())
    checkpoint = output / "adapter"
    trainer.save_model(str(checkpoint))
    tokenizer.save_pretrained(str(checkpoint))
    summary = {"model": cfg["model_name"], "config": str(config_path), "reward_mode": mode,
               "optimizer_steps": trainer.state.global_step, "train_elapsed_seconds": elapsed,
               "peak_memory_bytes": torch.cuda.max_memory_allocated(),
               "trainable_lora_tensors": len(trainable), "changed_lora_tensors": changed,
               "reward_distribution": dict(Counter(str(x) for x in rewards_seen)),
               "zero_variance_groups_observed": zero_variance_groups,
               "training_metrics": train_result.metrics, "steps": callback.steps,
               "logs": callback.logs, "adapter": str(checkpoint)}
    save_json(output / "training_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["binary", "uar"])
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--wall-clock-minutes", type=float)
    parser.add_argument("--match-tolerance", type=float)
    args = parser.parse_args()
    summary = train(args.config, args.data, args.output, mode=args.mode,
                    max_steps=args.max_steps, wall_clock_minutes=args.wall_clock_minutes,
                    match_tolerance=args.match_tolerance)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("logs", "steps")}, indent=2, default=str))


if __name__ == "__main__":
    main()
