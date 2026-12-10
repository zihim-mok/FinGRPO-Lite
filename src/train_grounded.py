"""Phase 5 GRPO for grounded programs: Binary Execution vs CGER.

Same family as src/train.py but with execution-based rewards and optional
adapter resume (P2/P3 must start from the SAME P1 checkpoint). Never touches
E1-E4 outputs.
"""
import argparse
import time
from collections import Counter
import json
from pathlib import Path

from .grounded_rewards import grounded_reward_fn
from .utils import read_config, read_jsonl, save_json


def train_grounded(config_path: Path, data_path: Path, output: Path,
                   mode: str | None = None, max_steps: int | None = None,
                   wall_clock_minutes: float | None = None) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import GRPOConfig, GRPOTrainer

    cfg = read_config(config_path)
    mode = mode or cfg["reward_mode"]
    if mode not in ("binary_exec", "cger"):
        raise ValueError(f"Unknown grounded reward mode: {mode}")
    steps = max_steps if max_steps is not None else cfg["max_steps"]
    minutes = wall_clock_minutes if wall_clock_minutes is not None else cfg["wall_clock_minutes"]
    set_seed(cfg["seed"])
    records = read_jsonl(data_path)
    # CGER training pool: only samples with at least one verified CF variant.
    # Samples without variants are excluded here (they are flagged in the data
    # file) so the degraded-reward path never enters the main comparison.
    if mode == "cger" and cfg.get("strict_cger_pool", True):
        before = len(records)
        records = [r for r in records
                   if json.loads(r["grounded_json"]).get("variants")]
        print(f"CGER pool: {len(records)}/{before} rows with verified counterfactuals")
    if not records:
        raise ValueError("Empty grounded train split")
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    columns = ["prompt", "grounded_json", "id"]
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
            self.steps.append({"step": state.global_step,
                               "elapsed_seconds": time.monotonic() - self.step_started,
                               "gpu_utilization_percent": _gpu_util()})
            if (time.monotonic() - self.started) / 60 >= minutes:
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            self.logs.append({"step": state.global_step, **(logs or {})})

    def _gpu_util():
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            return pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        except Exception:
            return -1

    callback = AuditCallback()
    base_reward = grounded_reward_fn(mode)

    def tracked_reward(completions, grounded_json, id=None, **kwargs):
        scores = base_reward(completions, grounded_json, id=id, **kwargs)
        return scores

    lora = LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
                      lora_dropout=cfg["lora_dropout"], bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type=TaskType.CAUSAL_LM)
    arguments = GRPOConfig(output_dir=str(output), max_steps=steps,
                           learning_rate=cfg["learning_rate"], seed=cfg["seed"],
                           bf16=True,
                           per_device_train_batch_size=cfg["per_device_train_batch_size"],
                           gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
                           num_generations=cfg["num_generations"],
                           max_completion_length=cfg["max_completion_length"],
                           logging_steps=cfg["logging_steps"], save_strategy="no",
                           report_to="none", gradient_checkpointing=True,
                           remove_unused_columns=False,
                           model_init_kwargs={"dtype": torch.bfloat16})

    adapter_path = cfg.get("adapter_path")
    if adapter_path:
        base = AutoModelForCausalLM.from_pretrained(cfg["model_name"],
                                                    dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
        trainer = GRPOTrainer(model=model, args=arguments, train_dataset=dataset,
                              reward_funcs=tracked_reward, processing_class=tokenizer,
                              callbacks=[callback])
    else:
        trainer = GRPOTrainer(model=cfg["model_name"], args=arguments,
                              train_dataset=dataset, reward_funcs=tracked_reward,
                              peft_config=lora, processing_class=tokenizer,
                              callbacks=[callback])

    rewards_seen = []
    zero_var = [0, 0]
    n = cfg["num_generations"]
    base_call = tracked_reward

    def counting_reward(completions, grounded_json, id=None, **kwargs):
        scores = base_call(completions, grounded_json, id=id, **kwargs)
        rewards_seen.extend(scores)
        for i in range(0, len(scores), n):
            group = scores[i:i + n]
            if len(group) == n:
                zero_var[1] += 1
                zero_var[0] += len(set(group)) == 1
        return scores

    trainer.reward_funcs = [counting_reward]

    started = time.monotonic()
    train_result = trainer.train()
    elapsed = time.monotonic() - started
    checkpoint = output / "adapter"
    trainer.save_model(str(checkpoint))
    tokenizer.save_pretrained(str(checkpoint))
    summary = {"model": cfg["model_name"], "adapter_start": adapter_path,
               "config": str(config_path), "reward_mode": mode,
               "optimizer_steps": trainer.state.global_step,
               "train_elapsed_seconds": elapsed,
               "peak_memory_bytes": torch.cuda.max_memory_allocated(),
               "reward_distribution": dict(Counter(str(x) for x in rewards_seen)),
               "zero_variance_groups_observed": zero_var,
               "training_metrics": train_result.metrics, "steps": callback.steps,
               "logs": callback.logs, "adapter": str(checkpoint)}
    save_json(output / "training_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["binary_exec", "cger"])
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--wall-clock-minutes", type=float)
    args = parser.parse_args()
    summary = train_grounded(args.config, args.data, args.output, mode=args.mode,
                             max_steps=args.max_steps,
                             wall_clock_minutes=args.wall_clock_minutes)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("logs", "steps")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
