"""Print training summary metrics from the smoke run."""
import json

s = json.load(open("/root/rivermind-data/training/smoke/training_summary.json"))
for k in ["optimizer_steps", "train_elapsed_seconds", "peak_memory_bytes",
          "trainable_lora_tensors", "changed_lora_tensors",
          "reward_distribution", "zero_variance_groups_observed", "adapter"]:
    print(k, "=", s.get(k))
tm = s.get("training_metrics", {})
for k in ["train_loss", "train_rewards_mean", "train_rewards_std",
          "train_completions_mean_length", "train_kl", "train_grad_norm", "train_runtime"]:
    if k in tm:
        print(k, "=", tm[k])
steps = s.get("steps", [])
print("step_times:", [round(x["elapsed_seconds"], 1) for x in steps])
print("gpu_utils:", [x.get("gpu_utilization_percent") for x in steps])
logs = s.get("logs", [])
print("log_keys_sample:", sorted(logs[0].keys()) if logs else [])
