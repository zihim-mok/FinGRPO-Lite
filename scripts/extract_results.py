"""Extract all Phase 1-2 result data for the report."""
import json

print("========== BASELINE ROLLOUT ==========")
b = json.load(open("/root/rivermind-data/results/smoke_baseline.json"))
m = b["metrics"]
for k, v in m.items():
    print(k, "=", v)
print("peak_gpu_gb =", round(b.get("peak_gpu_bytes", 0) / 1e9, 2))

print()
print("========== RELOAD CHECK ==========")
r = json.load(open("/root/rivermind-data/results/smoke_checkpoint_reload.json"))
rm = r["metrics"]
for k in ["num_prompts", "num_candidates", "elapsed_seconds", "parse_success_rate", "strict_accuracy"]:
    print(k, "=", rm.get(k))
print("model =", r.get("model"))

print()
print("========== TRAINING KL/LOSS CURVE ==========")
s = json.load(open("/root/rivermind-data/training/smoke/training_summary.json"))
for row in s.get("logs", []):
    print(f"step={row.get('step')} loss={row.get('loss')} reward={row.get('reward')} "
          f"kl={row.get('rewards/tracked_reward/mean')} frac_zero_std={row.get('frac_reward_zero_std')} "
          f"grad_norm={row.get('grad_norm')} comp_len={row.get('completions/mean_length')} "
          f"entropy={row.get('entropy')}")

print()
print("========== SAMPLE PROMPT (from processed train) ==========")
with open("/root/rivermind-data/finqa/processed/train.jsonl") as f:
    row = json.loads(f.readline())
print("id =", row["id"])
print("answer =", row["answer"], "| allow_ratio =", row["allow_ratio"], "| prompt_tokens =", row["prompt_tokens"])
print("prompt[0] content first 400 chars:", row["prompt"][0]["content"][:400])

print()
print("========== BASELINE SAMPLE CANDIDATES ==========")
rows = b["rows"][:3]
for row in rows:
    print("---", row["id"], "gold:", row["answer"])
    for c in row["candidates"][:2]:
        print("  pred:", c["answer"], "| binary:", c["binary_reward"], "| uar:", c["uar_reward"],
              "| trunc:", c["truncated"], "| text[80:]", c["text"][-80:].replace(chr(10), " "))
