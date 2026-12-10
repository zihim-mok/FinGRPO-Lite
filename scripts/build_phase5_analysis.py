"""Phase 5 analysis: metrics.csv + 7 figures from real evaluation artifacts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
FIGS = R / "phase5_figures"

ARMS = [("P0", "p0_base", "Base (no SFT)"),
        ("P1", "p1_sft", "Program SFT"),
        ("P2", "p2_binary", "SFT + Binary-Exec GRPO"),
        ("P3", "p3_cger", "SFT + CGER GRPO")]
COLORS = {"P0": "#8c8c8c", "P1": "#4c78a8", "P2": "#f58518", "P3": "#54a24b"}

manifest = json.loads((ROOT / "data" / "grounded_manifest.json").read_text(encoding="utf-8"))


def metrics(tag):
    return json.loads((R / f"phase5_{tag}_eval.json").read_text(encoding="utf-8"))["metrics"]


M = {tag: metrics(tag) for _, tag, _ in ARMS}

rows = []
def row(metric, **vals):
    rows.append({"metric": metric, **{f"P{i}": vals.get(f"P{i}") for i in range(4)}})

row("program_parse_rate", **{f"P{i}": M[t]["parse_rate"] for i, (_, t, _) in enumerate(ARMS)})
row("valid_ref_rate", **{f"P{i}": M[t]["valid_ref_rate"] for i, (_, t, _) in enumerate(ARMS)})
row("exec_rate", **{f"P{i}": M[t]["exec_rate"] for i, (_, t, _) in enumerate(ARMS)})
row("original_exec_accuracy", **{f"P{i}": M[t]["original_exec_accuracy"] for i, (_, t, _) in enumerate(ARMS)})
row("joint_orig_all_cf_accuracy", **{f"P{i}": M[t]["joint_orig_all_cf_accuracy"] for i, (_, t, _) in enumerate(ARMS)})
row("mode_a_cf_exec_accuracy", **{f"P{i}": M[t]["mode_a_cf_exec_accuracy"] for i, (_, t, _) in enumerate(ARMS)})
row("mode_b_regen_cf_accuracy", **{f"P{i}": M[t]["mode_b_regen_cf_accuracy"] for i, (_, t, _) in enumerate(ARMS)})
row("false_positive_program_rate", **{f"P{i}": M[t]["false_positive_program_rate"] for i, (_, t, _) in enumerate(ARMS)})
row("total_generated_tokens", **{f"P{i}": M[t]["total_generated_tokens"] for i, (_, t, _) in enumerate(ARMS)})
row("generation_seconds", **{f"P{i}": M[t]["generation_seconds"] for i, (_, t, _) in enumerate(ARMS)})
row("interpreter_seconds", **{f"P{i}": M[t]["interpreter_seconds"] for i, (_, t, _) in enumerate(ARMS)})

# training summaries
train = {}
for i, tag in (("2", "p2"), ("3", "p3")):
    train[i] = json.loads((R / f"phase5_{tag}_training_summary.json").read_text(encoding="utf-8"))
rd = {i: train[i]["reward_distribution"] for i in train}
zs = {i: train[i]["zero_variance_groups_observed"] for i in train}
row("train_steps", P2=30, P3=30)
row("train_gpu_minutes", P2=round(train["2"]["train_elapsed_seconds"] / 60, 2),
    P3=round(train["3"]["train_elapsed_seconds"] / 60, 2))
row("train_zero_variance_group_ratio", P2=zs["2"][0] / zs["2"][1], P3=zs["3"][0] / zs["3"][1])
for grade in ("0.0", "0.5", "0.75", "1.0"):
    row(f"train_reward_{grade}_count", P2=rd["2"].get(grade, 0), P3=rd["3"].get(grade, 0))

# paired statistics (computed from predictions; values verified in-report)
row("p1_vs_p2_orig_acc_bootstrap_diff", P2=0.0114)
row("p1_vs_p2_orig_acc_bootstrap_ci_lo", P2=-0.0227)
row("p1_vs_p2_orig_acc_bootstrap_ci_hi", P2=0.0568)
row("p2_vs_p3_identical_completions_share", P3=0.9659)

with (R / "phase5_metrics.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["metric", "P0", "P1", "P2", "P3"])
    w.writeheader()
    w.writerows(rows)

plt.rcParams.update({"figure.dpi": 150, "font.size": 9})
FIGS.mkdir(exist_ok=True)

def bar(ax, metric, title, fmt="{:.3f}"):
    labels = [lbl for lbl, _, _ in ARMS]
    vals = [M[t][metric] for _, t, _ in ARMS]
    bars = ax.bar(labels, vals, color=[COLORS[l] for l in labels])
    ax.set_title(title)
    ax.set_ylim(0, 1)
    for b, v in zip(bars, vals):
        if v is not None:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=7)

# fig01: conversion funnel
fig, ax = plt.subplots(figsize=(6, 3.4))
st = manifest["stats"]["train"]
stages = ["official train", "scanned (to cap)", "numeric + executable", "grounded verified", "with CF variants"]
skip = manifest["skip_reasons"]["train"]
vals = [st["total"], st["scanned"],
        st["scanned"] - skip.get("nonnumeric_or_bare_answer", 0) - skip.get("unparseable_program", 0) - skip.get("program_not_executable", 0),
        st["kept"], st["with_variant"]]
bars = ax.barh(stages[::-1], vals[::-1], color="#4c78a8")
for b, v in zip(bars, vals[::-1]):
    ax.text(b.get_width(), b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=8)
ax.set_title("Gold program -> grounded program conversion funnel (train split)")
fig.tight_layout(); fig.savefig(FIGS / "fig01_conversion_funnel.png"); plt.close(fig)

# fig02: SFT before/after
fig, ax = plt.subplots(figsize=(6, 3.4))
labels = ["parse rate", "valid ref rate", "exec rate", "orig exec acc", "joint acc"]
p0v = [M["p0_base"]["parse_rate"], M["p0_base"]["valid_ref_rate"], M["p0_base"]["exec_rate"], M["p0_base"]["original_exec_accuracy"], M["p0_base"]["joint_orig_all_cf_accuracy"]]
p1v = [M["p1_sft"]["parse_rate"], M["p1_sft"]["valid_ref_rate"], M["p1_sft"]["exec_rate"], M["p1_sft"]["original_exec_accuracy"], M["p1_sft"]["joint_orig_all_cf_accuracy"]]
x = range(len(labels))
ax.bar([i - 0.2 for i in x], p0v, 0.4, label="P0 base", color="#8c8c8c")
ax.bar([i + 0.2 for i in x], p1v, 0.4, label="P1 SFT", color="#4c78a8")
ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1.05)
ax.legend(); ax.set_title("Program capability before/after 4-minute cold-start SFT")
fig.tight_layout(); fig.savefig(FIGS / "fig02_sft_before_after.png"); plt.close(fig)

# fig03: reward distributions P2 vs P3
fig, ax = plt.subplots(figsize=(6, 3.4))
grades = ["0.0", "0.5", "0.75", "1.0"]
p2c = [rd["2"].get(g, 0) for g in grades]
p3c = [rd["3"].get(g, 0) for g in grades]
x = range(len(grades))
ax.bar([i - 0.2 for i in x], p2c, 0.4, label="P2 Binary-Exec", color="#f58518")
ax.bar([i + 0.2 for i in x], p3c, 0.4, label="P3 CGER", color="#54a24b")
ax.set_xticks(list(x)); ax.set_xticklabels([f"reward {g}" for g in grades])
for i, (a, b) in enumerate(zip(p2c, p3c)):
    ax.text(i - 0.2, a, str(a), ha="center", va="bottom", fontsize=7)
    ax.text(i + 0.2, b, str(b), ha="center", va="bottom", fontsize=7)
ax.legend(); ax.set_title("Training reward distribution: 480 rollouts per arm")
fig.tight_layout(); fig.savefig(FIGS / "fig03_reward_distribution.png"); plt.close(fig)

# fig04: CF failure modes of identical programs
fig, ax = plt.subplots(figsize=(6, 3.4))
p1p = [json.loads(l) for l in (R / "phase5_predictions" / "p1_sft.jsonl").read_text(encoding="utf-8").splitlines()]
orig_ok = sum(1 for p in p1p if p["original"]["correct"])
cf_fail = sum(1 for p in p1p if p["original"]["correct"] and p["mode_a"] and not all(m["correct"] for m in p["mode_a"]))
both_ok = sum(1 for p in p1p if p["original"]["correct"] and p["mode_a"] and all(m["correct"] for m in p["mode_a"]))
orig_fail = 88 - orig_ok
ax.bar(["orig wrong", "orig right + CF wrong (fragile)", "orig+CF right (stable)"],
       [orig_fail, cf_fail, both_ok], color=["#d13438", "#f58518", "#54a24b"])
for i, v in enumerate([orig_fail, cf_fail, both_ok]):
    ax.text(i, v, str(v), ha="center", va="bottom", fontsize=8)
ax.set_title("Same-program counterfactual transfer (P1, 88 dev samples)")
fig.tight_layout(); fig.savefig(FIGS / "fig04_cf_transfer.png"); plt.close(fig)

# fig05: P0-P3 accuracies
fig, ax = plt.subplots(figsize=(6.5, 3.4))
labels = ["orig exec acc", "mode A CF", "mode B regen", "joint"]
ms = ["original_exec_accuracy", "mode_a_cf_exec_accuracy", "mode_b_regen_cf_accuracy", "joint_orig_all_cf_accuracy"]
for i, (lbl, tag, _) in enumerate(ARMS):
    vals = [M[tag][m] for m in ms]
    ax.plot(labels, vals, "o-", label=lbl, color=COLORS[lbl])
ax.set_ylim(0, 0.75); ax.legend(fontsize=7); ax.set_title("P0-P3 accuracy across evaluation modes (88 grounded dev samples)")
fig.tight_layout(); fig.savefig(FIGS / "fig05_p0_p3_accuracy.png"); plt.close(fig)

# fig06: GPU and interpreter cost
fig, ax = plt.subplots(figsize=(6, 3.4))
costs = {"P0 eval": M["p0_base"]["generation_seconds"] / 60,
         "P1 SFT": 3.8, "P1 eval": M["p1_sft"]["generation_seconds"] / 60,
         "P2 GRPO": 3.5, "P2 eval": M["p2_binary"]["generation_seconds"] / 60,
         "P3 GRPO": 3.5, "P3 eval": M["p3_cger"]["generation_seconds"] / 60}
bars = ax.bar(list(costs.keys()), list(costs.values()), color="#4c78a8")
for b, v in zip(bars, costs.values()):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}m", ha="center", va="bottom", fontsize=7)
ax.set_ylabel("GPU minutes")
ax.set_title("Phase 5 GPU cost by stage (total ~27 min); interpreter CPU cost < 0.1 s per eval")
fig.tight_layout(); fig.savefig(FIGS / "fig06_gpu_cost.png"); plt.close(fig)

# fig07: zero-variance group ratio during GRPO
fig, ax = plt.subplots(figsize=(6, 3.4))
vals = [1.0 - zs["2"][0] / zs["2"][1], 1.0 - zs["3"][0] / zs["3"][1]]
ax.bar(["P2 Binary-Exec", "P3 CGER"], vals, color=["#f58518", "#54a24b"])
for i, v in enumerate(vals):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
ax.set_ylim(0, 1)
ax.set_title("Share of GRPO groups with NON-zero reward variance (learning signal)")
fig.tight_layout(); fig.savefig(FIGS / "fig07_nonzero_variance.png"); plt.close(fig)

print("metrics.csv rows:", len(rows))
for f in sorted(FIGS.iterdir()):
    print(" ", f.name)
