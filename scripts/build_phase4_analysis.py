"""Phase 4B: unified analysis -> metrics.csv + 10 figures from local results/phase4 artifacts."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
P4 = ROOT / "results" / "phase4"
FIGS = P4 / "figures"

ARMS = [
    ("E0", "base", "Base (no RL)"),
    ("E1", "e1_binary", "Binary"),
    ("E2", "e2_uar", "UAR"),
    ("E3", "e3_fcar", "FCAR"),
    ("E4", "e4_fcar_dense", "FCAR+Dense"),
]
ARM_COLORS = {"E0": "#8c8c8c", "E1": "#4c78a8", "E2": "#f58518", "E3": "#54a24b", "E4": "#b279a2"}


def load_summary(dir_name):
    p = P4 / dir_name / "training_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def load_dev(name):
    for p in (P4 / name, ROOT / "results" / name):
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def last10(vals):
    return sum(vals[-10:]) / len(vals[-10:]) if vals else None


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    summaries = {tag: load_summary(d) for tag, d, _ in ARMS if tag != "E0"}
    devs = {tag: load_dev(f"{tag.lower()}_dev.json" if tag != "E0" else "e0_dev.json") for tag, _, _ in ARMS}
    cfs = {tag: load_dev(f"cf_{tag.lower()}.json") for tag, _, _ in ARMS}

    rows = []

    def row(metric, E0=None, E1=None, E2=None, E3=None, E4=None, unit=""):
        rows.append({"metric": metric, "E0_base": E0, "E1_binary": E1, "E2_uar": E2,
                     "E3_fcar": E3, "E4_fcar_dense": E4, "unit": unit})

    def pick(d, key):
        return None if d is None else d.get(key)

    def dev_metric(devs, key):
        out = {}
        for tag, _, _ in ARMS:
            m = pick(devs.get(tag), "metrics") or {}
            out[tag] = m.get(key)
        return out

    # ---- dev metrics ----
    strict = dev_metric(devs, "strict_accuracy")
    parse = dev_metric(devs, "parse_success_rate")
    trunc = dev_metric(devs, "truncation_rate")
    mtok = dev_metric(devs, "mean_completion_tokens")
    uar_dist = {tag: (pick(devs.get(tag), "metrics") or {}).get("uar_distribution") for tag, _, _ in ARMS}

    for key, vals in (("dev_strict_accuracy", strict), ("dev_parse_rate", parse),
                      ("dev_truncation_rate", trunc), ("dev_mean_completion_tokens", mtok)):
        row(key, *[vals[t] for t, _, _ in ARMS])

    uar_mean = {t: ((uar_dist[t] or {}).get("0.2", 0) * 0.2 + (uar_dist[t] or {}).get("0.5", 0) * 0.5 +
                    (uar_dist[t] or {}).get("1.0", 0) * 1.0) / 100.0 for t, _, _ in ARMS}
    row("dev_uar_mean_score", *[uar_mean[t] for t, _, _ in ARMS])

    for grade in ("0.0", "0.2", "0.5", "1.0"):
        row(f"dev_uar_share_grade_{grade}", *[uar_dist[t].get(grade) if uar_dist[t] else None for t, _, _ in ARMS])

    # ---- counterfactual metrics ----
    for vt in ("CF-R", "CF-D", "CF-U"):
        vals = {}
        for tag, _, _ in ARMS:
            c = cfs.get(tag)
            bt = (c or {}).get("by_type", {}).get(vt)
            vals[tag] = bt.get("strict_accuracy") if bt else None
        row(f"cf_{vt}_strict_accuracy", *[vals[t] for t, _, _ in ARMS])
    cf_overall = {tag: pick(cfs.get(tag), "by_type") and
                  (lambda bt: sum(v["strict_accuracy"] * v["n"] for v in bt.values()) /
                   max(1, sum(v["n"] for v in bt.values())))(cfs[tag]["by_type"])
                  for tag, _, _ in ARMS}
    row("cf_overall_strict_accuracy", *[cf_overall.get(t) for t, _, _ in ARMS])
    cf_parse = {tag: pick(cfs.get(tag), "by_type") and
                (lambda bt: sum(v["parse_rate"] * v["n"] for v in bt.values()) /
                 max(1, sum(v["n"] for v in bt.values())))(cfs[tag]["by_type"])
                for tag, _, _ in ARMS}
    row("cf_overall_parse_rate", *[cf_parse.get(t) for t, _, _ in ARMS])
    cf_trunc = {tag: pick(cfs.get(tag), "by_type") and
                (lambda bt: sum(v["truncation_rate"] * v["n"] for v in bt.values()) /
                 max(1, sum(v["n"] for v in bt.values())))(cfs[tag]["by_type"])
                for tag, _, _ in ARMS}
    row("cf_overall_truncation_rate", *[cf_trunc.get(t) for t, _, _ in ARMS])
    cf_n = pick(cfs.get("E1"), "n") if cfs.get("E1") else None
    row("cf_dataset_variants", E1=cf_n, unit="count")

    # ---- training metrics ----
    for tag in ("E1", "E2", "E3", "E4"):
        s = summaries.get(tag)
        if not s:
            continue
        logs = s.get("logs", [])
        rmeans = [l.get("rewards/tracked_reward/mean", 0.0) for l in logs]
        rstds = [l.get("reward_std", 0.0) for l in logs]
        fz = [l.get("frac_reward_zero_std", 1.0) for l in logs]
        if tag == "E1":
            globals()["_curves"] = {}
        globals()["_curves"][tag] = {"mean": rmeans, "std": rstds, "fz": fz}
        rd = s.get("reward_distribution", {})
        row(f"train_reward_mean_last10", **{tag: last10(rmeans)})
        row(f"train_reward_std_last10", **{tag: last10(rstds)})
        row(f"train_frac_zero_std_last10", **{tag: last10(fz)})
        row(f"train_reward_1.0_share", **{tag: rd.get("1.0", 0) / max(1, sum(rd.values()))})
        row(f"train_elapsed_minutes", **{tag: s.get("train_elapsed_seconds", 0) / 60})
        row(f"train_peak_gpu_gb", **{tag: s.get("peak_memory_bytes", 0) / 1e9})

    with (P4 / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "E0_base", "E1_binary", "E2_uar", "E3_fcar", "E4_fcar_dense", "unit"])
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    print(f"metrics.csv written: {len(rows)} rows")

    labels = [disp for _, _, disp in ARMS]
    tags = [t for t, _, _ in ARMS]

    # fig01 training reward curves
    plt.figure(figsize=(7, 4.5))
    for tag, data in globals().get("_curves", {}).items():
        plt.plot(range(1, len(data["mean"]) + 1), data["mean"], label=tag, color=ARM_COLORS[tag])
    plt.axhline(0, color="#999", lw=0.8, ls="--")
    plt.xlabel("GRPO step"); plt.ylabel("Mean tracked reward")
    plt.title("Training reward trajectories (Binary / UAR / FCAR)")
    plt.legend(); plt.tight_layout(); plt.savefig(FIGS / "fig01_reward_curves.png", dpi=150); plt.close()

    # fig02 reward std + zero-variance fraction
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    for tag, data in globals().get("_curves", {}).items():
        ax1.plot(range(1, len(data["fz"]) + 1), data["fz"], label=f"{tag} zero-var frac", color=ARM_COLORS[tag])
    ax2 = ax1.twinx()
    for tag, data in globals().get("_curves", {}).items():
        ax2.plot(range(1, len(data["std"]) + 1), data["std"], label=f"{tag} reward std", color=ARM_COLORS[tag], ls=":", alpha=0.7)
    ax1.set_xlabel("GRPO step"); ax1.set_ylabel("Fraction of zero-variance groups")
    ax2.set_ylabel("Group reward std")
    plt.title("Reward variance: learning signal availability")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8); plt.tight_layout()
    plt.savefig(FIGS / "fig02_reward_variance.png", dpi=150); plt.close()

    # fig03 dev strict accuracy
    plt.figure(figsize=(6, 4.5))
    vals = [strict[t] or 0 for t in tags]
    plt.bar(labels, vals, color=[ARM_COLORS[t] for t in tags])
    for i, v in enumerate(vals):
        plt.text(i, v + 0.005, f"{v:.2%}", ha="center", fontsize=9)
    plt.ylabel("Strict accuracy (rounding-aware)"); plt.title("Dev set (100 Qs): strict accuracy")
    plt.tight_layout(); plt.savefig(FIGS / "fig03_dev_strict_accuracy.png", dpi=150); plt.close()

    # fig04 parse + truncation
    x = range(len(tags)); wdt = 0.38
    plt.figure(figsize=(7, 4.5))
    plt.bar([i - wdt / 2 for i in x], [parse[t] or 0 for t in tags], wdt, label="Parse rate", color="#4c78a8")
    plt.bar([i + wdt / 2 for i in x], [trunc[t] or 0 for t in tags], wdt, label="Truncation rate", color="#e45756")
    plt.xticks(list(x), labels); plt.legend()
    plt.title("Dev set: answer extraction & truncation"); plt.tight_layout()
    plt.savefig(FIGS / "fig04_dev_parse_truncation.png", dpi=150); plt.close()

    # fig05 UAR grade distribution
    grades = ["0.0", "0.2", "0.5", "1.0"]
    grade_colors = {"0.0": "#d62728", "0.2": "#ffbf79", "0.5": "#aec7e8", "1.0": "#2ca02c"}
    plt.figure(figsize=(7, 4.5))
    bottoms = [0.0] * len(tags)
    for g in grades:
        vals = [(uar_dist[t] or {}).get(g, 0) / 100.0 for t in tags]
        plt.bar(labels, vals, bottom=bottoms, label=f"grade {g}", color=grade_colors[g])
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    plt.ylabel("Share of dev answers"); plt.title("UAR grade distribution on dev (E0-E3)")
    plt.legend(ncol=4, fontsize=8); plt.tight_layout()
    plt.savefig(FIGS / "fig05_uar_distribution.png", dpi=150); plt.close()

    # fig06 CF accuracy by variant
    vts = ["CF-R", "CF-D", "CF-U"]
    x = range(len(vts)); wdt = 0.2
    plt.figure(figsize=(7, 4.5))
    for i, t in enumerate(tags):
        vals = [((cfs.get(t) or {}).get("by_type", {}).get(v) or {}).get("strict_accuracy", 0) or 0 for v in vts]
        plt.bar([j + (i - 1.5) * wdt for j in x], vals, wdt, label=t, color=ARM_COLORS[t])
    plt.xticks(list(x), vts); plt.legend()
    plt.ylabel("Strict accuracy on variants"); plt.title("TwinFinQA: accuracy by counterfactual type")
    plt.tight_layout(); plt.savefig(FIGS / "fig06_cf_by_variant.png", dpi=150); plt.close()

    # fig07 CF overall
    plt.figure(figsize=(6, 4.5))
    vals = [cf_overall.get(t) or 0 for t in tags]
    plt.bar(labels, vals, color=[ARM_COLORS[t] for t in tags])
    for i, v in enumerate(vals):
        plt.text(i, v + 0.005, f"{v:.2%}", ha="center", fontsize=9)
    plt.ylabel("Strict accuracy"); plt.title("TwinFinQA overall (64 variants)")
    plt.tight_layout(); plt.savefig(FIGS / "fig07_cf_overall.png", dpi=150); plt.close()

    # fig08 robustness delta: dev vs CF
    plt.figure(figsize=(7, 4.5))
    for i, t in enumerate(tags):
        d = strict[t] or 0; c = cf_overall.get(t) or 0
        plt.bar([i - 0.19, i + 0.19], [d, c], 0.36, color=[ARM_COLORS[t], ARM_COLORS[t]], alpha=1.0 if i == 0 else 0.55)
        plt.text(i - 0.19, d + 0.004, f"{d:.1%}", ha="center", fontsize=8)
        plt.text(i + 0.19, c + 0.004, f"{c:.1%}", ha="center", fontsize=8)
    plt.bar(0, 0, color="#bbb", label="dev (original)")
    plt.bar(0, 0, color="#bbb", alpha=0.55, label="counterfactual")
    plt.xticks(range(len(tags)), labels); plt.legend(fontsize=8)
    plt.ylabel("Strict accuracy"); plt.title("Original vs counterfactual performance")
    plt.tight_layout(); plt.savefig(FIGS / "fig08_robustness_delta.png", dpi=150); plt.close()

    # fig09 completion length
    plt.figure(figsize=(7, 4.5))
    train_len = {}
    for tag in ("E1", "E2", "E3"):
        if globals().get("_curves") and tag in globals()["_curves"]:
            pass
    vals = [mtok[t] or 0 for t in tags]
    plt.bar(labels, vals, color=[ARM_COLORS[t] for t in tags])
    for i, v in enumerate(vals):
        plt.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=9)
    plt.ylabel("Mean completion tokens"); plt.title("Dev set: response verbosity")
    plt.tight_layout(); plt.savefig(FIGS / "fig09_completion_tokens.png", dpi=150); plt.close()

    # fig10 training reward mean (last10) comparison
    plt.figure(figsize=(6, 4.5))
    t10 = []
    for t in ("E1", "E2", "E3", "E4"):
        s = summaries.get(t)
        if s:
            logs = s.get("logs", [])
            t10.append((t, last10([l.get("rewards/tracked_reward/mean", 0.0) for l in logs])))
    plt.bar([t for t, _ in t10], [v for _, v in t10], color=[ARM_COLORS[t] for t, _ in t10])
    for i, (t, v) in enumerate(t10):
        plt.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=9)
    plt.ylabel("Mean reward (last 10 steps)"); plt.title("Training reward by reward-shaping mode")
    plt.tight_layout(); plt.savefig(FIGS / "fig10_train_reward_modes.png", dpi=150); plt.close()

    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
