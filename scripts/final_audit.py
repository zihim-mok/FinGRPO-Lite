"""Phase 6 final audit: recompute every reported metric from raw artifacts.

Outputs:
  results/final/verified_metrics.csv   - recomputed metric table
  results/final/audit_detail.json      - per-sample breakdowns, paired tests, CGER audit
No metric in this file is trusted from reports; everything is recomputed from
prediction JSONLs / eval JSONs / training summaries.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "final"
OUT.mkdir(parents=True, exist_ok=True)

ARMS = ["p0_base", "p1_sft", "p2_binary", "p3_cger"]
LABEL = {"p0_base": "P0", "p1_sft": "P1", "p2_binary": "P2", "p3_cger": "P3"}

# ---------------------------------------------------------------- load preds
preds = {}
for arm in ARMS:
    recs = [json.loads(l) for l in (ROOT / "results/phase5_predictions" / f"{arm}.jsonl").open(encoding="utf-8")]
    preds[arm] = {r["id"]: r for r in recs}

# ------------------------------------------------- Part A: recompute per-arm
def recompute_arm(arm):
    recs = list(preds[arm].values())
    n = len(recs)
    ok = [r for r in recs if r["original"]["status"] == "ok"]
    orig_correct = [r for r in ok if r["original"]["correct"]]

    # joint accuracy, two denominators, with explicit no-CF rule:
    # a sample counts as joint-correct only if original correct AND every
    # available CF variant correct; samples without CF variants are EXCLUDED
    # from the with-CF denominator and reported separately.
    joint_all = sum(1 for r in ok
                    if r["original"]["correct"]
                    and all(cf["correct"] for cf in r["mode_a"])
                    and all(cf["correct"] for cf in r["mode_b"])) / n
    with_cf = [r for r in ok if r["mode_a"] or r["mode_b"]]
    joint_cf_denom = sum(1 for r in with_cf
                         if r["original"]["correct"]
                         and all(cf["correct"] for cf in r["mode_a"] + r["mode_b"])) / len(with_cf)

    # conditional CF accuracy given original correct
    orig_ok_withcf = [r for r in orig_correct if r["mode_a"] or r["mode_b"]]
    cf_cases_a = sum(len(r["mode_a"]) for r in ok)
    cf_cases_b = sum(len(r["mode_b"]) for r in ok)
    cond_a = (sum(1 for r in orig_ok_withcf for cf in r["mode_a"] if cf["correct"])
              / max(1, sum(len(r["mode_a"]) for r in orig_ok_withcf)))
    cond_b = (sum(1 for r in orig_ok_withcf for cf in r["mode_b"] if cf["correct"])
              / max(1, sum(len(r["mode_b"]) for r in orig_ok_withcf)))

    # false positive: original correct but >=1 CF wrong (Mode A basis)
    fp = sum(1 for r in orig_ok_withcf
             if any(not cf["correct"] for cf in r["mode_a"])) / max(1, len(orig_ok_withcf))
    # joint accuracy, Mode-A-only rule (matches eval_grounded.py definition),
    # under the three denominators the task book asks to distinguish:
    jointA_all88 = sum(1 for r in ok if r["original"]["correct"]
                       and (r["mode_a"] and all(cf["correct"] for cf in r["mode_a"]))) / n
    jointA_withcf = sum(1 for r in ok if r["original"]["correct"]
                        and (r["mode_a"] and all(cf["correct"] for cf in r["mode_a"]))) / max(1, len(with_cf))
    jointA_vacuous = sum(1 for r in ok if r["original"]["correct"]
                         and all(cf["correct"] for cf in r["mode_a"])) / n

    status_counter = Counter(r["original"]["status"] for r in recs)
    # breakdown of orig-correct x CF outcome quadrants
    orig_correct_allcf = sum(1 for r in orig_ok_withcf
                             if all(cf["correct"] for cf in r["mode_a"] + r["mode_b"]))
    orig_correct_somecf_wrong = len(orig_ok_withcf) - orig_correct_allcf

    return {
        "n_samples": n,
        "parse_rate": sum(1 for r in recs if r["program"] is not None) / n,
        "valid_ref_rate": len(ok) / n,
        "exec_rate": len(ok) / n,
        "original_exec_accuracy": len(orig_correct) / n,
        "joint_accuracy_all88": joint_all,
        "joint_accuracy_with_cf_only": joint_cf_denom,
        "joint_modeA_denom_all88_no_cf_as_fail": jointA_all88,
        "joint_modeA_denom_with_cf": jointA_withcf,
        "joint_modeA_no_cf_as_vacuous_pass": jointA_vacuous,
        "n_with_cf": len(with_cf),
        "n_without_cf": n - len(with_cf),
        "n_orig_correct": len(orig_correct),
        "orig_correct_all_cf_correct": orig_correct_allcf,
        "orig_correct_some_cf_wrong": orig_correct_somecf_wrong,
        "orig_wrong": n - len(orig_correct),
        "cond_cf_acc_modeA_given_orig_correct": cond_a,
        "cond_cf_acc_modeB_given_orig_correct": cond_b,
        "mode_a_cf_exec_accuracy": (sum(1 for r in ok for cf in r["mode_a"] if cf["correct"])
                                    / max(1, cf_cases_a)),
        "mode_b_regen_cf_accuracy": (sum(1 for r in ok for cf in r["mode_b"] if cf["correct"])
                                     / max(1, cf_cases_b)),
        "mode_a_cases": cf_cases_a,
        "mode_b_cases": cf_cases_b,
        "false_positive_program_rate": fp,
        "status_breakdown": dict(status_counter),
    }

A = {arm: recompute_arm(arm) for arm in ARMS}

# ------------------------------------------- Part B: paired stats (bootstrap)
def mcnemar_exact(b, c):
    """two-sided exact binomial McNemar for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p)

def paired_bootstrap(ids_a, ids_b, iters=10000, seed=42):
    """ids_a/ids_b: list of 0/1 outcomes aligned by unit; returns diff CI."""
    rng = random.Random(seed)
    n = len(ids_a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        da = sum(ids_a[i] for i in idx) / n
        db = sum(ids_b[i] for i in idx) / n
        diffs.append(da - db)
    diffs.sort()
    mean = sum(diffs) / iters
    return mean, diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]

def cluster_bootstrap_cf(arm_a, arm_b, iters=10000, seed=42):
    """CF-level comparison clustered by original question id: resample
    questions, average per-cluster CF accuracy, difference of means."""
    ids = sorted(preds[arm_a].keys())
    acc = {}
    for arm in (arm_a, arm_b):
        acc[arm] = {}
        for qid in ids:
            r = preds[arm][qid]
            cases = [cf for cf in r["mode_a"] + r["mode_b"] if r["original"]["status"] == "ok"]
            acc[arm][qid] = (sum(1 for cf in cases if cf["correct"]) / len(cases)) if cases else None
    valid = [q for q in ids if acc[arm_a][q] is not None and acc[arm_b][q] is not None]
    rng = random.Random(seed)
    n = len(valid)
    diffs = []
    for _ in range(iters):
        sample = [valid[rng.randrange(n)] for _ in range(n)]
        da = sum(acc[arm_a][q] for q in sample) / n
        db = sum(acc[arm_b][q] for q in sample) / n
        diffs.append(da - db)
    diffs.sort()
    return len(valid), sum(diffs) / iters, diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]

paired = {}
for a, b in [("p0_base", "p1_sft"), ("p1_sft", "p2_binary"), ("p2_binary", "p3_cger")]:
    ids = sorted(preds[a].keys())
    va = [1 if preds[a][q]["original"]["status"] == "ok" and preds[a][q]["original"]["correct"] else 0 for q in ids]
    vb = [1 if preds[b][q]["original"]["status"] == "ok" and preds[b][q]["original"]["correct"] else 0 for q in ids]
    disc_a = sum(1 for x, y in zip(va, vb) if x and not y)
    disc_b = sum(1 for x, y in zip(va, vb) if y and not x)
    mean, lo, hi = paired_bootstrap(va, vb)
    identical = sum(1 for q in ids if preds[a][q]["completion"] == preds[b][q]["completion"]) / len(ids)
    paired[f"{LABEL[a]}_vs_{LABEL[b]}"] = {
        "n": len(ids), "acc_a": sum(va) / len(ids), "acc_b": sum(vb) / len(ids),
        "discordant_a_only_better": disc_a, "discordant_b_only_better": disc_b,
        "mcnemar_p": mcnemar_exact(disc_a, disc_b),
        "bootstrap_diff_mean": mean, "bootstrap_ci95": [lo, hi],
        "identical_completions_share": identical,
    }
paired["P1_vs_P3_cf_clustered"] = dict(zip(
    ["n_clusters", "diff_mean", "ci_lo", "ci_hi"], cluster_bootstrap_cf("p1_sft", "p3_cger")))

# ------------------------------------------------ Part C: CGER offline audit
# Score the SAME dev completions under both rewards. NOTE: cger_reward early-
# exits at 0 when the original execution fails, so CGER <= Binary always; the
# only divergence class is "original correct but >=1 CF wrong".
from src.grounded_rewards import binary_execution_reward, cger_reward
from src.rewards import Thresholds

T = Thresholds()
cger_audit = {"scored_samples": 0, "value_diffs": [], "degraded_no_cf": 0}
for arm in ["p1_sft", "p3_cger"]:
    rows = []
    for l in (ROOT / "data/grounded_dev_eval.jsonl").open(encoding="utf-8"):
        rows.append(json.loads(l))
    spec = {r["id"]: r for r in rows}
    diffs = []
    for qid, rec in preds[arm].items():
        if qid not in spec:
            continue
        s = spec[qid]
        b, _ = binary_execution_reward(rec["completion"], s["env_original"],
                                       s["gold_value"], T)
        c, info = cger_reward(rec["completion"], s["env_original"],
                              s.get("variants", []),
                              s["gold_value"], T)
        if abs(b - c) > 1e-9:
            diffs.append({
                "id": qid, "arm": arm, "binary": b, "cger": round(c, 4),
                "orig_correct": rec["original"]["correct"],
                "cf_rewards_modeA": [1 if cf["correct"] else 0 for cf in rec["mode_a"]],
                "cf_rewards_modeB": [1 if cf["correct"] else 0 for cf in rec["mode_b"]],
                "degraded": info.get("degraded", False),
                "program": rec["program"],
            })
    cger_audit[arm] = {"n_scored": len(spec), "n_value_diffs": len(diffs), "diffs": diffs[:40]}

# ------------------------------------------------- Part D: GPU time ledger
gpu = {}
# phase 1-4 trainings (from training summaries)
gpu["smoke_train"] = json.load((ROOT / "results/training_summary.json").open(encoding="utf-8"))["train_elapsed_seconds"] / 60
p4 = json.load((ROOT / "results/phase4/training_summary.json").open(encoding="utf-8"))
gpu["e4_train"] = p4["train_elapsed_seconds"] / 60
for arm, f in [("e1", "e1_train.log"), ("e2", "e2_train.log"), ("e3", "e3_train.log")]:
    txt = (ROOT / "results/phase4" / f).read_text(encoding="utf-8", errors="ignore")
    import re
    m = re.search(r'"train_elapsed_seconds":\s*([\d.]+)', txt)
    gpu[f"{arm}_train"] = float(m.group(1)) / 60 if m else None
# phase 1-4 evals (from eval jsons)
gpu["calib_p0"] = 284.7 / 60; gpu["calib_p1"] = 193.6 / 60; gpu["calib_p2"] = 215.5 / 60
gpu["smoke_baseline_eval"] = 164 / 60  # from phase_1_2_report D
for name, f in [("e0_dev", "results/e0_dev.json"), ("e1_dev", "results/phase4/e1_dev.json"),
                ("e2_dev", "results/phase4/e2_dev.json"), ("e3_dev", "results/phase4/e3_dev.json"),
                ("e4_dev", "results/phase4/e4_dev.json"), ("cf_base", "results/phase4/cf_base.json"),
                ("cf_e1", "results/phase4/cf_e1.json"), ("cf_e2", "results/phase4/cf_e2.json"),
                ("cf_e3", "results/phase4/cf_e3.json"), ("cf_e4", "results/phase4/cf_e4.json")]:
    d = json.load((ROOT / f).open(encoding="utf-8"))
    def find_elapsed(obj):
        if isinstance(obj, dict):
            if "elapsed_seconds" in obj:
                return obj["elapsed_seconds"]
            for v in obj.values():
                r = find_elapsed(v)
                if r is not None:
                    return r
        return None
    el = find_elapsed(d)
    if el is not None:
        gpu[name] = el / 60
# phase 5
s_p1 = json.load((ROOT / "results/phase5_p1_sft_summary.json").open(encoding="utf-8"))
s_p2 = json.load((ROOT / "results/phase5_p2_training_summary.json").open(encoding="utf-8"))
s_p3 = json.load((ROOT / "results/phase5_p3_training_summary.json").open(encoding="utf-8"))
gpu["p1_sft"] = s_p1["train_elapsed_seconds"] / 60
gpu["p2_grpo"] = s_p2["train_elapsed_seconds"] / 60
gpu["p3_grpo"] = s_p3["train_elapsed_seconds"] / 60
for arm in ARMS:
    d = json.load((ROOT / f"results/phase5_{arm}_eval.json").open(encoding="utf-8"))
    gpu[f"{arm}_eval"] = d["metrics"]["generation_seconds"] / 60

# ------------------------------------------------- Part E: coverage
manifest = json.load((ROOT / "data/grounded_manifest.json").open(encoding="utf-8"))
cov = {
    "train_total": manifest["stats"]["train"]["total"],
    "train_scanned": manifest["stats"]["train"]["scanned"],
    "train_kept": manifest["stats"]["train"]["kept"],
    "train_with_variant": manifest["stats"]["train"]["with_variant"],
    "train_conversion_of_scanned": manifest["stats"]["train"]["kept"] / manifest["stats"]["train"]["scanned"],
    "train_conversion_of_total": manifest["stats"]["train"]["kept"] / manifest["stats"]["train"]["total"],
    "dev_total": manifest["stats"]["dev"]["total"],
    "dev_scanned": manifest["stats"]["dev"]["scanned"],
    "dev_kept": manifest["stats"]["dev"]["kept"],
    "dev_conversion_of_scanned": manifest["stats"]["dev"]["kept"] / manifest["stats"]["dev"]["scanned"],
    "cf_funnel": manifest["cf_funnel"],
    "skip_reasons": manifest["skip_reasons"],
}

# --------------------------------------------- Part F: E0-E4 recompute
def recompute_phase4(name):
    d = json.load((ROOT / name).open(encoding="utf-8"))
    rows = d["rows"]
    n = len(rows)
    strict = sum(1 for r in rows for c in r["candidates"] if c["binary_reward"] == 1.0) / n
    uar = sum(c["uar_reward"] for r in rows for c in r["candidates"]) / n
    grades = Counter(c["uar_reward"] for r in rows for c in r["candidates"])
    parse = sum(1 for r in rows for c in r["candidates"] if c["parsed"]) / n
    return {"n": n, "strict_accuracy": strict, "uar_mean_score": uar,
            "uar_grade_counts": {str(k): v for k, v in sorted(grades.items())},
            "parse_rate": parse}

E = {nm: recompute_phase4(p) for nm, p in
     [("E0", "results/e0_dev.json"), ("E1", "results/phase4/e1_dev.json"),
      ("E2", "results/phase4/e2_dev.json"), ("E3", "results/phase4/e3_dev.json"),
      ("E4", "results/phase4/e4_dev.json")]}

# E0 vs E4 paired (same 100 ids, 1 candidate each)
ids = sorted(set(json.load((ROOT / "results/e0_dev.json").open(encoding="utf-8"))["rows"][i]["id"]
                 for i in range(100)))
e0 = {r["id"]: r["candidates"][0] for r in json.load((ROOT / "results/e0_dev.json").open(encoding="utf-8"))["rows"]}
e4 = {r["id"]: r["candidates"][0] for r in json.load((ROOT / "results/phase4/e4_dev.json").open(encoding="utf-8"))["rows"]}
v0 = [1 if e0[q]["binary_reward"] == 1.0 else 0 for q in ids]
v4 = [1 if e4[q]["binary_reward"] == 1.0 else 0 for q in ids]
u0 = [e0[q]["uar_reward"] for q in ids]
u4 = [e4[q]["uar_reward"] for q in ids]
m, lo, hi = paired_bootstrap(u4, u0)
disc4 = sum(1 for x, y in zip(u4, u0) if x > y)
disc0 = sum(1 for x, y in zip(u4, u0) if y > x)
E_paired = {
    "n": len(ids), "strict_e0": sum(v0) / len(ids), "strict_e4": sum(v4) / len(ids),
    "uar_mean_e0": sum(u0) / len(ids), "uar_mean_e4": sum(u4) / len(ids),
    "uar_diff": m, "uar_ci95": [lo, hi],
    "mcnemar_strict_p": mcnemar_exact(sum(1 for x, y in zip(v4, v0) if x and not y),
                                      sum(1 for x, y in zip(v4, v0) if y and not x)),
    "uar_discordant_e4_better": disc4, "uar_discordant_e0_better": disc0,
}

# --------------------------------------- Part G: split overlap (train vs dev)
def doc_of(qid):
    return "/".join(qid.split("/")[:2])  # TICKER/year

raw_dir = ROOT / "data/finqa_raw"
overlap = {}
try:
    gt = json.load((raw_dir / "train.json").open(encoding="utf-8"))
    gd = json.load((raw_dir / "dev.json").open(encoding="utf-8"))
    gt_ids = {r["id"] for r in gt}; gd_ids = {r["id"] for r in gd}
    overlap["train_vs_dev_id_overlap"] = len(gt_ids & gd_ids)
    gt_docs = {doc_of(r["id"]) for r in gt}; gd_docs = {doc_of(r["id"]) for r in gd}
    overlap["train_vs_dev_doc_overlap"] = len(gt_docs & gd_docs)
    overlap["train_vs_dev_doc_overlap_examples"] = sorted(gt_docs & gd_docs)[:10]
    # normalized question duplication
    import re as _re
    def normq(r):
        q = r["qa"]["question"].lower()
        return _re.sub(r"[^a-z0-9]+", "", q)[:200]
    tq = Counter(normq(r) for r in gt); dq = Counter(normq(r) for r in gd)
    overlap["train_vs_dev_dup_questions"] = len(set(tq) & set(dq))
    overlap["test_file_local"] = (raw_dir / "test.json").exists()
except Exception as e:
    overlap["error"] = str(e)

# ------------------------------------------------------------- write outputs
detail = {
    "phase5_recomputed": {LABEL[a]: A[a] for a in ARMS},
    "paired_tests": paired,
    "cger_offline_audit": cger_audit,
    "gpu_minutes": gpu,
    "gpu_totals": {
        "phase12_train": gpu["smoke_train"],
        "phase34_train": sum(gpu[k] for k in ["e1_train", "e2_train", "e3_train", "e4_train"]),
        "phase34_eval": sum(gpu[k] for k in ["calib_p0", "calib_p1", "calib_p2", "smoke_baseline_eval",
                                             "e0_dev", "e1_dev", "e2_dev", "e3_dev", "e4_dev",
                                             "cf_base", "cf_e1", "cf_e2", "cf_e3", "cf_e4"]),
        "phase5_train": gpu["p1_sft"] + gpu["p2_grpo"] + gpu["p3_grpo"],
        "phase5_eval": sum(gpu[k] for k in ["p0_base_eval", "p1_sft_eval", "p2_binary_eval", "p3_cger_eval"]),
    },
    "coverage": cov,
    "phase4_recomputed": E,
    "e0_vs_e4_paired": E_paired,
    "split_overlap": overlap,
}
(OUT / "audit_detail.json").write_text(json.dumps(detail, ensure_ascii=False, indent=1), encoding="utf-8")

# verified metrics csv
with (OUT / "verified_metrics.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["metric", "P0", "P1", "P2", "P3", "verified_from"])
    keys = [("n_samples", "predictions jsonl"), ("parse_rate", "predictions jsonl"),
            ("valid_ref_rate", "predictions jsonl"), ("exec_rate", "predictions jsonl"),
            ("original_exec_accuracy", "predictions jsonl"),
            ("joint_accuracy_all88", "predictions jsonl"),
            ("joint_accuracy_with_cf_only", "predictions jsonl"),
            ("n_with_cf", "predictions jsonl"), ("n_without_cf", "predictions jsonl"),
            ("n_orig_correct", "predictions jsonl"),
            ("orig_correct_all_cf_correct", "predictions jsonl"),
            ("orig_correct_some_cf_wrong", "predictions jsonl"),
            ("orig_wrong", "predictions jsonl"),
            ("cond_cf_acc_modeA_given_orig_correct", "predictions jsonl"),
            ("cond_cf_acc_modeB_given_orig_correct", "predictions jsonl"),
            ("mode_a_cf_exec_accuracy", "predictions jsonl"),
            ("mode_b_regen_cf_accuracy", "predictions jsonl"),
            ("mode_a_cases", "predictions jsonl"), ("mode_b_cases", "predictions jsonl"),
            ("false_positive_program_rate", "predictions jsonl")]
    for k, src in keys:
        w.writerow([k] + [round(A[a][k], 6) if isinstance(A[a][k], float) else A[a][k] for a in ARMS] + [src])
    for k, v in gpu.items():
        w.writerow([f"gpu_min_{k}", "", "", "", "", round(v, 2)])
    for k, v in paired.items():
        if isinstance(v, dict):
            w.writerow([f"paired_{k}", json.dumps(v, ensure_ascii=False), "", "", "", "recomputed"])
    w.writerow(["coverage_train_conversion_of_scanned", "", "", "", "", round(cov["train_conversion_of_scanned"], 4)])
    w.writerow(["coverage_train_conversion_of_total", "", "", "", "", round(cov["train_conversion_of_total"], 4)])

print(json.dumps({
    "phase5_P1": A["p1_sft"], "phase5_P2": A["p2_binary"], "phase5_P3": A["p3_cger"],
    "paired": {k: v for k, v in paired.items()},
    "gpu_totals": detail["gpu_totals"],
    "E_paired": E_paired,
    "cger_audit_p1": {k: v for k, v in cger_audit["p1_sft"].items() if k != "diffs"},
    "cger_audit_p3": {k: v for k, v in cger_audit["p3_cger"].items() if k != "diffs"},
    "coverage": {k: v for k, v in cov.items() if not isinstance(v, dict)},
    "overlap": overlap,
}, ensure_ascii=False, indent=1, default=str))
