"""Phase 5: scan official FinQA train/dev for grounded-program conversion feasibility.

CPU-only. For every raw item:
  1. parse + execute gold program with the restricted interpreter;
  2. convert to a grounded program (evidence refs must bind uniquely);
  3. verify the grounded program reproduces the canonical answer (with the
     CONST_100 percent patch when the program computes a raw ratio);
  4. build verified counterfactual variants (CF-R / CF-D) sharing the same
     evidence IDs, and verify the grounded program executes correctly in each
     variant environment against the independently recomputed variant answer.

Outputs (versioned manifest + jsonl) are written to data/. Nothing here touches
test labels; only official train.json and dev.json are read.
"""
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.counterfactual import build_variants
from src.evidence_binding import ContextIndex
from src.finqa_program import execute_program, parse_program
from src.grounded_program import append_percent_patch, convert_to_grounded, execute_grounded
from src.numerical_parser import parse_quantity
from src.rewards import Thresholds

TH = Thresholds()
RAW = ROOT / "data" / "finqa_raw"
OUT = ROOT / "data"
MAX_TRAIN = 512          # grounded train samples to emit
MAX_DEV = 100            # grounded dev samples to emit
EST_CHARS_PER_TOKEN = 3.0  # conservative; server-side tokenizer check still required


def close(a: Decimal, b: Decimal) -> bool:
    if a is None or b is None:
        return False
    if a * b < 0:
        return False
    delta = abs(a - b)
    if abs(b) <= TH.zero_cutoff:
        return delta <= TH.strict_absolute
    return delta / max(abs(b), TH.epsilon) <= TH.strict_relative


def convert_item(item: dict) -> dict | None:
    """Full conversion for one raw item. Returns record dict or None with reason."""
    qa = item.get("qa") or {}
    program = parse_program(qa.get("program"))
    gold_q = parse_quantity(qa.get("answer") or "")
    if program is None:
        return None
    if gold_q is None or gold_q.kind == "number":
        return None
    r = execute_program(program)
    if r.status != "ok" or r.value is None:
        return None

    index = ContextIndex(item)
    grounded, _patched, err = convert_to_grounded(program, index)
    if grounded is None:
        return None
    env = index.environment()
    refs = set(env.keys())

    scale = Decimal(1)
    g = list(grounded)
    res = execute_grounded(g, env)
    if res.status != "ok" or res.value is None:
        return None
    if not close(res.value, gold_q.value):
        if gold_q.kind == "percent" and close(res.value * Decimal(100), gold_q.value):
            scale = Decimal(100)
            g = append_percent_patch(g)
            res = execute_grounded(g, env)
            if res.status != "ok" or not close(res.value, gold_q.value):
                return None
        else:
            return None

    record = {
        "id": item["id"],
        "question": qa.get("question", ""),
        "gold_answer": qa.get("answer", ""),
        "plain_program": qa.get("program"),
        "grounded_program": g,
        "percent_patched": scale != 1,
        "env_original": {k: format(v, "f") for k, v in env.items()},
        "grounded_context": index.render_annotated(),
        "n_evidence_refs": len(index.refs),
        "program_len": len(program),
        "ops": [e.split("(")[0] for e in program],
        "verified_original": True,
        "variants": [],
        "split": None,
    }

    # counterfactual variants sharing the same evidence IDs
    cf_funnel = Counter()
    for vt in ("CF-R", "CF-D", "CF-U"):
        made = build_variants(item, item, vt)
        cf_funnel[f"{vt}_generated"] += len(made)
        if not made:
            cf_funnel[f"{vt}_not_generated"] += 1
        for m in made:
            env_v = index.environment_for(m.get("modified_record"))
            if env_v is None:
                cf_funnel[f"{vt}_layout_mismatch"] += 1
                continue
            vq = parse_quantity(m["new_answer"])
            if vq is None:
                cf_funnel[f"{vt}_unparseable_answer"] += 1
                continue
            # g is the FINAL verified program: its output space already matches the
            # canonical answer (percent patch applied when needed). Variant answers
            # are formatted in the same canonical space, so compare directly.
            target = vq.value
            res_v = execute_grounded(g, {k: v for k, v in env_v.items()})
            if res_v.status != "ok" or res_v.value is None or not close(res_v.value, target):
                cf_funnel[f"{vt}_exec_mismatch"] += 1
                continue
            cf_funnel[f"{vt}_verified"] += 1
            record["variants"].append({
                "variant_type": vt,
                "variant_id": m["variant_id"],
                "new_answer": m["new_answer"],
                "target_value": format(target, "f"),
                "env": {k: format(v, "f") for k, v in env_v.items()},
                "grounded_context": ContextIndex(m["modified_record"]).render_annotated(),
                # keep original IDs: environment_for verified positional alignment
                "changed": m["changed"],
            })
    record["cf_funnel"] = dict(cf_funnel)
    return record, cf_funnel


def main() -> None:
    stats: dict[str, Counter] = {"train": Counter(), "dev": Counter()}
    kept = {"train": [], "dev": []}
    skip_reasons: dict[str, Counter] = {"train": Counter(), "dev": Counter()}
    cf_funnel_total: Counter = Counter()
    op_counter: Counter = Counter()
    len_counter: Counter = Counter()

    for split, fname, cap in (("train", "train.json", MAX_TRAIN), ("dev", "dev.json", MAX_DEV)):
        items = json.loads((RAW / fname).read_text(encoding="utf-8"))
        stats[split]["total"] = len(items)
        for item in items:
            stats[split]["scanned"] += 1
            if len(kept[split]) >= cap:
                stats[split]["scanned"] -= 1  # cap stop: not actually converted
                break
            out = convert_item(item)
            if out is None:
                # record coarse skip bucket for the funnel
                qa = item.get("qa") or {}
                program = parse_program(qa.get("program"))
                gold_q = parse_quantity(qa.get("answer") or "")
                if gold_q is None or gold_q.kind == "number":
                    skip_reasons[split]["nonnumeric_or_bare_answer"] += 1
                elif program is None:
                    skip_reasons[split]["unparseable_program"] += 1
                else:
                    r = execute_program(program)
                    if r.status != "ok":
                        skip_reasons[split]["program_not_executable"] += 1
                    else:
                        skip_reasons[split]["binding_or_verification_failed"] += 1
                continue
            rec, funnel = out
            rec["split"] = split
            with_variants = [v for v in rec["variants"] if v["variant_type"] in ("CF-R", "CF-D")]
            rec["has_cf_variant"] = bool(with_variants)
            rec["variants_cf_r_d"] = with_variants
            rec["variants_cf_u"] = [v for v in rec["variants"] if v["variant_type"] == "CF-U"]
            kept[split].append(rec)
            cf_funnel_total.update(funnel)
            stats[split]["kept"] += 1
            stats[split]["with_variant"] += 1 if with_variants else 0
            op_counter.update(rec["ops"])
            len_counter[rec["program_len"]] += 1

    manifest = {
        "version": "phase5-grounded-v1",
        "source_revision": "0f16e2867befa6840783e58be38c9efb9229d742",
        "caps": {"train": MAX_TRAIN, "dev": MAX_DEV},
        "stats": {k: dict(v) for k, v in stats.items()},
        "skip_reasons": {k: dict(v) for k, v in skip_reasons.items()},
        "op_distribution": dict(op_counter),
        "program_length_distribution": dict(sorted(len_counter.items())),
        "cf_funnel": dict(cf_funnel_total),
        "token_check": "pending_server_tokenizer (char estimate chars/token=3.0)",
        "notes": [
            "IDs are positional; identical across original and variant contexts.",
            "CF variants cross-checked against independently recomputed answers.",
            "No test labels accessed anywhere in this scan.",
        ],
        "train_ids": [r["id"] for r in kept["train"]],
        "dev_ids": [r["id"] for r in kept["dev"]],
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "grounded_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    for split, fname in (("train", "grounded_train.jsonl"), ("dev", "grounded_dev.jsonl")):
        with (OUT / fname).open("w", encoding="utf-8") as f:
            for rec in kept[split]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(json.dumps({k: dict(v) for k, v in stats.items()}, indent=1))
    print("skip reasons:", {k: dict(v) for k, v in skip_reasons.items()})
    print("cf funnel:", dict(cf_funnel_total))
    print("top ops:", op_counter.most_common(10))
    print("train kept:", len(kept["train"]), "dev kept:", len(kept["dev"]))


if __name__ == "__main__":
    main()
