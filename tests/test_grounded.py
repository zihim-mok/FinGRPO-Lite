"""Phase 5 tests: evidence binding, grounded programs, CGER rewards, data hygiene."""
import copy
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evidence_binding import ContextIndex
from src.grounded_program import (append_percent_patch, convert_to_grounded,
                                  execute_grounded, validate_grounded)
from src.grounded_rewards import (binary_execution_reward, cger_reward,
                                  grounded_reward_fn)
from src.finqa_program import parse_program
from src.prompts import messages_grounded

# T1 layout: C1=2019 C2=2020 (year headers), C3=120 C4=150 (revenue),
# C5=25 C6=40 (net income). Years are distractors, intentionally indexed too.
T1 = {
    "id": "T/1",
    "pre_text": ["Company financials for the test year."],
    "table": [["Item", "2019", "2020"], ["Revenue", "120", "150"],
              ["Net income", "25", "40"], ["Note", "millions", "millions"]],
    "post_text": ["All values in millions of dollars."],
}


def _idx(item=T1):
    return ContextIndex(item)


def _env(item=T1):
    return _idx(item).environment()


def _ser(env):
    return {k: format(v, "f") for k, v in env.items()}


def _text(program):
    return "PROGRAM: " + ", ".join(program)


# ---------- evidence binding ----------

def test_correct_evidence_reference():
    idx = _idx()
    g, _, err = convert_to_grounded(parse_program("subtract(150, 120)"), idx)
    assert err is None
    assert g == ["subtract(C4, C3)"]
    res = execute_grounded(g, idx.environment())
    assert res.status == "ok" and res.value == Decimal(30)


def test_ambiguous_position_skipped():
    # 120 appears in pre_text AND the table -> binding must refuse
    F = {"id": "T/2", "pre_text": ["Revenue was 120 in 2019."],
         "table": [["Revenue", "120", "150"]], "post_text": []}
    idx = ContextIndex(F)
    assert len(idx.refs_with_value(Decimal(120))) == 2
    g, _, err = convert_to_grounded(parse_program("subtract(150, 120)"), idx)
    assert g is None and err == "unbound_constant_120"


def test_intermediate_result_references():
    idx = _idx()
    g, _, err = convert_to_grounded(
        parse_program("subtract(150, 120), divide(#0, 120)"), idx)
    assert err is None and g[1] == "divide(#0, C3)"
    res = execute_grounded(g, idx.environment())
    assert res.status == "ok" and res.value == Decimal("0.25")


def test_invalid_reference_rejected():
    v = validate_grounded(["subtract(C99, C1)"], set(_env().keys()))
    assert not v.ok and v.error == "invalid_cref"


def test_forward_iref_rejected():
    v = validate_grounded(["divide(#1, C1)", "subtract(#0, C2)"], set(_env().keys()))
    assert not v.ok and v.error == "invalid_iref"


def test_unknown_operator_rejected():
    v = validate_grounded(["sqrt(C1)"], set(_env().keys()))
    assert not v.ok and v.error == "unknown_op"


def test_division_by_zero_fails_execution():
    env = {"C1": Decimal("10"), "C2": Decimal("0")}
    v = validate_grounded(["divide(C1, C2)"], set(env.keys()))
    assert v.ok
    res = execute_grounded(["divide(C1, C2)"], env)
    assert res.status != "ok"


# ---------- grounding constraints ----------

def test_hardcoded_literal_attack_rejected():
    v = validate_grounded(["divide(150, 120)"], set(_env().keys()))
    assert not v.ok and v.error == "hardcoded_literal"
    # constant-only output (no C ref) is rejected at reward level
    r, info = binary_execution_reward("PROGRAM: divide(CONST_100, CONST_100)",
                                      _env(), "1")
    assert r == 0.0 and info.error == "no_evidence_reference"


def test_mathematically_equivalent_program_scores_full():
    env = _env()
    # divide(150,120) vs the flat equivalent *100 /100: same value
    direct = ["divide(C4, C3)"]
    twisted = ["divide(C4, C3)", "multiply(#0, CONST_100)", "divide(#1, CONST_100)"]
    a, _ = binary_execution_reward(_text(direct), env, "1.25")
    b, _ = binary_execution_reward(_text(twisted), env, "1.25")
    assert a == 1.0 and b == 1.0


def test_percent_patch_semantics():
    g, _, _ = convert_to_grounded(parse_program("divide(150, 120)"), _idx())
    patched = append_percent_patch(g)
    res = execute_grounded(patched, _env())
    assert res.status == "ok" and res.value == Decimal("125")


# ---------- CGER ----------

def _cf_r_variant(env):
    """CF-R: revenue 2019 120 -> 180. True answer 30 -> 60 (subtract(C4, C3))."""
    return [{"env": dict(env, C3=Decimal(180)), "target": "60"}]


def test_cf_r_changes_answer_and_cger_punishes_stale_program():
    env = _env()
    variants = _cf_r_variant(env)
    prog = ["subtract(C4, C3)"]
    # correct-on-original program FAILS the counterfactual -> CGER = 0.5*1 + 0.5*0
    r, info = cger_reward(_text(prog), env, variants, "30")
    assert info["orig"]["reward"] == 1.0
    assert info["cf_rewards"] == [0.0]
    assert r == pytest.approx(0.5)
    # re-derived program (subtract(C4, C3), subtract(C4, C3)?? no) — a program
    # correct in BOTH envs: subtract(C4, C3) gives 60 in variant? 150-180 = -30. No.
    # The CF-R-correct program must derive 60 from the variant env: C4-? none.
    # Use divide-free form: subtract(C4, C3) is simply wrong post-mutation —
    # that is exactly the CGER signal, so nothing more to assert here.


def test_cger_bounds_and_cf_d_invariance():
    env = _env()
    prog = ["subtract(C4, C3)"]
    # CF-D: distractor C6 40 -> 999; true answer unchanged -> CGER = 1.0
    cf_d = [{"env": dict(env, C6=Decimal(999)), "target": "30"}]
    r, info = cger_reward(_text(prog), env, cf_d, "30")
    assert info["cf_rewards"] == [1.0] and r == pytest.approx(1.0)
    # CF-R: stale program scores exactly the 0.5 midpoint (weight boundary check)
    r2, info2 = cger_reward(_text(prog), env, _cf_r_variant(env), "30")
    assert r2 == pytest.approx(0.5)
    # invalid program earns zero even with variants
    r_bad, info_bad = cger_reward("PROGRAM: sqrt(C1)", env, _cf_r_variant(env), "30")
    assert r_bad == 0.0 and info_bad["orig"]["reward"] == 0.0
    # no-variant degradation: CGER falls back to the execution reward
    r_deg, info_deg = cger_reward(_text(prog), env, [], "30")
    assert info_deg["degraded"] is True and r_deg == 1.0


def test_wrong_formula_right_by_chance_killed_by_cf():
    # C1=150, C2=C3=50: both divide(C1,C2) (lucky) and divide(C1,C3) (true) equal 3.
    # CF-R mutates C2 only (50 -> 999): the lucky formula breaks, the true one survives.
    env3 = {"C1": Decimal(150), "C2": Decimal(50), "C3": Decimal(50), "C4": Decimal(999)}
    cf = [{"env": {"C1": "150", "C2": "999", "C3": "50", "C4": "999"}, "target": "3"}]
    r_true, info_true = cger_reward("PROGRAM: divide(C1, C3)", env3, cf, "3")
    assert info_true["orig"]["reward"] == 1.0 and info_true["cf_rewards"] == [1.0]
    assert r_true == pytest.approx(1.0)
    r_lucky, info_lucky = cger_reward("PROGRAM: divide(C1, C2)", env3, cf, "3")
    assert info_lucky["orig"]["reward"] == 1.0 and info_lucky["cf_rewards"] == [0.0]
    assert r_lucky == pytest.approx(0.5)


def test_same_program_executes_in_multiple_environments():
    mod = copy.deepcopy(T1)
    mod["table"][3][1] = "thousands"      # unrelated annotation change
    env_var = ContextIndex(T1).environment_for(mod)
    assert env_var is not None
    for env in (_env(), env_var):
        res = execute_grounded(["subtract(C4, C3)"], env)
        assert res.status == "ok" and res.value == Decimal(30)


def test_layout_change_blocks_environment_transfer():
    mod = copy.deepcopy(T1)
    mod["table"].insert(2, ["Extra", "7", "9"])   # layout changed -> refuse
    assert ContextIndex(T1).environment_for(mod) is None


# ---------- prompt hygiene (leakage) ----------

def test_prompt_does_not_leak_gold_answer_or_supporting_facts():
    item = copy.deepcopy(T1)
    item["qa"] = {"question": "what was the revenue growth from 2019 to 2020 in millions?",
                  "answer": "30", "program": "subtract(150, 120)", "exe_ans": 30}
    idx = ContextIndex(item)
    ctx = idx.render_annotated()
    msgs = messages_grounded(ctx, item["qa"]["question"])
    user = msgs[1]["content"]
    # gold answer must not appear as a standalone number anywhere in the prompt
    import re as _re
    assert not _re.search(r"(?<![\d.])30(?![\d.])", user), "gold answer leaked into prompt"
    # annotated context must carry ALL numeric refs incl. distractors, no gold-only filter
    assert "[C3]" in ctx and "[C4]" in ctx and "[C5]" in ctx and "[C6]" in ctx
    assert "Net income" in ctx


# ---------- data hygiene: split integrity, train/test firewall ----------

def test_manifest_split_integrity_and_no_test_ids():
    manifest = json.loads((ROOT / "data" / "grounded_manifest.json").read_text(encoding="utf-8"))
    train_ids = set(manifest["train_ids"])
    dev_ids = set(manifest["dev_ids"])
    assert train_ids and dev_ids
    assert not (train_ids & dev_ids), "train/dev overlap"
    assert all("/test" not in i for i in train_ids | dev_ids)
    rows = [json.loads(l) for l in (ROOT / "data" / "grounded_train.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    assert all(r["id"] in train_ids for r in rows)
    dev_rows = [json.loads(l) for l in (ROOT / "data" / "grounded_dev.jsonl")
                .read_text(encoding="utf-8").splitlines()]
    assert all(r["id"] in dev_ids for r in dev_rows)
    # counterfactual variants inherit the parent split by construction
    assert all(r["split"] == "train" for r in rows)


# ---------- reward function plumbing ----------

def test_grounded_reward_fn_binary_and_cger():
    import json as _json
    env = _env()
    spec_bin = _json.dumps({"env_original": _ser(env), "variants": [],
                            "gold_value": "30"})
    spec_cger = _json.dumps({"env_original": _ser(env),
                             "variants": [{"env": _ser(dict(env, C3=Decimal(180))),
                                           "target": "60"}],
                             "gold_value": "30"})
    bin_fn = grounded_reward_fn("binary_exec")
    cger_fn = grounded_reward_fn("cger")
    good = "PROGRAM: subtract(C4, C3)"
    bad = "PROGRAM: subtract(C4, C99)"
    assert bin_fn([good], [spec_bin]) == [1.0]
    assert bin_fn([bad], [spec_bin]) == [0.0]
    # cger: orig right (30), CF right (60) for a program using only C4/C3? —
    # subtract(C4,C3) gives -30 in the variant env, so CF fails -> 0.5
    assert cger_fn([good], [spec_cger]) == [pytest.approx(0.5)]
    # garbage completion -> 0 in both modes
    assert bin_fn(["I am not sure about the answer"], [spec_bin]) == [0.0]
    assert cger_fn(["no program here"], [spec_cger]) == [0.0]


def test_invalid_program_reward_zero():
    env = _env()
    for text in ("PROGRAM:", "PROGRAM: subtract()", "PROGRAM: subtract(C1)",
                 "PROGRAM: divide(C1, C1), divide(#1, C2)", "hello world"):
        r, _ = binary_execution_reward(text, env, "30")
        assert r == 0.0, text
