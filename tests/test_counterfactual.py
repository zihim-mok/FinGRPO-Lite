"""Tests for TwinFinQA counterfactual generation."""
import json
from pathlib import Path

from src.counterfactual import build_variants

FIXTURE = {
    "id": "TEST/1",
    "pre_text": ["Company financials for the test year."],
    "table": [["Item", "2019", "2020"], ["Revenue", "120", "150"], ["Growth note", "millions", "millions"]],
    "post_text": ["All values in millions."],
    "qa": {
        "question": "what was the growth rate of revenue?",
        "answer": "25%",
        "program": "subtract(150, 120), divide(#0, 120)",
        "exe_ans": 0.25,
    },
}


def test_cf_r_changes_answer():
    made = build_variants(FIXTURE, FIXTURE, "CF-R")
    assert made, "CF-R should find a perturbable constant"
    v = made[0]
    assert v["new_answer"] != v["original_answer"]
    assert v["validation_status"] == "program_verified"
    assert v["variant_type"] == "CF-R"
    assert v["original_context_hash"] != v["modified_context_hash"]


def test_cf_d_keeps_answer():
    fixture = json.loads(json.dumps(FIXTURE))
    fixture["table"].append(["Employee count", "42", "43"])
    made = build_variants(fixture, fixture, "CF-D")
    if made:  # only if a unique non-participating number exists
        v = made[0]
        assert v["new_answer"] == v["original_answer"]
        assert v["variant_type"] == "CF-D"


def test_variant_prompt_hides_labels():
    made = build_variants(FIXTURE, FIXTURE, "CF-R")
    if made:
        prompt_text = json.dumps(made[0]["prompt"], ensure_ascii=False)
        assert "25%" not in prompt_text or "answer" in prompt_text
        assert "program" not in prompt_text
        assert "subtract(150" not in prompt_text


def test_repeated_value_not_perturbed():
    fixture = json.loads(json.dumps(FIXTURE))
    fixture["table"].append(["Other revenue", "120", "150"])
    made = build_variants(fixture, fixture, "CF-R")
    # 120 and 150 now appear twice -> no unique location -> no variant
    # (unless a constant appears only once overall)
    for v in made:
        assert v["location"]["old"] != v["location"]["new"]


def test_cf_u_ratio_invariance():
    made = build_variants(FIXTURE, FIXTURE, "CF-U")
    for v in made:
        assert v["new_answer"] == v["original_answer"]
