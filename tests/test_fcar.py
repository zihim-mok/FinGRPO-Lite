"""Tests for FCAR reward behavior."""
from src.rewards import Thresholds, score

TH = Thresholds()


def _fmt(text):
    return f"reasoning <answer>{text}</answer>"


def test_strict_correct_priority_over_negatives():
    negs = ["-5.2%"]
    assert score(_fmt("8%"), "8%", "fcar", allow_ratio=True, thresholds=TH, negatives=negs) == 1.0


def test_hard_negative_match_cancels_partial():
    # gold 8%; mutant M1 (sign flip) = -5.2%? use a synthetic negative near a plausible wrong answer
    negs = ["7%"]
    # prediction 7% is not strict-correct but matches the negative -> FCAR 0, UAR would be 1.0? no: 7% vs 8% = 12.5% rel error -> 0.2 loose... use closer: 8.05% (0.625% rel) -> UAR 0.5
    negs = ["8.05%"]
    uar = score(_fmt("8.05%"), "8%", "uar", allow_ratio=True, thresholds=TH)
    fcar = score(_fmt("8.05%"), "8%", "fcar", allow_ratio=True, thresholds=TH, negatives=negs)
    assert uar == 0.5
    assert fcar == 0.0


def test_fcar_degrades_to_uar_without_negatives():
    t = _fmt("8.05%")
    assert score(t, "8%", "fcar", allow_ratio=True, thresholds=TH) == \
        score(t, "8%", "uar", allow_ratio=True, thresholds=TH)


def test_fcar_far_from_negative_keeps_grading():
    negs = ["7%"]
    t = _fmt("12%")
    assert score(t, "8%", "fcar", allow_ratio=True, thresholds=TH, negatives=negs) == \
        score(t, "8%", "uar", allow_ratio=True, thresholds=TH)


def test_fcar_unparseable_zero():
    assert score("no tag here", "8%", "fcar", allow_ratio=True, thresholds=TH, negatives=["7%"]) == 0.0


def test_sign_error_negative_matched():
    negs = ["48%"]  # 20% rel error from gold 60%: UAR loose band, FCAR must cancel
    fcar = score(_fmt("48%"), "60%", "fcar", allow_ratio=False, thresholds=TH, negatives=negs)
    uar = score(_fmt("48%"), "60%", "uar", allow_ratio=False, thresholds=TH)
    assert uar == 0.2
    assert fcar == 0.0


def test_binary_mode_unaffected():
    assert score(_fmt("8.05%"), "8%", "binary", allow_ratio=True, thresholds=TH) == 0.0


def test_ratio_prediction_percent_target():
    negs = ["0.53%"]
    t = _fmt("0.0538")
    # 0.0538 ratio -> 5.38%; negative 0.53% -> pred*100=5.38 vs 0.53: 10x off, no match
    v = score(t, "5.38%", "fcar", allow_ratio=True, thresholds=TH, negatives=negs)
    assert v == 1.0
