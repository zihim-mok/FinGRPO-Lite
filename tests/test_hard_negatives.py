"""Tests for hard-negative generation."""
from decimal import Decimal

from src.hard_negatives import generate_hard_negatives
from src.rewards import Thresholds

TH = Thresholds()


def test_growth_rate_sample():
    rec = {"id": "X", "answer": "25%", "program": ["subtract(150, 120)", "divide(#0, 120)"]}
    negs = generate_hard_negatives(rec, TH)
    types = {n["mutation_type"] for n in negs}
    assert "M2" in types  # invert divide gives 120/30 = 4 -> 400%
    values = {Decimal(n["negative_answer"].rstrip("%")) for n in negs}
    assert all(v != Decimal("25") for v in values)
    # all negatives carry the percent unit marker
    assert all(n["negative_answer"].endswith("%") for n in negs)
    assert all(n["canonical_unit"] == "percent" for n in negs)


def test_negative_not_within_strict_tolerance():
    rec = {"id": "X", "answer": "25%", "program": ["subtract(150, 120)", "divide(#0, 120)"]}
    negs = generate_hard_negatives(rec, TH)
    for n in negs:
        v = Decimal(n["negative_answer"].rstrip("%"))
        assert abs(v - Decimal("25")) / Decimal("25") > Decimal("0.001")


def test_unsupported_program_yields_nothing():
    rec = {"id": "X", "answer": "5%", "program": ["table_average(table_col(0, 2))"]}
    assert generate_hard_negatives(rec, TH) == []


def test_division_by_zero_yield_nothing():
    rec = {"id": "X", "answer": "10%", "program": ["divide(5, 0)"]}
    assert generate_hard_negatives(rec, TH) == []


def test_program_gold_mismatch_yield_nothing():
    rec = {"id": "X", "answer": "99%", "program": ["subtract(150, 120)", "divide(#0, 120)"]}
    assert generate_hard_negatives(rec, TH) == []


def test_m5_percent_ratio_slip():
    rec = {"id": "X", "answer": "25%", "program": ["subtract(150, 120)", "divide(#0, 120)"]}
    negs = generate_hard_negatives(rec, TH)
    m5 = [n for n in negs if n["mutation_type"] == "M5"]
    assert m5 and m5[0]["negative_answer"] == "0.25%"


def test_duplicate_negatives_filtered():
    rec = {"id": "X", "answer": "100%", "program": ["add(50, 50)", "divide(#0, 100)"]}
    negs = generate_hard_negatives(rec, TH)
    vals = [n["negative_answer"] for n in negs]
    assert len(vals) == len(set(vals))


def test_no_percent_answer_collision():
    # M2 of 120/150 = 0.8 -> 80% vs gold 25%: distinct; ensure no mutant equals 25%
    rec = {"id": "X", "answer": "25%", "program": ["subtract(150, 120)", "divide(#0, 120)"]}
    negs = generate_hard_negatives(rec, TH)
    assert all(Decimal(n["negative_answer"].rstrip("%")) != Decimal("25") for n in negs)
