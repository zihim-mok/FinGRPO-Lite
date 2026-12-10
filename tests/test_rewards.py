from decimal import Decimal
import pytest

from src.rewards import Thresholds, score


def answer(x):
    return f"<answer>{x}</answer>"


@pytest.mark.parametrize("prediction,expected", [("10%", 1.0), ("0.1", 1.0),
    ("10.05%", 0.5), ("11%", 0.2), ("12.1%", 0.0), ("100%", 0.0), ("-10%", 0.0)])
def test_percent_grades(prediction, expected):
    assert score(answer(prediction), "10%", "uar", allow_ratio=True) == expected
    assert score(answer(prediction), "10%", "binary", allow_ratio=True) == (1.0 if expected == 1.0 else 0.0)


def test_zero_and_near_zero():
    assert score(answer("0.0001%"), "0%", "uar") == 1.0
    assert score(answer("0.0005%"), "0%", "uar") == 0.5
    assert score(answer("0.01%"), "0%", "uar") == 0.2
    assert score(answer("0%"), "0.0000001%", "uar") == 1.0


def test_boundary_and_gaming():
    t = Thresholds(strict_relative=Decimal("0.001"))
    assert score(answer("100.1%"), "100%", "uar", thresholds=t) == 1.0
    assert score(answer("101%"), "100%", "uar") == 0.5
    assert score(answer("120%"), "100%", "uar") == 0.2
    assert score("<answer>100%</answer><answer>100%</answer>", "100%", "uar") == 0.0
    assert score("100% in prose", "100%", "uar") == 0.0
    assert score(answer("NaN"), "100%", "uar") == 0.0
    assert score(answer("1 billion"), "100%", "uar") == 0.0
