from decimal import Decimal

from src.numerical_parser import extract_answer, parse_quantity, normalize_pair


def test_number_forms():
    assert parse_quantity("-1,234.50").value == Decimal("-1234.50")
    assert parse_quantity("(1,234.50)").value == Decimal("-1234.50")
    assert parse_quantity("1.5e6").value == Decimal("1.5e6")
    assert parse_quantity("2 million").value == parse_quantity("0.002 billion").value
    assert parse_quantity("$3 million").kind == "currency"


def test_invalid_numbers_and_tags():
    for text in ("NaN", "Inf", "1,23", "(1.0", "- (2)", "1 million %", "2 apples"):
        assert parse_quantity(text) is None
    for text in ("12%", "<answer>1%</answer><answer>2%</answer>",
                 "<answer>1%</answer><answer>1%</answer>", "<answer>1%</answer><answer>"):
        assert extract_answer(text) is None
    assert extract_answer("Brief work. <answer>12%</answer>") == "12%"


def test_unit_compatibility():
    assert normalize_pair(parse_quantity("0.12"), parse_quantity("12%"), allow_ratio=True) == (Decimal("12.00"), Decimal("12"))
    assert normalize_pair(parse_quantity("12"), parse_quantity("12%"), allow_ratio=True) is None
    assert normalize_pair(parse_quantity("0.12"), parse_quantity("12%"), allow_ratio=False) is None
    assert normalize_pair(parse_quantity("2 million"), parse_quantity("0.002 billion")) is not None
    assert normalize_pair(parse_quantity("$2 million"), parse_quantity("2 million")) is None
