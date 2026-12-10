"""Conservative monetary / percentage parsing; never execute model output."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re

_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)
_ANY_TAG = re.compile(r"</?answer\b", re.I)
_NUMBER = re.compile(
    r"(?P<opening>\()?\s*(?P<sign>[+-])?\s*(?P<currency>\$)?\s*"
    r"(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
    r"(?P<exponent>[eE][+-]?\d+)?\s*(?P<scale>thousand|million|billion)?\s*"
    r"(?P<percent>%|percent)?\s*(?P<closing>\))?",
    re.I,
)
_SCALE = {None: Decimal(1), "thousand": Decimal(1000), "million": Decimal(1000000), "billion": Decimal(1000000000)}


@dataclass(frozen=True)
class Quantity:
    value: Decimal  # canonical percent in percentage points; scaled numbers in base units
    kind: str  # percent, currency, scaled, number
    explicit_scale: bool = False


def parse_quantity(raw: str) -> Quantity | None:
    if not isinstance(raw, str):
        return None
    m = _NUMBER.fullmatch(raw.strip())
    if m is None:
        return None
    if bool(m["opening"]) != bool(m["closing"]):
        return None
    if m["opening"] and m["sign"]:
        return None
    scale = m["scale"].lower() if m["scale"] else None
    if m["percent"] and (scale or m["currency"]):
        return None
    try:
        value = Decimal(m["number"].replace(",", "") + (m["exponent"] or ""))
        value *= _SCALE[scale]
    except (InvalidOperation, OverflowError):
        return None
    if not value.is_finite():
        return None
    if m["opening"] or m["sign"] == "-":
        value = -value
    kind = "percent" if m["percent"] else "currency" if m["currency"] else "scaled" if scale else "number"
    return Quantity(value, kind, scale is not None)


def extract_answer(text: str) -> str | None:
    """Require exactly one complete tag and no other unmatched answer tags."""
    if not isinstance(text, str):
        return None
    matches = _TAG.findall(text)
    if len(matches) != 1 or len(_ANY_TAG.findall(text)) != 2:
        return None
    result = matches[0].strip()
    return result if parse_quantity(result) is not None else None


def normalize_pair(prediction: Quantity, target: Quantity, allow_ratio: bool = False) -> tuple[Decimal, Decimal] | None:
    """Only documented ratio-to-percent conversion; no gold-guided search."""
    if prediction.kind == target.kind:
        return prediction.value, target.value
    if target.kind == "percent" and prediction.kind == "number" and allow_ratio and abs(prediction.value) <= 1:
        return prediction.value * 100, target.value
    # A plain numeric value can specify the full magnitude of an explicit scale.
    if target.kind == "scaled" and prediction.kind == "number" and not prediction.explicit_scale:
        return prediction.value, target.value
    if target.kind == "number" and prediction.kind == "scaled":
        return prediction.value, target.value
    return None
