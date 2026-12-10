"""Binary and unit-aware graded RLVR rewards sharing one strict criterion."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

from .numerical_parser import extract_answer, normalize_pair, parse_quantity


@dataclass(frozen=True)
class Thresholds:
    epsilon: Decimal = Decimal("0.000001")
    zero_cutoff: Decimal = Decimal("0.000001")
    strict_relative: Decimal = Decimal("0.001")
    partial_relative: Decimal = Decimal("0.01")
    loose_relative: Decimal = Decimal("0.2")
    strict_absolute: Decimal = Decimal("0.0001")
    partial_absolute: Decimal = Decimal("0.001")
    loose_absolute: Decimal = Decimal("0.02")

    @classmethod
    def from_dict(cls, config: dict) -> "Thresholds":
        return cls(**{key: Decimal(str(value)) for key, value in config.items()})


def score(text: str, gold: str, mode: str, *, allow_ratio: bool = False, thresholds: Thresholds | None = None,
          negatives: list[str] | None = None, match_tolerance: Decimal = Decimal("0.01")) -> float:
    if mode not in {"binary", "uar", "fcar"}:
        raise ValueError(f"Unknown reward mode: {mode}")
    t = thresholds or Thresholds()
    extracted = extract_answer(text)
    pred = parse_quantity(extracted) if extracted is not None else None
    target = parse_quantity(gold)
    if pred is None or target is None:
        return 0.0
    normalized = normalize_pair(pred, target, allow_ratio=allow_ratio)
    if normalized is None:
        return 0.0
    a, b = normalized
    if a * b < 0:
        return 0.0
    delta = abs(a - b)
    if abs(b) <= t.zero_cutoff:
        strict = delta <= t.strict_absolute
        partial = delta <= t.partial_absolute
        loose = delta <= t.loose_absolute
    else:
        error = delta / max(abs(b), t.epsilon)
        strict = error <= t.strict_relative
        partial = error <= t.partial_relative
        loose = error <= t.loose_relative
    if strict:
        return 1.0
    if mode == "binary":
        return 0.0
    if mode == "fcar":
        # known financial-error result: cancel partial credit, emit 0
        if negatives:
            for neg in negatives:
                neg_q = parse_quantity(neg)
                if neg_q is None:
                    continue
                neg_norm = normalize_pair(pred, neg_q, allow_ratio=allow_ratio)
                if neg_norm is None:
                    continue
                x, y = neg_norm
                if x * y < 0:
                    continue
                d = abs(x - y)
                if abs(y) <= t.zero_cutoff:
                    matched = d <= t.strict_absolute
                else:
                    matched = d / max(abs(y), t.epsilon) <= match_tolerance
                if matched:
                    return 0.0
        return 0.5 if partial else 0.2 if loose else 0.0
    return 0.5 if partial else 0.2 if loose else 0.0


def distribution(values: list[float]) -> dict[str, int]:
    counted = Counter(str(x) for x in values)
    return {str(x): counted.get(str(x), 0) for x in (0.0, 0.2, 0.5, 1.0)}


def reward_fn(mode: str, thresholds: Thresholds, negatives_map: dict | None = None,
              match_tolerance: Decimal = Decimal("0.01")):
    """TRL forwards dataset columns other than prompt as keyword lists."""
    import json as _json

    def reward(completions, answer, allow_ratio, id=None, negatives_json=None, **kwargs):
        out = []
        for i, (c, a, r) in enumerate(zip(completions, answer, allow_ratio, strict=True)):
            negs = None
            if mode == "fcar":
                if negatives_json is not None:
                    try:
                        negs = _json.loads(negatives_json[i]) if negatives_json[i] else None
                    except (ValueError, TypeError):
                        negs = None
                elif negatives_map is not None and id is not None:
                    negs = negatives_map.get(id[i])
            out.append(score(c if isinstance(c, str) else c[0]["content"], a, mode,
                             allow_ratio=r, thresholds=thresholds,
                             negatives=negs, match_tolerance=match_tolerance))
        return out
    return reward
