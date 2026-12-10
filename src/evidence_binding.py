"""Evidence binding: stable reference IDs (C1, C2, ...) for FinQA context numbers.

Every numeric token occurrence in the raw context (pre_text, table, post_text)
is assigned a positional reference ID. IDs are assigned in reading order and are
stable across counterfactual mutations (mutations replace values at the same
positions), so the same grounded program executes unchanged in both the original
and the counterfactual environment.

Design rules (Phase 5 spec):
- IDs cover ALL numbers, distractors included; gold supporting facts are never
  distinguished by ID, ordering or markup.
- A program constant binds only if its value occurs in exactly one position.
- Ambiguous or unbindable samples are skipped, with the reason recorded.
"""
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import re

from .numerical_parser import parse_quantity

# matches plain numbers, $x, (x), x%, 1,234.5, 1.5E+2-free plain decimals
_NUM_TOKEN = re.compile(r"-?\$?\(?\d[\d,]*(?:\.\d+)?\)?%?")
_LOCATIONS = (("pre", "pre_text"), ("table", "table"), ("post", "post_text"))


def _scan(text: str) -> list[re.Match]:
    return list(_NUM_TOKEN.finditer(str(text)))


@dataclass
class EvidenceRef:
    ref_id: str          # "C1", "C2", ...
    source: str          # "pre" | "table" | "post"
    position: tuple      # (row, col, match_idx) for table, (line_idx, match_idx) for text
    raw: str             # original token text, e.g. "$1,234"
    value: Decimal | None


@dataclass
class BindingError:
    sample_id: str
    reason: str
    detail: str = ""


class ContextIndex:
    """Positional numeric index over one FinQA raw item."""

    def __init__(self, raw_item: dict):
        self.raw_item = raw_item
        self.refs: list[EvidenceRef] = []
        self._layout: list[tuple[EvidenceRef, re.Match, object]] = []
        n = 0
        for source, key in _LOCATIONS:
            values = raw_item.get(key) or []
            if source == "table":
                for ri, row in enumerate(values):
                    for ci, cell in enumerate(row):
                        for mi, m in enumerate(_scan(cell)):
                            n += 1
                            self._add(source, key, (ri, ci, mi), m)
            else:
                for li, line in enumerate(values):
                    for mi, m in enumerate(_scan(line)):
                        n += 1
                        self._add(source, key, (li, mi), m)

    def _add(self, source, key, position, m: re.Match):
        q = parse_quantity(m.group(0))
        ref = EvidenceRef(f"C{len(self.refs) + 1}", source, position, m.group(0),
                          q.value if q is not None else None)
        self.refs.append(ref)
        self._layout.append((ref, m, key))

    # ---------- binding ----------
    def refs_with_value(self, value: Decimal) -> list[EvidenceRef]:
        """All refs whose parsed value equals `value`. Value-match, not text-match:
        renderings ($120, 120, 120.0) of one number must all bind."""
        out = []
        for r in self.refs:
            if r.value is not None and r.value == value:
                out.append(r)
        return out

    def bind_constant(self, value: Decimal) -> EvidenceRef | None:
        """Bind a program constant. Returns None when the value is absent or
        appears in more than one position (ambiguous)."""
        hits = self.refs_with_value(value)
        if len(hits) == 1:
            return hits[0]
        return None

    # ---------- rendering ----------
    def render_annotated(self) -> str:
        """Render the full context with [Ck] markers after every numeric token.
        All numbers are annotated (candidates and distractors alike)."""
        # apply replacements from the innermost position backwards per text unit
        replacements: dict[tuple, list[tuple[int, int, str]]] = {}
        for ref, m, _key in self._layout:
            replacements.setdefault((ref.source, ref.position[:2]), []).append(
                (m.start(), m.end(), f"{m.group(0)} [{ref.ref_id}]"))
        replaced: dict[tuple, str] = {}

        def _replace(text: str, spans: list[tuple[int, int, str]]) -> str:
            out = text
            for start, end, sub in sorted(spans, key=lambda x: -x[0]):
                out = out[:start] + sub + out[end:]
            return out

        for source, key in _LOCATIONS:
            values = self.raw_item.get(key) or []
            if source == "table":
                for ri, row in enumerate(values):
                    for ci, cell in enumerate(row):
                        spans = replacements.get(("table", (ri, ci)))
                        if spans:
                            replaced[("table", ri, ci)] = _replace(str(cell), spans)
            else:
                for li, line in enumerate(values):
                    spans = replacements.get((source, (li,)))
                    if spans:
                        replaced[(source, li)] = _replace(str(line), spans)

        parts = ["Before table:"]
        parts += [replaced.get(("pre", i), str(x)) for i, x in enumerate(self.raw_item.get("pre_text") or [])]
        parts.append("Table:")
        table = self.raw_item.get("table") or []
        for ri, row in enumerate(table):
            cells = [replaced.get(("table", ri, ci), str(cell)) for ci, cell in enumerate(row)]
            parts.append(" | ".join(cells))
        parts.append("After table:")
        parts += [replaced.get(("post", i), str(x)) for i, x in enumerate(self.raw_item.get("post_text") or [])]
        return "\n".join(parts)

    # ---------- environments ----------
    def environment(self) -> dict[str, Decimal]:
        return {r.ref_id: r.value for r in self.refs if r.value is not None}

    def environment_for(self, mutated_item: dict) -> dict[str, Decimal] | None:
        """Re-scan a mutated copy of the item and align values positionally.
        Returns None if the numeric layout changed (layout must be invariant)."""
        mut = ContextIndex(mutated_item)
        if len(mut.refs) != len(self.refs):
            return None
        env = {}
        for old, new in zip(self.refs, mut.refs):
            if (old.source, old.position) != (new.source, new.position):
                return None
            if new.value is None:
                return None
            env[old.ref_id] = new.value
        return env
