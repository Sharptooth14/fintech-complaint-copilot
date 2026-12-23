"""PII patterns shared by the redactor and the `before_model` guard.

Kinds and placeholders: SSN, CARD (Luhn-checked), ROUTING (ABA checksum), ACCOUNT (8-17 digits
near "account"/"acct"), PHONE (US formats), EMAIL, ADDRESS (house number + street suffix).

Design rules:
- Digit runs glued to a letter or a dash on the left are never PII, so `CUST-901001` and
  `TXN-1234567890` never match. Dollar amounts never match (too short, or broken by `.`/`,`).
- CFPB masks such as `XXXX` and `XX/XX/XXXX` contain no digits and are left alone.
- The same value (after normalisation) always gets the same placeholder within one map.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

PLACEHOLDER_RE = re.compile(r"<(SSN|CARD|ROUTING|ACCOUNT|PHONE|EMAIL|ADDRESS)_\d+>")

# A digit run must not continue a word or an id (`TXN-...`, `CUST-...`, `doc:0123456789`,
# URL paths, `v2`), nor a decimal.
_L = r"(?<![\w\-.$:/])"
_R = r"(?![\w\-]|\.\d)"

_SSN = re.compile(_L + r"(\d{3}-\d{2}-\d{4})" + _R)
_CARD = re.compile(_L + r"(\d(?:[ \-]?\d){12,18})" + _R)
_ROUTING = re.compile(_L + r"(\d{9})" + _R)
_ACCOUNT = re.compile(
    r"(?i)\b(?:account|acct)\b(?:\s*(?:number|no\.?|num|#))?[\s:#.\-]{0,4}?(?:is\s+|ending\s+in\s+)?"
    r"(\d(?:[ \-]?\d){7,16})" + _R
)
_PHONE = re.compile(
    _L + r"((?:\+?1[ .\-]?)?(?:\(\d{3}\)\s?|\d{3}[ .\-])\d{3}[ .\-]\d{4}|\d{10})" + _R
)
_EMAIL = re.compile(r"(?i)\b([a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,})\b")
_STREET_SUFFIX = (
    r"street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|way|place|pl|"
    r"terrace|ter|circle|cir|parkway|pkwy|highway|hwy|square|sq|trail|trl"
)
_ADDRESS = re.compile(
    r"\b(\d{1,6}\s+(?:[NSEW]\.?\s+)?(?:[A-Z][a-zA-Z]+\s+){1,3}(?i:" + _STREET_SUFFIX + r")\b\.?"
    r"(?:,?\s+(?i:apt|apartment|unit|suite|ste)\.?\s*#?\s*\w+)?)"
)


# Public institutional numbers that appear in the policy corpus (CFPB phone in Reg E), as
# national digits: drafts quote it as 1-855-411-2372, (855) 411-2372 or 855-411-2372.
PUBLIC_NUMBERS = frozenset({"8554112372"})


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _national(digits: str) -> str:
    """US numbers without the +1 country code, so every written form compares equal."""
    return digits[1:] if len(digits) == 11 and digits.startswith("1") else digits


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in _digits(number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def aba_ok(number: str) -> bool:
    d = [int(c) for c in _digits(number)]
    if len(d) != 9 or (d[0] == 0 and d[1] == 0):
        return False
    checksum = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])
    return checksum % 10 == 0


@dataclass(frozen=True)
class PiiMatch:
    kind: str
    start: int
    end: int
    value: str


# Priority order: when two matches overlap, the earlier kind wins.
_RULES: tuple[tuple[str, re.Pattern[str], Callable[[str], bool]], ...] = (
    ("EMAIL", _EMAIL, lambda v: True),
    ("SSN", _SSN, lambda v: True),
    ("CARD", _CARD, luhn_ok),
    ("ACCOUNT", _ACCOUNT, lambda v: 8 <= len(_digits(v)) <= 17),
    ("ROUTING", _ROUTING, aba_ok),
    ("PHONE", _PHONE, lambda v: len(_digits(v)) in (10, 11)),
    ("ADDRESS", _ADDRESS, lambda v: True),
)


def _candidates(text: str) -> Iterator[PiiMatch]:
    for kind, pattern, check in _RULES:
        for m in pattern.finditer(text):
            value = m.group(1)
            if check(value) and _national(_digits(value)) not in PUBLIC_NUMBERS:
                yield PiiMatch(kind, m.start(1), m.end(1), value)


def find_pii(text: str) -> list[PiiMatch]:
    """Non-overlapping PII matches in text order (higher-priority kinds win overlaps)."""
    chosen: list[PiiMatch] = []
    for cand in _candidates(text):
        if all(cand.end <= c.start or cand.start >= c.end for c in chosen):
            chosen.append(cand)
    return sorted(chosen, key=lambda m: m.start)


def _parse_placeholder(placeholder: str) -> tuple[str, int]:
    kind, n = placeholder[1:-1].rsplit("_", 1)
    return kind, int(n)


def _normalise(kind: str, value: str) -> str:
    if kind == "EMAIL":
        return value.lower()
    if kind == "ADDRESS":
        return " ".join(value.lower().split())
    return _digits(value)


def redact(text: str, pii_map: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """Replace PII with placeholders. Returns the text and `{placeholder: original}`.

    Pass an existing map to keep placeholders stable across several texts of one case.
    """
    mapping = dict(pii_map or {})
    by_value: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    for p, v in mapping.items():
        kind, n = _parse_placeholder(p)
        by_value[(kind, _normalise(kind, v))] = p
        counters[kind] = max(counters.get(kind, 0), n)

    out: list[str] = []
    pos = 0
    for m in find_pii(text):
        key = (m.kind, _normalise(m.kind, m.value))
        placeholder = by_value.get(key)
        if placeholder is None:
            counters[m.kind] = counters.get(m.kind, 0) + 1
            placeholder = f"<{m.kind}_{counters[m.kind]}>"
            by_value[key] = placeholder
            mapping[placeholder] = m.value
        out.append(text[pos : m.start])
        out.append(placeholder)
        pos = m.end
    out.append(text[pos:])
    return "".join(out), mapping


def contains_pii(text: str, pii_map: dict[str, str] | None = None) -> list[str]:
    """Kinds of PII found in text: pattern matches, plus any original value from `pii_map`."""
    kinds = [m.kind for m in find_pii(text)]
    for placeholder, original in (pii_map or {}).items():
        if original and original in text:
            kinds.append(_parse_placeholder(placeholder)[0])
    return sorted(set(kinds))
