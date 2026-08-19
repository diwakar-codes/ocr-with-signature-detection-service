"""Regex-based value type inference and cleanup — the dynamic-extraction equivalent of
the old fields_regex.py, generalized from "per named field" to "per inferred type",
since there are no more fixed field names once extraction isn't tied to a template.

Each detected value is classified against a set of common real-world value shapes
(email, phone, PIN code, amount, date, alphanumeric code) in priority order, cleaned
according to that type, and falls back to normalized free text if nothing matches.
"""

import re
from dataclasses import dataclass

# Common OCR digit/letter confusions at low resolution: O/o<->0, S/s<->5, I/l<->1,
# B<->8, Z<->2. Applied only when attempting a digit-only type match, never to
# alphanumeric-code or free-text values, where a genuine letter would be corrupted.
_DIGIT_CONFUSION = str.maketrans({"O": "0", "o": "0", "S": "5", "s": "5", "I": "1", "l": "1", "B": "8", "Z": "2"})

# Order matters: more specific/distinctive patterns first, so e.g. a 10-digit phone
# number isn't first swallowed by the looser alphanumeric-code pattern.
_TYPE_PATTERNS: list[tuple[str, re.Pattern, bool]] = [
    # (type name, pattern, compact_before_match — strip all whitespace first, for
    # values whose OCR boxes are one-character-per-box and need rejoining)
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), True),
    ("amount", re.compile(r"[₹$]\s?[\d,]+(?:\.\d+)?"), False),
    ("date", re.compile(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"), False),
    ("phone", re.compile(r"(?<!\d)\d{10}(?!\d)"), True),
    ("pincode", re.compile(r"(?<!\d)\d{6}(?!\d)"), True),
    ("alnum_code", re.compile(r"(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{5,}"), True),
]


@dataclass(frozen=True)
class TypedValue:
    value: str
    value_type: str  # one of the _TYPE_PATTERNS names, or "text" for the fallback
    valid: bool  # whether it matched a recognized pattern (always True for "text" if non-empty)


def infer_and_clean(raw_text: str) -> TypedValue:
    whitespace_collapsed = re.sub(r"\s+", " ", raw_text).strip()
    compact = re.sub(r"\s+", "", raw_text)

    for type_name, pattern, use_compact in _TYPE_PATTERNS:
        candidate = compact if use_compact else whitespace_collapsed
        if type_name in ("phone", "pincode"):
            candidate = candidate.translate(_DIGIT_CONFUSION)
        match = pattern.search(candidate)
        if match:
            return TypedValue(value=match.group(0), value_type=type_name, valid=True)

    return TypedValue(value=whitespace_collapsed, value_type="text", valid=bool(whitespace_collapsed))
