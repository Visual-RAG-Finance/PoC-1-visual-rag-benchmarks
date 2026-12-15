"""Shared dataclasses and deterministic financial parsing helpers for E1–E3."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

SCALE_EXPONENTS: dict[str, int] = {
    "units": 0,
    "hundreds": 2,
    "thousands": 3,
    "millions": 6,
    "billions": 9,
}

CURRENCY_ALIASES: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "us dollar": "USD",
    "us dollars": "USD",
    "u.s. dollar": "USD",
    "u.s. dollars": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "pkr": "PKR",
    "rupee": "PKR",
    "rupees": "PKR",
    "rs": "PKR",
    "rs.": "PKR",
    "rwf": "RWF",
    "frw": "RWF",
    "rwandan franc": "RWF",
    "rwandan francs": "RWF",
    "khr": "KHR",
    "riel": "KHR",
    "riels": "KHR",
    "cambodian riel": "KHR",
    "cambodian riels": "KHR",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "hk$": "HKD",
    "hkd": "HKD",
    "cny": "CNY",
    "rmb": "CNY",
    "¥": "JPY",
    "jpy": "JPY",
}

SCALE_ALIASES: dict[str, str] = {
    "unit": "units",
    "units": "units",
    "unscaled": "units",
    "hundred": "hundreds",
    "hundreds": "hundreds",
    "thousand": "thousands",
    "thousands": "thousands",
    "'000": "thousands",
    "000": "thousands",
    "k": "thousands",
    "million": "millions",
    "millions": "millions",
    "m": "millions",
    "billion": "billions",
    "billions": "billions",
    "b": "billions",
}

_CURRENCY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<![A-Za-z])HK\$", re.IGNORECASE), "HKD"),
    (re.compile(r"\bHKD\b", re.IGNORECASE), "HKD"),
    (re.compile(r"(?<![A-Za-z])US\$", re.IGNORECASE), "USD"),
    (re.compile(r"\b(?:USD|U\.S\.\s*dollars?|US\s+dollars?|dollars?)\b", re.IGNORECASE), "USD"),
    (re.compile(r"(?<![A-Za-z])\$"), "USD"),
    (re.compile(r"\b(?:PKR|Rupees?|Rs\.?)\b", re.IGNORECASE), "PKR"),
    (re.compile(r"\b(?:Frw|RWF|Rwandan\s+francs?)\b", re.IGNORECASE), "RWF"),
    (re.compile(r"\b(?:KHR|Cambodian\s+Riels?|Riels?)\b", re.IGNORECASE), "KHR"),
    (re.compile(r"€|\b(?:EUR|Euros?)\b", re.IGNORECASE), "EUR"),
    (re.compile(r"£|\b(?:GBP|Pounds?)\b", re.IGNORECASE), "GBP"),
    (re.compile(r"\b(?:CNY|RMB)\b", re.IGNORECASE), "CNY"),
    (re.compile(r"¥|\bJPY\b", re.IGNORECASE), "JPY"),
]

_SCALE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?:(?:US|HK)?\$\s*['’]000|(?<!\d)['’]000\b|\bin\s+thousands\b|\bthousands?\b)",
            re.IGNORECASE,
        ),
        "thousands",
    ),
    (re.compile(r"(?:\bin\s+millions\b|\bmillions?\b)", re.IGNORECASE), "millions"),
    (re.compile(r"(?:\bin\s+billions\b|\bbillions?\b)", re.IGNORECASE), "billions"),
    (re.compile(r"(?:\bin\s+hundreds\b|\bhundreds?\b)", re.IGNORECASE), "hundreds"),
    (re.compile(r"\bin\s+units\b|\bunscaled\b", re.IGNORECASE), "units"),
]

_COMPACT_SCALE_RE = re.compile(r"(?<![A-Za-z\d.])\d+(?:,\d{3})*(?:\.\d+)?([BMK])\b")
_COMPACT_SCALE_MAP = {"K": "thousands", "M": "millions", "B": "billions"}

_NUMERIC_MENTION_RE = re.compile(
    r"(?P<paren_open>\()?"
    r"(?P<currency>(?:US|HK)?\$|€|£|¥)?"
    r"\s*"
    r"(?P<sign>[+\-\u2212])?"
    r"(?P<number>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?P<suffix>[KMB]|%)?"
    r"(?P<paren_close>\))?"
)

_YEAR_RANGE_RE = re.compile(r"(?<![\d.])(19\d{2}|20\d{2})\s*[-\u2013\u2014]\s*(19\d{2}|20\d{2})\b")
_QUARTER_FIRST_RE = re.compile(r"\bQ([1-4])\s*['’\-]?\s*((?:19|20)?\d{2})\b", re.IGNORECASE)
_QUARTER_NUM_FIRST_RE = re.compile(r"\b([1-4])Q\s*['’\-]?\s*((?:19|20)?\d{2})\b", re.IGNORECASE)
_FY_RE = re.compile(r"\bFY\s*['’\-]?\s*((?:19|20)?\d{2})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<![\d.,])(19\d{2}|20\d{2})(?!\d)")
_STRICT_UNSIGNED_DECIMAL_RE = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


@dataclass(frozen=True)
class EvidenceRef:
    """Metadata-grounded reference to one retrieved PDF page."""

    id: str
    source: str
    page: int
    route: str = "text"
    body: str = ""

    def to_citation(self) -> dict[str, Any]:
        """Return canonical citation dict with evidence ID and source/page."""
        return {"evidence_id": self.id, "source": self.source, "page": self.page}

    def to_source_page(self) -> dict[str, Any]:
        """Return source/page dict matching page_retrieval.py citation entries."""
        return {"source": self.source, "page": self.page}


@dataclass(frozen=True)
class FinanceConfig:
    """Per-feature ablation toggles for Phase 6 and frozen Phase 7 audits."""

    enable_validation: bool = True
    enable_calculations: bool = True
    enable_docling_compare: bool = True


def normalize_evidence_map(
    evidence: dict[str, EvidenceRef | dict[str, Any]] | list[EvidenceRef | dict[str, Any]],
) -> dict[str, EvidenceRef]:
    """Normalize dict or list evidence payloads into `{evidence_id: EvidenceRef}`."""
    normalized: dict[str, EvidenceRef] = {}
    if isinstance(evidence, dict):
        items = list(evidence.items())
    elif isinstance(evidence, list):
        items = []
        for idx, item in enumerate(evidence, start=1):
            if isinstance(item, EvidenceRef):
                items.append((item.id, item))
            elif isinstance(item, dict):
                ev_id = str(item.get("id") or f"E{idx}")
                items.append((ev_id, item))
            else:
                raise TypeError(f"Unsupported evidence item type: {type(item).__name__}")
    else:
        raise TypeError(f"Unsupported evidence container type: {type(evidence).__name__}")

    for ev_id, item in items:
        if isinstance(item, EvidenceRef):
            ref = item if item.id == ev_id else EvidenceRef(
                id=ev_id,
                source=item.source,
                page=int(item.page),
                route=item.route,
                body=item.body,
            )
        elif isinstance(item, dict):
            if "source" not in item or "page" not in item:
                raise ValueError(f"Evidence {ev_id!r} must contain 'source' and 'page'.")
            ref = EvidenceRef(
                id=str(ev_id),
                source=str(item["source"]),
                page=int(item["page"]),
                route=str(item.get("route", "text")),
                body=str(item.get("body", "")),
            )
        else:
            raise TypeError(f"Unsupported evidence entry type for {ev_id!r}: {type(item).__name__}")
        normalized[ref.id] = ref
    return normalized


def normalize_currency(raw: str | None) -> str | None:
    """Map a currency string or symbol to its canonical ISO-like code."""
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().split()).casefold()
    if not cleaned:
        return None
    return CURRENCY_ALIASES.get(cleaned)


def extract_currencies(text: str) -> list[str]:
    """Extract ordered unique canonical currency codes from text."""
    if not text:
        return []
    found: list[tuple[int, str]] = []
    for pattern, code in _CURRENCY_PATTERNS:
        for match in pattern.finditer(text):
            found.append((match.start(), code))
    found.sort(key=lambda item: item[0])
    return list(dict.fromkeys(code for _, code in found))


def normalize_scale(raw: str | None) -> str | None:
    """Normalize a scale label (units, hundreds, thousands, millions, billions)."""
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().split()).casefold()
    if not cleaned:
        return None
    if cleaned in SCALE_ALIASES:
        return SCALE_ALIASES[cleaned]
    for prefix in ("in ", "amount in ", "amounts in "):
        if cleaned.startswith(prefix):
            tail = cleaned.removeprefix(prefix).strip()
            if tail in SCALE_ALIASES:
                return SCALE_ALIASES[tail]
    return None


def extract_scales(text: str) -> list[str]:
    """Extract ordered unique canonical scale labels from text."""
    if not text:
        return []
    found: list[tuple[int, str]] = []
    for pattern, scale in _SCALE_PATTERNS:
        for match in pattern.finditer(text):
            found.append((match.start(), scale))
    for match in _COMPACT_SCALE_RE.finditer(text):
        found.append((match.start(), _COMPACT_SCALE_MAP[match.group(1)]))
    found.sort(key=lambda item: item[0])
    return list(dict.fromkeys(scale for _, scale in found))


def _expand_two_digit_year(year_str: str) -> str:
    if len(year_str) == 4:
        return year_str
    year_num = int(year_str)
    century = 2000 if year_num <= 79 else 1900
    return str(century + year_num)


def normalize_period(raw: str | None) -> str | None:
    """Normalize fiscal years, quarters, or year spans to a canonical string."""
    if not isinstance(raw, str):
        return None
    cleaned = " ".join(raw.strip().split())
    if not cleaned:
        return None
    range_match = _YEAR_RANGE_RE.fullmatch(cleaned)
    if range_match:
        return f"{range_match.group(1)}-{range_match.group(2)}"
    q_match = _QUARTER_FIRST_RE.fullmatch(cleaned) or _QUARTER_NUM_FIRST_RE.fullmatch(cleaned)
    if q_match:
        return f"Q{q_match.group(1)} {_expand_two_digit_year(q_match.group(2))}"
    fy_match = _FY_RE.fullmatch(cleaned)
    if fy_match:
        return _expand_two_digit_year(fy_match.group(1))
    if _YEAR_RE.fullmatch(cleaned):
        return cleaned
    return cleaned.casefold()


def extract_periods(text: str) -> list[str]:
    """Extract ordered unique normalized periods (years, FYs, quarters) from text."""
    if not text:
        return []
    found: list[tuple[int, str]] = []
    for match in _YEAR_RANGE_RE.finditer(text):
        start_year, end_year = match.group(1), match.group(2)
        found.append((match.start(), f"{start_year}-{end_year}"))
        found.append((match.start(), start_year))
        found.append((match.end() - 4, end_year))
    for match in _QUARTER_FIRST_RE.finditer(text):
        found.append((match.start(), f"Q{match.group(1)} {_expand_two_digit_year(match.group(2))}"))
    for match in _QUARTER_NUM_FIRST_RE.finditer(text):
        found.append((match.start(), f"Q{match.group(1)} {_expand_two_digit_year(match.group(2))}"))
    for match in _FY_RE.finditer(text):
        found.append((match.start(), _expand_two_digit_year(match.group(1))))
    for match in _YEAR_RE.finditer(text):
        found.append((match.start(), match.group(1)))
    found.sort(key=lambda item: item[0])
    return list(dict.fromkeys(period for _, period in found))


def parse_signed_decimal(
    raw: str | int | Decimal,
    *,
    allow_percent: bool = False,
) -> Decimal:
    """Parse an exact signed Decimal, supporting accounting parentheses and commas.

    Rejects `float` and `bool` inputs to avoid binary floating-point drift.
    """
    if isinstance(raw, bool):
        raise TypeError("Boolean values are not valid numeric inputs.")
    if isinstance(raw, float):
        raise TypeError("Float inputs are rejected; pass str, int, or Decimal.")
    if isinstance(raw, Decimal):
        if not raw.is_finite():
            raise ValueError(f"Non-finite Decimal is not allowed: {raw!r}")
        return raw
    if isinstance(raw, int):
        return Decimal(raw)
    if not isinstance(raw, str):
        raise TypeError(f"Unsupported numeric input type: {type(raw).__name__}")

    token = raw.strip().replace("\u2212", "-")
    if not token:
        raise ValueError("Empty numeric string.")

    negative = False
    if token.startswith("(") and token.endswith(")"):
        negative = True
        token = token[1:-1].strip()

    if token.endswith("%"):
        if not allow_percent:
            raise ValueError(f"Percentage symbol not permitted here: {raw!r}")
        token = token[:-1].strip()

    if token.startswith("-"):
        if negative:
            raise ValueError(f"Conflicting sign markers in {raw!r}")
        negative = True
        token = token[1:].strip()
    elif token.startswith("+"):
        if negative:
            raise ValueError(f"Conflicting sign markers in {raw!r}")
        token = token[1:].strip()

    if not _STRICT_UNSIGNED_DECIMAL_RE.fullmatch(token):
        raise ValueError(f"Invalid numeric value: {raw!r}")

    token = token.replace(",", "")

    try:
        value = Decimal(token)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid Decimal value: {raw!r}") from exc
    return -value if negative else value


def extract_numeric_mentions(text: str) -> list[dict[str, Any]]:
    """Extract numeric tokens with sign, percent, parentheses, and year heuristics."""
    if not text:
        return []
    mentions: list[dict[str, Any]] = []
    for match in _NUMERIC_MENTION_RE.finditer(text):
        # Skip scale suffixes ('000) and apostrophe-shortened years (1Q'24, FY'24).
        if match.start() > 0 and text[match.start() - 1] in {"'", "’"}:
            continue
        number = match.group("number")
        suffix = match.group("suffix") or ""
        currency = match.group("currency") or ""
        sign = match.group("sign") or ""
        has_parens = bool(match.group("paren_open") and match.group("paren_close"))
        # Skip unmatched closing/opening parens from surrounding prose.
        raw_num = number.replace(",", "")
        try:
            magnitude = Decimal(raw_num)
        except InvalidOperation:
            continue
        is_negative = has_parens or sign == "-" or sign == "\u2212"
        signed_value = -magnitude if is_negative else magnitude
        is_percent = suffix == "%"
        is_year_like = (
            not has_parens
            and not currency
            and not sign
            and not suffix
            and "," not in number
            and "." not in number
            and len(number) == 4
            and 1900 <= int(number) <= 2099
        )
        mentions.append(
            {
                "raw": match.group(0).strip(),
                "decimal": signed_value,
                "abs_decimal": magnitude,
                "is_negative": is_negative,
                "is_percent": is_percent,
                "has_parentheses": has_parens,
                "has_currency_prefix": bool(currency),
                "suffix": suffix,
                "is_year_like": is_year_like,
                "start": match.start(),
                "end": match.end(),
            }
        )
    return mentions
