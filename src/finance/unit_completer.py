"""E8a: Deterministic inline monetary unit completion using reader-visible evidence.

Resolves omitted currency and measurement scale in direct answered text reads
without modifying shared E1 (``src/finance/validator.py``), shared types
(``src/finance/types.py``), or shared E6 (``src/retrieval/claim_verifier.py``).

Generalization & anti-overfitting guarantees (Issue #46 / Phase 6B):
- Zero hardcoded question IDs, document names, company names, expected answers,
  or benchmark-specific currency lookup tables.
- Dynamic extraction using the full active ISO 4217 currency code set, generic
  currency symbols, and standard currency names/aliases.
- Strict non-inference on ambiguous symbols (``$``, ``¥``, ``£``, ``Rs.``, ``kr``):
  preserved literally without guessing a country-specific ISO code.
- Hard verbatim traceability invariant: every added currency and every added scale
  must trace to an exact verified substring ``body[start:end]`` inside a cited
  reader-visible page.
- Preserves exact numerical literals, signs, parentheses, precision, dates, and
  citations; rejects the entire proposed edit on any invariant, traceability,
  conflict, idempotence, or post-E8a E1 error failure.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from time import perf_counter
from typing import Any

from src.finance.contextual_inheritance import apply_contextual_inheritance
from src.finance.table_reconstructor import (
    ReconstructedEntry,
    ReconstructorHelpers,
    reconstruct_page_entries,
    resolve_bracketed_dollar_anchors,
)
from src.finance.types import (
    EvidenceRef,
    extract_numeric_mentions,
    extract_periods,
    normalize_period,
)
from src.finance.validator import ValidationReport, validate_financial_answer

E8A_RULE_VERSION = "e8a_v1"
E8A_V3A_RULE_VERSION = "e8a_v3a"
E8A_V3B_RULE_VERSION = "e8a_v3b"
E8A_V3C_RULE_VERSION = "e8a_v3c"
E8A_V3BC_RULE_VERSION = "e8a_v3bc"
E8A_VARIANT_TO_RULE_VERSION: dict[str, str] = {
    "deterministic_complete": E8A_RULE_VERSION,
    "v3a_explicit": E8A_V3A_RULE_VERSION,
    "v3b_bracket_dollar": E8A_V3B_RULE_VERSION,
    "v3c_contextual": E8A_V3C_RULE_VERSION,
    "v3bc_bracket_and_contextual": E8A_V3BC_RULE_VERSION,
}

# Active ISO 4217 three-letter alphabetic currency codes (standard international reference).
ISO_4217_ACTIVE_CODES: frozenset[str] = frozenset(
    {
        "AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG", "AZN",
        "BAM", "BBD", "BDT", "BGN", "BHD", "BIF", "BMD", "BND", "BOB", "BRL",
        "BSD", "BTN", "BWP", "BYN", "BZD", "CAD", "CDF", "CHF", "CLP", "CNY",
        "COP", "CRC", "CUP", "CVE", "CZK", "DJF", "DKK", "DOP", "DZD", "EGP",
        "ERN", "ETB", "EUR", "FJD", "FKP", "GBP", "GEL", "GHS", "GIP", "GMD",
        "GNF", "GTQ", "GYD", "HKD", "HNL", "HTG", "HUF", "IDR", "ILS", "INR",
        "IQD", "IRR", "ISK", "JMD", "JOD", "JPY", "KES", "KGS", "KHR", "KMF",
        "KPW", "KRW", "KWD", "KYD", "KZT", "LAK", "LBP", "LKR", "LRD", "LSL",
        "LYD", "MAD", "MDL", "MGA", "MKD", "MMK", "MNT", "MOP", "MRU", "MUR",
        "MVR", "MWK", "MXN", "MYR", "MZN", "NAD", "NGN", "NIO", "NOK", "NPR",
        "NZD", "OMR", "PAB", "PEN", "PGK", "PHP", "PKR", "PLN", "PYG", "QAR",
        "RON", "RSD", "RUB", "RWF", "SAR", "SBD", "SCR", "SDG", "SEK", "SGD",
        "SHP", "SLE", "SOS", "SRD", "SSP", "STN", "SYP", "SZL", "THB", "TJS",
        "TMT", "TND", "TOP", "TRY", "TTD", "TWD", "TZS", "UAH", "UGX", "USD",
        "UYU", "UZS", "VED", "VES", "VND", "VUV", "WST", "XAF", "XCD", "XOF",
        "XPF", "YER", "ZAR", "ZMW", "ZWL",
    }
)

# Subset of ISO 4217 codes that collide with common ALL-CAPS English words or
# abbreviations; recognized ONLY when explicitly in a currency banner or adjacent
# to a numeric/scale token so ALL-CAPS headings never false-trigger.
CONTEXTUAL_ISO_4217_CODES: frozenset[str] = frozenset(
    {
        "ALL", "ANG", "BAM", "BOB", "BSD", "BTN", "CUP", "CVE", "ERN", "GEL",
        "GIP", "MAD", "MOP", "NAD", "PEN", "SOS", "STN", "TMT", "TOP", "TRY",
        "WST",
    }
)

UNAMBIGUOUS_ISO_4217_CODES: frozenset[str] = ISO_4217_ACTIVE_CODES - CONTEXTUAL_ISO_4217_CODES

# Policy for ambiguous multi-country currency symbols: always preserve literally
# and NEVER infer a country-specific ISO code from the symbol alone.
AMBIGUOUS_SYMBOL_POLICY: dict[str, dict[str, Any]] = {
    "$": {
        "literal_output": "$",
        "compatible_families": frozenset({"USD", "SGD", "HKD", "CAD", "AUD", "NZD", "TWD", "MXN", "ARS", "CLP", "COP", "BBD", "BMD", "BND", "BSD", "BZD", "FJD", "GYD", "JMD", "KYD", "LRD", "NAD", "SBD", "SRD", "TTD", "XCD"}),
        "policy": "preserve_literal_never_infer_iso",
    },
    "¥": {
        "literal_output": "¥",
        "compatible_families": frozenset({"JPY", "CNY"}),
        "policy": "preserve_literal_never_infer_iso",
    },
    "£": {
        "literal_output": "£",
        "compatible_families": frozenset({"GBP", "EGP", "FKP", "GIP", "LBP", "SHP", "SSP", "SDG", "SYP"}),
        "policy": "preserve_literal_never_infer_iso",
    },
    "Rs.": {
        "literal_output": "Rs.",
        "compatible_families": frozenset({"PKR", "INR", "LKR", "NPR", "MUR", "SCR"}),
        "policy": "preserve_literal_never_infer_iso",
    },
    "kr": {
        "literal_output": "kr",
        "compatible_families": frozenset({"SEK", "NOK", "DKK", "ISK"}),
        "policy": "preserve_literal_never_infer_iso",
    },
}

# Currencies recognized by frozen E1 (src/finance/types.py). Used solely to detect
# frozen-E1 vocabulary gaps without modifying shared E1.
_FROZEN_E1_CURRENCY_TOKENS = frozenset(
    {
        "$", "US$", "USD", "HK$", "HKD", "PKR", "Rs.", "Rupees", "RWF", "Frw",
        "KHR", "Riels", "€", "EUR", "£", "GBP", "CNY", "RMB", "¥", "JPY",
    }
)
_FROZEN_E1_SCALE_TOKENS = frozenset({"hundred", "thousand", "million", "billion"})

# Prefix symbols attach directly to numeric tokens without a space (e.g. "$120", "€3,450",
# "S$18,420", "US$(565)"); ISO codes and word/abbreviation tokens use a single space.
_SYMBOL_CURRENCIES = frozenset(
    {
        "$", "US$", "S$", "HK$", "C$", "A$", "NZ$", "NT$",
        "€", "£", "¥", "₹", "₩", "฿", "₫", "₱", "₦", "₴", "₪", "₺", "₽", "৳", "៛",
    }
)

_UNAMBIGUOUS_ISO_ALT = "|".join(sorted(UNAMBIGUOUS_ISO_4217_CODES))
_CONTEXTUAL_ISO_ALT = "|".join(sorted(CONTEXTUAL_ISO_4217_CODES))
_ALL_ISO_ALT = "|".join(sorted(ISO_4217_ACTIVE_CODES))

# Ordered most-specific first so qualified symbols (US$, S$, HK$, etc.) and exact
# ISO 4217 codes match before bare ambiguous symbols ($, ¥, £, Rs., kr).
# Tuple: (regex, output_token_or_None_for_match, family_or_None_for_match)
_STATIC_CURRENCY_PATTERNS: tuple[tuple[re.Pattern[str], str | None, str | None], ...] = (
    # Qualified multi-character symbols
    (re.compile(r"(?<![A-Za-z])US\$", re.IGNORECASE), "US$", "USD"),
    (re.compile(r"(?<![A-Za-z])S\$", re.IGNORECASE), "S$", "SGD"),
    (re.compile(r"(?<![A-Za-z])HK\$", re.IGNORECASE), "HK$", "HKD"),
    (re.compile(r"(?<![A-Za-z])C(?:A)?\$", re.IGNORECASE), "C$", "CAD"),
    (re.compile(r"(?<![A-Za-z])A(?:U)?\$", re.IGNORECASE), "A$", "AUD"),
    (re.compile(r"(?<![A-Za-z])NZ\$", re.IGNORECASE), "NZ$", "NZD"),
    (re.compile(r"(?<![A-Za-z])NT\$", re.IGNORECASE), "NT$", "TWD"),
    # Exact uppercase unambiguous ISO 4217 codes (dynamic from ISO_4217_ACTIVE_CODES)
    (re.compile(rf"(?<![A-Za-z])(?:{_UNAMBIGUOUS_ISO_ALT})(?![A-Za-z])"), None, None),
    # Contextual ISO 4217 codes ONLY when directly paired with unit banner or number/scale
    (
        re.compile(
            rf"(?<=\bin\s)(?:{_CONTEXTUAL_ISO_ALT})(?![A-Za-z])"
            rf"|(?<![A-Za-z])(?:{_CONTEXTUAL_ISO_ALT})(?=\s*(?:['’]000|hundreds?|thousands?|millions?|billions?|\(?[\+\-\d]))"
        ),
        None,
        None,
    ),
    # Common non-ISO abbreviations & currency names
    (re.compile(r"\b(?:U\.S\.\s*dollars?|US\s+dollars?)\b", re.IGNORECASE), "USD", "USD"),
    (re.compile(r"\bSingapore\s+dollars?\b", re.IGNORECASE), "SGD", "SGD"),
    (re.compile(r"\bHong\s+Kong\s+dollars?\b", re.IGNORECASE), "HKD", "HKD"),
    (re.compile(r"\bCanadian\s+dollars?\b", re.IGNORECASE), "CAD", "CAD"),
    (re.compile(r"\bAustralian\s+dollars?\b", re.IGNORECASE), "AUD", "AUD"),
    (re.compile(r"\bNew\s+Zealand\s+dollars?\b", re.IGNORECASE), "NZD", "NZD"),
    (re.compile(r"\bSwiss\s+francs?\b", re.IGNORECASE), "CHF", "CHF"),
    (re.compile(r"\bJapanese\s+yen\b", re.IGNORECASE), "JPY", "JPY"),
    (re.compile(r"\b(?:Chinese\s+yuan|Renminbi)\b", re.IGNORECASE), "CNY", "CNY"),
    (re.compile(r"\bRMB\b"), "RMB", "CNY"),
    (re.compile(r"\b(?:Cambodian\s+)?Riels?\b", re.IGNORECASE), "Riels", "KHR"),
    (re.compile(r"\bRwandan\s+francs?\b", re.IGNORECASE), "RWF", "RWF"),
    (re.compile(r"\bFrw\b", re.IGNORECASE), "Frw", "RWF"),
    (re.compile(r"\bPakistani\s+rupees?\b", re.IGNORECASE), "PKR", "PKR"),
    (re.compile(r"\bIndian\s+rupees?\b", re.IGNORECASE), "INR", "INR"),
    (re.compile(r"\bEuros?\b", re.IGNORECASE), "EUR", "EUR"),
    (re.compile(r"\bPounds?\s+sterling\b", re.IGNORECASE), "GBP", "GBP"),
    (re.compile(r"\bThai\s+baht\b", re.IGNORECASE), "THB", "THB"),
    (re.compile(r"\bKorean\s+won\b", re.IGNORECASE), "KRW", "KRW"),
    (re.compile(r"\bMalaysian\s+ringgit\b", re.IGNORECASE), "MYR", "MYR"),
    (re.compile(r"\bVietnamese\s+dong\b", re.IGNORECASE), "VND", "VND"),
    (re.compile(r"(?<![A-Za-z])RM(?=\s*[\d'’]|$|\s+(?:hundreds?|thousands?|millions?|billions?))"), "RM", "MYR"),
    # Unambiguous single-character Unicode symbols
    (re.compile(r"€"), "€", "EUR"),
    (re.compile(r"₹"), "₹", "INR"),
    (re.compile(r"₩"), "₩", "KRW"),
    (re.compile(r"฿"), "฿", "THB"),
    (re.compile(r"₫"), "₫", "VND"),
    (re.compile(r"₱"), "₱", "PHP"),
    (re.compile(r"₦"), "₦", "NGN"),
    (re.compile(r"₴"), "₴", "UAH"),
    (re.compile(r"₪"), "₪", "ILS"),
    (re.compile(r"₺"), "₺", "TRY"),
    (re.compile(r"₽"), "₽", "RUB"),
    (re.compile(r"৳"), "৳", "BDT"),
    (re.compile(r"៛"), "៛", "KHR"),
    # Ambiguous multi-country symbols: preserved literally, NEVER mapped to one country ISO code
    (re.compile(r"\bRs\.?(?=\s|\d|$)", re.IGNORECASE), "Rs.", "AMBIG:Rs."),
    (re.compile(r"\bRupees?\b", re.IGNORECASE), "Rupees", "AMBIG:Rs."),
    (re.compile(r"£"), "£", "AMBIG:£"),
    (re.compile(r"¥"), "¥", "AMBIG:¥"),
    (re.compile(r"\bkr\.?(?=\s|\d|$)", re.IGNORECASE), "kr", "AMBIG:kr"),
    (re.compile(r"(?<![A-Za-z])\$"), "$", "AMBIG:$"),
)

_LOCAL_SCALE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?:(?:US|S|HK|C|A|NZ|NT)?\$\s*['’]000\b|(?<!\d)['’]000\b|\bin\s+thousands?\b|\bthousands?\b)",
            re.IGNORECASE,
        ),
        "thousand",
    ),
    (re.compile(r"(?:\bin\s+millions?\b|\bmillions?\b)", re.IGNORECASE), "million"),
    (re.compile(r"(?:\bin\s+billions?\b|\bbillions?\b)", re.IGNORECASE), "billion"),
    (re.compile(r"(?:\bin\s+hundreds?\b|\bhundreds?\b)", re.IGNORECASE), "hundred"),
)
_COMPACT_SCALE_RE = re.compile(r"(?<![A-Za-z\d.])\d+(?:,\d{3})*(?:\.\d+)?([KMB])\b")
_COMPACT_SCALE_MAP = {"K": "thousand", "M": "million", "B": "billion"}

_CURRENCY_ATOM_RE = (
    rf"(?:(?:US|S|HK|CA?|AU?|NZ|NT)?\$|[€£¥₹₩฿₫₱₦₴₪₺₽৳៛]|"
    rf"(?:{_ALL_ISO_ALT})|RMB|RM|Frw|Rs\.?|Rupees?|Riels?|Euros?|dollars?|kr\.?)"
)

# Explicit governing statement/table unit banners (nearby narrative "$50" cannot match).
_UNIT_BANNER_RE = re.compile(
    rf"\(\s*(?:(?:all\s+)?(?:amounts?|figures?|values?|dollars?|currency)?\s*)?"
    rf"(?:{_CURRENCY_ATOM_RE})?\s*(?:in\s+)?(?:{_CURRENCY_ATOM_RE})?\s*"
    rf"(?:['’]000|hundreds?|thousands?|millions?|billions?)"
    rf"[^)]*\)"
    rf"|\(\s*(?:(?:all\s+)?(?:amounts?|figures?|values?)\s+)?in\s+(?:{_CURRENCY_ATOM_RE})\s*\)"
    rf"|\b(?:all\s+)?(?:amounts?|figures?|values?)\s+(?:are\s+)?(?:expressed\s+|stated\s+|reported\s+)?in\s+"
    rf"(?:{_CURRENCY_ATOM_RE}|['’]000|hundreds?|thousands?|millions?|billions?)"
    rf"|\b(?:{_CURRENCY_ATOM_RE})\s+in\s+(?:hundreds?|thousands?|millions?|billions?)\b"
    rf"|\bin\s+(?:{_CURRENCY_ATOM_RE})\s+(?:hundreds?|thousands?|millions?|billions?)\b",
    re.IGNORECASE,
)

# Standalone column currency/scale subheader token (e.g., "S$'000", "CHF", "EUR '000", "$")
_STANDALONE_UNIT_HEADER_TOKEN_RE = re.compile(
    rf"^(?:(?:US|S|HK|CA?|AU?|NZ|NT)?\$\s*['’]000|(?:{_CURRENCY_ATOM_RE})(?:\s*['’]000)?|"
    rf"['’]000|thousands?|millions?|billions?|hundreds?|"
    rf"in\s+thousands?|in\s+millions?|in\s+billions?|actual|budget|variance|note|notes)$",
    re.IGNORECASE,
)

_EXCEPTION_PER_SHARE_RE = re.compile(
    r"\bexcept\b[^)\n]*\b(?:per[\s\-]+share|per[\s\-]+unit|per[\s\-]+ads|eps)\b",
    re.IGNORECASE,
)
_EXCEPTION_SHARE_COUNT_RE = re.compile(
    r"\bexcept\b[^)\n]*\bshares?\b",
    re.IGNORECASE,
)
_EXCEPTION_PERCENT_RATIO_RE = re.compile(
    r"\bexcept\b[^)\n]*\b(?:percent(?:age)?s?|ratios?|multiples?|stores?|employees?)\b",
    re.IGNORECASE,
)
_MONETARY_QUESTION_HINT_RE = re.compile(
    r"\b(?:revenue|revenues|sales|income|profit|loss|eps|assets|liabilities|equity|"
    r"expenses?|expenditures?|cash|flow|fcf|surplus|deficit|funds?|dividend|"
    r"capex|capital|amount|price|cost|costs|position|budget|reserves?|earnings)\b",
    re.IGNORECASE,
)

_PER_SHARE_CONTEXT_RE = re.compile(
    r"\b(?:eps|earnings\s+per\s+(?:basic\s+|diluted\s+|common\s+)?share|"
    r"(?:basic|diluted)\s+(?:earnings|loss|income|net\s+income)\s+per\s+share|"
    r"dividends?\s+(?:declared\s+)?per\s+(?:common\s+)?share|"
    r"book\s+value\s+per\s+share|nav\s+per\s+(?:share|unit)|"
    r"per\s+(?:basic\s+|diluted\s+|common\s+|ordinary\s+)?share|per\s+ads|per\s+unit)\b"
    r"|/\s*share\b",
    re.IGNORECASE,
)
_PERCENT_OR_BPS_RE = re.compile(
    r"(?:%|\b(?:percent(?:age)?|bps|basis\s+points?|margin|effective\s+tax\s+rate|yield|cagr)\b)",
    re.IGNORECASE,
)
_RATIO_OR_MULTIPLE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*[xX]\b|\b(?:times|ratio|multiple|leverage|coverage|turnover)\b)",
    re.IGNORECASE,
)
_CODE_OR_ID_RE = re.compile(
    r"\b(?:stock\s+code|ticker|code|isin|cusip|note|item|section|page|asc|ifrs|ias|fasb|sec|form)\s*[:#]?\s*$",
    re.IGNORECASE,
)
_COUNT_NOUN_AFTER_RE = re.compile(
    r"^\s*(?:million\s+|thousand\s+|billion\s+)?"
    r"(?:stores?|locations?|cafes?|shops?|outlets?|restaurants?|branches?|facilities?|plants?|"
    r"employees?|staff|headcount|workers?|associates?|partners?|"
    r"shares?|common\s+shares?|ordinary\s+shares?|ads|"
    r"countries?|markets?|regions?|segments?|subsidiaries?|"
    r"customers?|users?|members?|subscribers?|beneficiaries?|participants?|"
    r"projects?|contracts?|bids?|agreements?|awards?|patents?|"
    r"days?|weeks?|months?|quarters?|years?)\b",
    re.IGNORECASE,
)
_COUNT_LABEL_RE = re.compile(
    r"\b(?:number\s+of|count\s+of|total\s+(?:stores?|locations?|employees?|shares?|customers?|countries?|projects?)|"
    r"weighted[\s\-]+average\s+(?:basic\s+|diluted\s+)?shares|active\s+retail\s+stores?|"
    r"headcount|store\s+count|employee\s+count|share\s+count)\b",
    re.IGNORECASE,
)
_CALCULATION_QUESTION_RE = re.compile(
    r"\b(?:calculate|compute|determine\s+the\s+(?:difference|variance|change|ratio|percentage|sum|total)|"
    r"percentage\s+change|percent\s+change|pct\s+change|yoy\s+growth|year-over-year\s+growth|"
    r"growth\s+rate|combined\s+total|sum\s+of|difference\s+between|variance\s+between|"
    r"ratio\s+of|share\s+of)\b",
    re.IGNORECASE,
)
_CALCULATION_EXPR_RE = re.compile(
    r"(?:\d[\d,.]*\s*(?:[\+\-\*\/×÷])\s*\d[\d,.]*\s*=|=\s*[-+\(]?[$€£¥]?\d)",
)
_DATE_DAY_PHRASE_RE = re.compile(
    r"\b(?:(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+(?:[12]?\d|3[01])(?:st|nd|rd|th)?|"
    r"(?:[12]?\d|3[01])(?:st|nd|rd|th)?\s+(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december))\b",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_CONJUNCTION_SPLIT_RE = re.compile(
    r",\s+(?:while|whereas|and|but)\s+|\s+(?:while|whereas|and)\s+",
    re.IGNORECASE,
)
_PERIOD_OCCURRENCE_RE = re.compile(
    r"\bQ[1-4]\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|\b[1-4]Q\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|\bFY\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|(?<![\d.,])(?:19\d{2}|20\d{2})(?!\d)",
    re.IGNORECASE,
)
_NOISY_OCR_CHAR_RE = re.compile(r"[@#!~?^\\]")
_OCR_LEET_WORD_RE = re.compile(r"\b[A-Za-z]+[0-9$!@]+[A-Za-z]+\b")
_LABEL_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
        "in", "into", "is", "it", "its", "of", "on", "or", "than", "that", "the",
        "their", "this", "to", "under", "was", "were", "what", "when", "which",
        "while", "whereas", "with", "amount", "amounts", "fiscal", "year", "ended",
        "december", "january", "february", "march", "april", "may", "june", "july",
        "august", "september", "october", "november", "fy", "million", "millions",
        "thousand", "thousands", "billion", "billions", "hundred", "hundreds",
        "dollar", "dollars", "rupee", "rupees", "reported", "stated",
    }
    | {code.casefold() for code in ISO_4217_ACTIVE_CODES}
)


class PromptIntegrityError(ValueError):
    """Raised when reader-visible prompt or evidence hash integrity fails."""


@dataclass(frozen=True)
class VerifiedEvidencePage:
    """Verified reader-visible page recovered from prompt and hash-checked."""

    evidence_id: str
    canonical_page_id: str
    source: str
    page: int
    route_hint: str
    body: str
    body_sha256: str
    usable_text: bool

    def to_evidence_ref(self) -> EvidenceRef:
        return EvidenceRef(
            id=self.evidence_id,
            source=self.source,
            page=self.page,
            route=self.route_hint,
            body=self.body,
        )


@dataclass(frozen=True)
class _EvidenceEntry:
    """One governing-scoped numeric entry parsed from a cited evidence page."""

    evidence_id: str
    route_hint: str
    decimal: Decimal
    abs_decimal: Decimal
    is_negative: bool
    is_percent: bool
    periods: tuple[str, ...]
    currencies: tuple[tuple[str, str], ...]  # (literal_token, family)
    scales: tuple[str, ...]  # singular scale labels: thousand, million, billion, hundred
    label_tokens: frozenset[str]
    quantity_class: str  # monetary | per_share | percent | count_or_unscaled | ratio | date_or_code
    evidence_span: str
    evidence_offsets: tuple[int, int]
    header_span: str | None
    header_offsets: tuple[int, int] | None
    currency_source_span: str | None = None
    currency_source_offsets: tuple[int, int] | None = None
    scale_source_span: str | None = None
    scale_source_offsets: tuple[int, int] | None = None
    header_conflicting: bool = False
    header_noisy_ocr: bool = False
    has_governing_unit_source: bool = False


@dataclass(frozen=True)
class FieldDecision:
    """Audit record for one evaluated numeric claim/field with verbatim traceability."""

    field_id: str
    numeric_raw: str
    quantity_class: str
    before: str
    after: str
    answer_span: list[int]
    currency_missing_detected: bool
    scale_missing_detected: bool
    currency_decision: str  # applied | skipped | rejected | not_needed
    scale_decision: str  # applied | skipped | rejected | not_needed
    added_currency: str | None
    added_scale: str | None
    decision: str  # applied | skipped | rejected | not_needed
    reason: str | None
    evidence_id: str | None
    evidence_span: str | None
    evidence_offsets: list[int] | None
    header_span: str | None
    header_offsets: list[int] | None
    currency_source_span: str | None = None
    currency_source_offsets: list[int] | None = None
    scale_source_span: str | None = None
    scale_source_offsets: list[int] | None = None
    remaining_currency_omission: bool = False
    remaining_scale_omission: bool = False
    label_span: str | None = None
    label_offsets: list[int] | None = None
    amount_span: str | None = None
    amount_offsets: list[int] | None = None
    period_span: str | None = None
    period_offsets: list[int] | None = None
    currency_inheritance_mode: str | None = None
    anchor_above_span: str | None = None
    anchor_above_offsets: list[int] | None = None
    anchor_below_span: str | None = None
    anchor_below_offsets: list[int] | None = None
    scale_inheritance_mode: str | None = None
    period_inheritance_mode: str | None = None
    context_source_span: str | None = None
    context_source_offsets: list[int] | None = None
    context_scope: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Preserve exact V3-A / V3-B serialized schema when contextual fields are unused.
        ctx_keys = (
            "scale_inheritance_mode",
            "period_inheritance_mode",
            "context_source_span",
            "context_source_offsets",
            "context_scope",
        )
        if all(data.get(k) is None for k in ctx_keys):
            for k in ctx_keys:
                data.pop(k, None)
        return data


@dataclass(frozen=True)
class CompletionResult:
    """Complete E8a deterministic unit completion outcome."""

    enabled: bool
    rule_version: str
    execution_status: str  # ok | skipped | blocked
    completion_status: str  # disabled | pass_through | applied | partial | skipped | rejected
    eligibility_reason: str
    original_answer: str | None
    completed_answer: str | None
    delivered_answer: str | None
    answer_changed: bool
    original_evidence_ids: list[str]
    preserved_evidence_ids: list[str]
    citations: list[dict[str, Any]]
    numeric_invariant_passed: bool
    e1_flags_before: list[dict[str, Any]]
    e1_flags_after: list[dict[str, Any]]
    activation_sources: list[str] = field(default_factory=list)
    remaining_currency_omission_count: int = 0
    remaining_scale_omission_count: int = 0
    field_decisions: list[FieldDecision] = field(default_factory=list)
    rejection_reasons: list[str] = field(default_factory=list)
    shared_validator_limitations: list[str] = field(default_factory=list)
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["field_decisions"] = [d.to_dict() for d in self.field_decisions]
        return payload


# ---------------------------------------------------------------------------
# 1. Shared Verified Reader-Visible Prompt Parser (Live & Offline Replay)
# ---------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_and_verify_reader_visible_evidence(
    *,
    prompt: str | None,
    prompt_sha256: str | None,
    evidence_pages_meta: list[dict[str, Any]],
    cited_ids: list[str],
) -> dict[str, VerifiedEvidencePage]:
    """Recover and hash-verify E1..En page bodies strictly from the text reader prompt.

    Raises ``PromptIntegrityError`` on any prompt hash mismatch, body hash mismatch,
    malformed Evidence ID boundary, or cited ID outside the evidence set.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise PromptIntegrityError("Reader prompt is missing or empty.")

    actual_prompt_sha = _sha256_text(prompt)
    if prompt_sha256 is not None and actual_prompt_sha != prompt_sha256:
        raise PromptIntegrityError(
            f"prompt_sha256 mismatch: expected {prompt_sha256}, computed {actual_prompt_sha}."
        )

    if "Question:" not in prompt:
        raise PromptIntegrityError("Malformed prompt: missing 'Question:' header.")

    if not evidence_pages_meta:
        raise PromptIntegrityError("Evidence set metadata is empty.")

    expected_ids = [str(item["evidence_id"]) for item in evidence_pages_meta]
    if len(expected_ids) != len(set(expected_ids)):
        raise PromptIntegrityError(f"Duplicate evidence_ids in evidence_set: {expected_ids}")

    expected_set = set(expected_ids)
    unknown_cited = [cid for cid in cited_ids if cid not in expected_set]
    if unknown_cited:
        raise PromptIntegrityError(
            f"Unknown cited evidence_id(s) not present in evidence_set: {unknown_cited}"
        )

    marker_spans: list[tuple[str, int, int]] = []
    search_pos = 0
    for eid in expected_ids:
        marker = f"\n\nEvidence ID: {eid}\nSource page text:\n"
        idx = prompt.find(marker, search_pos)
        if idx < 0:
            raise PromptIntegrityError(
                f"Malformed prompt: missing reader-visible Evidence ID boundary for {eid}."
            )
        marker_spans.append((eid, idx, idx + len(marker)))
        search_pos = idx + len(marker)

    preamble = prompt[: marker_spans[0][1]]
    if re.search(r"\n\nEvidence ID:\s*E\d+\nSource page text:\n", preamble):
        raise PromptIntegrityError("Malformed prompt: unexpected Evidence ID marker in preamble.")

    verified: dict[str, VerifiedEvidencePage] = {}
    for pos_idx, (eid, _m_start, body_start) in enumerate(marker_spans):
        body_end = marker_spans[pos_idx + 1][1] if pos_idx + 1 < len(marker_spans) else len(prompt)
        body = prompt[body_start:body_end]
        meta = evidence_pages_meta[pos_idx]
        expected_body_sha = meta.get("body_sha256")
        actual_body_sha = _sha256_text(body)
        if expected_body_sha and actual_body_sha != expected_body_sha:
            raise PromptIntegrityError(
                f"body_sha256 mismatch for {eid}: expected {expected_body_sha}, "
                f"computed {actual_body_sha}."
            )
        verified[eid] = VerifiedEvidencePage(
            evidence_id=eid,
            canonical_page_id=str(
                meta.get("canonical_page_id") or f"{meta['source']}::p{meta['page']}"
            ),
            source=str(meta["source"]),
            page=int(meta["page"]),
            route_hint=str(meta.get("route_hint") or meta.get("route") or "text"),
            body=body,
            body_sha256=actual_body_sha,
            usable_text=bool(meta.get("usable_text", bool(body.strip()))),
        )
    return verified


# ---------------------------------------------------------------------------
# 2. General ISO 4217, Ambiguous Symbol, Scale, Exception & OCR Helpers
# ---------------------------------------------------------------------------


def _extract_local_currencies(text: str) -> list[tuple[str, str]]:
    """Return ordered unique ``(literal_token, family)`` pairs from text.

    Supports active ISO 4217 codes, generic symbols, and aliases while preserving
    ambiguous symbols (``$``, ``¥``, ``£``, ``Rs.``, ``kr``) literally.
    """
    if not text:
        return []
    occupied: list[tuple[int, int]] = []
    matches: list[tuple[int, str, str]] = []
    for pattern, fixed_token, fixed_family in _STATIC_CURRENCY_PATTERNS:
        for m in pattern.finditer(text):
            s, e = m.span()
            if any(not (e <= os or s >= oe) for os, oe in occupied):
                continue
            matched_text = m.group(0)
            token = fixed_token if fixed_token is not None else matched_text
            family = fixed_family if fixed_family is not None else matched_text
            occupied.append((s, e))
            matches.append((s, token, family))
    matches.sort(key=lambda item: item[0])
    seen: set[tuple[str, str]] = set()
    ordered: list[tuple[str, str]] = []
    for _, token, family in matches:
        pair = (token, family)
        if pair not in seen:
            seen.add(pair)
            ordered.append(pair)
    return ordered


def _resolve_unique_currency(pairs: list[tuple[str, str]]) -> tuple[str | None, bool]:
    """Resolve ``(literal_token, family)`` pairs into ``(token, is_conflict)``.

    - Ambiguous symbols (``AMBIG:$``, ``AMBIG:¥``, ``AMBIG:£``, ``AMBIG:Rs.``, ``AMBIG:kr``)
      remain literal when alone and NEVER infer a country ISO code.
    - When an ambiguous symbol co-occurs with a compatible explicit ISO family in the
      same governing scope (e.g. ``$`` + ``US$`` or ``¥`` + ``JPY``), resolve to the
      explicit token.
    - Any two distinct explicit families (e.g. ``EUR`` + ``CHF``) or incompatible
      ambiguous symbols (e.g. ``$`` + ``£``) return ``(None, True)``.
    """
    if not pairs:
        return None, False

    explicit = [(tok, fam) for tok, fam in pairs if not fam.startswith("AMBIG:")]
    ambig = [(tok, fam) for tok, fam in pairs if fam.startswith("AMBIG:")]

    if explicit:
        explicit_families = list(dict.fromkeys(fam for _, fam in explicit))
        if len(explicit_families) > 1:
            return None, True
        target_family = explicit_families[0]
        # Verify every co-occurring ambiguous symbol is compatible with target_family.
        for _, afam in ambig:
            sym_key = afam.removeprefix("AMBIG:")
            policy = AMBIGUOUS_SYMBOL_POLICY.get(sym_key)
            if policy is None or target_family not in policy["compatible_families"]:
                return None, True
        for tok, _ in explicit:
            if tok in _SYMBOL_CURRENCIES:
                return tok, False
        return explicit[0][0], False

    # Only ambiguous symbols present: must belong to a single ambiguous symbol group.
    ambig_groups = list(dict.fromkeys(fam for _, fam in ambig))
    if len(ambig_groups) > 1:
        return None, True
    return ambig[0][0], False


def _extract_local_scales(text: str) -> list[str]:
    """Return ordered unique singular scale labels (thousand, million, billion, hundred)."""
    if not text:
        return []
    found: list[tuple[int, str]] = []
    for pattern, scale in _LOCAL_SCALE_PATTERNS:
        for m in pattern.finditer(text):
            found.append((m.start(), scale))
    for m in _COMPACT_SCALE_RE.finditer(text):
        found.append((m.start(), _COMPACT_SCALE_MAP[m.group(1)]))
    found.sort(key=lambda item: item[0])
    return list(dict.fromkeys(scale for _, scale in found))


def _non_range_periods(periods: list[str]) -> list[str]:
    return [p for p in periods if "-" not in p]


def _extract_label_tokens(text: str) -> frozenset[str]:
    tokens: set[str] = set()
    for tok in re.findall(r"[A-Za-z]{2,}", text.casefold()):
        if tok in _LABEL_STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s"):
            tokens.add(tok[:-1])
        tokens.add(tok)
    return frozenset(tokens)


def _is_noisy_ocr_line(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if len(_NOISY_OCR_CHAR_RE.findall(stripped)) >= 2:
        return True
    if _OCR_LEET_WORD_RE.search(stripped):
        return True
    if re.search(
        rf"(?:{_CURRENCY_ATOM_RE})\s*/\s*(?:{_CURRENCY_ATOM_RE})",
        stripped,
        re.IGNORECASE,
    ):
        return True
    return False


def _is_governing_unit_header(line: str) -> bool:
    """True only for explicit governing unit banners or standalone unit subheaders."""
    stripped = line.strip()
    if not stripped:
        return False
    if _UNIT_BANNER_RE.search(stripped):
        cleaned_for_nums = re.sub(
            r"\b(?:table|schedule|exhibit|note|appendix)\s+\d+[A-Za-z]?\b",
            "",
            stripped,
            flags=re.IGNORECASE,
        )
        non_year = [
            m
            for m in extract_numeric_mentions(_mask_date_days(cleaned_for_nums))
            if not m["is_year_like"]
        ]
        if not non_year:
            return True
    tokens = [tok for tok in re.split(r"\s{2,}|\t|\|", stripped) if tok.strip()]
    if tokens and all(_STANDALONE_UNIT_HEADER_TOKEN_RE.match(t.strip()) for t in tokens):
        has_cur = bool(_extract_local_currencies(stripped))
        has_scl = bool(_extract_local_scales(stripped))
        if has_cur or has_scl:
            return True
    return False


def _classify_row_or_context(text: str, *, after_text: str = "", before_text: str = "") -> str:
    """Classify a numeric mention's quantity class from local surrounding context."""
    if _CODE_OR_ID_RE.search(before_text):
        return "date_or_code"
    if _PER_SHARE_CONTEXT_RE.search(text):
        return "per_share"
    if _COUNT_NOUN_AFTER_RE.search(after_text) or _COUNT_LABEL_RE.search(text):
        return "count_or_unscaled"
    if _PERCENT_OR_BPS_RE.search(text):
        return "percent"
    if _RATIO_OR_MULTIPLE_RE.search(text):
        return "ratio"
    return "monetary"


def _mask_date_days(text: str) -> str:
    return _DATE_DAY_PHRASE_RE.sub(lambda m: " " * len(m.group(0)), text)


def _split_md_cells_with_offsets(
    line: str, line_start: int
) -> list[tuple[str, int, int]]:
    """Split a Markdown table row into ``(cell_text, abs_start, abs_end)``."""
    cells: list[tuple[str, int, int]] = []
    pos = 0
    length = len(line)
    while pos < length and line[pos].isspace():
        pos += 1
    if pos < length and line[pos] == "|":
        pos += 1
    end_limit = length
    while end_limit > pos and line[end_limit - 1].isspace():
        end_limit -= 1
    if end_limit > pos and line[end_limit - 1] == "|":
        end_limit -= 1

    cursor = pos
    while cursor <= end_limit:
        next_pipe = line.find("|", cursor, end_limit)
        seg_end = next_pipe if next_pipe >= 0 else end_limit
        raw_seg = line[cursor:seg_end]
        lead_ws = len(raw_seg) - len(raw_seg.lstrip())
        stripped = raw_seg.strip()
        abs_s = line_start + cursor + lead_ws
        abs_e = abs_s + len(stripped)
        cells.append((stripped, abs_s, abs_e))
        if next_pipe < 0:
            break
        cursor = next_pipe + 1
    return cells


def _trimmed_line_bounds(raw_line: str, line_start: int) -> tuple[str, tuple[int, int]]:
    lead_ws = len(raw_line) - len(raw_line.lstrip())
    stripped = raw_line.strip()
    return stripped, (line_start + lead_ws, line_start + lead_ws + len(stripped))


# ---------------------------------------------------------------------------
# 3. Evidence Table & Governing Header Extractor (Exact Verbatim Offsets)
# ---------------------------------------------------------------------------


def _extract_evidence_entries(page: VerifiedEvidencePage) -> list[_EvidenceEntry]:
    """Parse a verified page body into governing-scoped numeric evidence entries."""
    if not page.usable_text or not page.body.strip():
        return []

    raw_lines = page.body.splitlines(keepends=True)
    line_records: list[tuple[int, int, str]] = []
    cursor = 0
    for raw in raw_lines:
        stripped_nl = raw.rstrip("\r\n")
        line_records.append((cursor, cursor + len(stripped_nl), stripped_nl))
        cursor += len(raw)

    entries: list[_EvidenceEntry] = []
    banner_currencies: tuple[tuple[str, str], ...] = ()
    banner_scales: tuple[str, ...] = ()
    banner_span: str | None = None
    banner_offsets: tuple[int, int] | None = None
    banner_conflicting = False
    banner_noisy = False
    banner_exc_per_share = False
    banner_exc_share_count = False
    banner_exc_pct_ratio = False

    col_periods: tuple[str, ...] = ()
    col_currencies: list[tuple[tuple[str, str], ...]] = []
    col_scales: list[tuple[str, ...]] = []
    col_header_span: str | None = None
    col_header_offsets: tuple[int, int] | None = None
    col_header_noisy = False

    idx = 0
    while idx < len(line_records):
        l_start, l_end, raw_line = line_records[idx]
        stripped, stripped_off = _trimmed_line_bounds(raw_line, l_start)

        if not stripped:
            col_periods = ()
            col_currencies = []
            col_scales = []
            col_header_span = None
            col_header_offsets = None
            col_header_noisy = False
            nxt = idx + 1
            while nxt < len(line_records) and not line_records[nxt][2].strip():
                nxt += 1
            if nxt < len(line_records):
                nxt_line = line_records[nxt][2].strip()
                nxt_nums = [
                    m for m in extract_numeric_mentions(_mask_date_days(nxt_line)) if not m["is_year_like"]
                ]
                nxt_periods = _non_range_periods(extract_periods(nxt_line))
                if not nxt_nums and not nxt_periods and not _is_governing_unit_header(nxt_line):
                    banner_currencies = ()
                    banner_scales = ()
                    banner_span = None
                    banner_offsets = None
                    banner_conflicting = False
                    banner_noisy = False
                    banner_exc_per_share = False
                    banner_exc_share_count = False
                    banner_exc_pct_ratio = False
            idx += 1
            continue

        # --- Case A: Markdown Table Block ---
        if (
            "|" in stripped
            and idx + 1 < len(line_records)
            and _MD_TABLE_SEP_RE.match(line_records[idx + 1][2].strip())
        ):
            tbl_banner_cur: list[tuple[str, str]] = []
            tbl_banner_scl: list[str] = []
            tbl_banner_lines: list[tuple[int, int, str]] = []
            tbl_exc_ps = False
            tbl_exc_sc = False
            tbl_exc_pr = False
            tbl_noisy = False
            for back in range(idx - 1, max(-1, idx - 5), -1):
                b_s, _b_e, b_txt = line_records[back]
                b_strip, (bs_off, be_off) = _trimmed_line_bounds(b_txt, b_s)
                if not b_strip or "|" in b_strip:
                    break
                b_nums = [
                    m for m in extract_numeric_mentions(_mask_date_days(b_strip)) if not m["is_year_like"]
                ]
                if b_nums:
                    break
                if _is_governing_unit_header(b_strip):
                    tbl_banner_lines.append((bs_off, be_off, b_strip))
                    tbl_banner_cur.extend(_extract_local_currencies(b_strip))
                    tbl_banner_scl.extend(_extract_local_scales(b_strip))
                    tbl_exc_ps = tbl_exc_ps or bool(_EXCEPTION_PER_SHARE_RE.search(b_strip))
                    tbl_exc_sc = tbl_exc_sc or bool(_EXCEPTION_SHARE_COUNT_RE.search(b_strip))
                    tbl_exc_pr = tbl_exc_pr or bool(_EXCEPTION_PERCENT_RATIO_RE.search(b_strip))
                    if page.route_hint == "image" and _is_noisy_ocr_line(b_strip):
                        tbl_noisy = True
            tbl_banner_lines.reverse()
            if tbl_banner_lines:
                tbl_hdr_offsets: tuple[int, int] | None = (tbl_banner_lines[0][0], tbl_banner_lines[-1][1])
                tbl_hdr_span: str | None = page.body[tbl_hdr_offsets[0] : tbl_hdr_offsets[1]]
            else:
                tbl_hdr_offsets = None
                tbl_hdr_span = None
            _, tbl_cur_conflict = _resolve_unique_currency(tbl_banner_cur)
            tbl_scl_uniq = list(dict.fromkeys(tbl_banner_scl))
            tbl_conflict = tbl_cur_conflict or len(tbl_scl_uniq) > 1

            hdr_cells = _split_md_cells_with_offsets(raw_line, l_start)
            md_col_periods = [tuple(_non_range_periods(extract_periods(c))) for c, _, _ in hdr_cells]
            md_col_curs = [tuple(_extract_local_currencies(c)) for c, _, _ in hdr_cells]
            md_col_scls = [tuple(_extract_local_scales(c)) for c, _, _ in hdr_cells]

            idx += 2
            while idx < len(line_records):
                r_s, _r_e, r_line = line_records[idx]
                r_strip = r_line.strip()
                if not r_strip or "|" not in r_strip:
                    break
                row_cells = _split_md_cells_with_offsets(r_line, r_s)
                row_label = row_cells[0][0] if row_cells else ""
                row_label_off = (row_cells[0][1], row_cells[0][2]) if row_cells else None
                row_label_tokens = _extract_label_tokens(row_label)
                row_periods = tuple(_non_range_periods(extract_periods(row_label)))
                row_curs = tuple(_extract_local_currencies(row_label))
                row_scls = tuple(_extract_local_scales(row_label))
                row_qclass = _classify_row_or_context(row_label)

                for c_idx, (cell_text, cell_s, cell_e) in enumerate(row_cells):
                    if c_idx == 0 and len(row_cells) > 1:
                        continue
                    masked = _mask_date_days(cell_text)
                    mentions = [m for m in extract_numeric_mentions(masked) if not m["is_year_like"]]
                    if not mentions:
                        continue
                    c_per = md_col_periods[c_idx] if c_idx < len(md_col_periods) else ()
                    c_cur = md_col_curs[c_idx] if c_idx < len(md_col_curs) else ()
                    c_scl = md_col_scls[c_idx] if c_idx < len(md_col_scls) else ()
                    col_hdr_text = hdr_cells[c_idx][0] if c_idx < len(hdr_cells) else ""
                    col_hdr_off = (hdr_cells[c_idx][1], hdr_cells[c_idx][2]) if c_idx < len(hdr_cells) else None

                    cell_curs = tuple(_extract_local_currencies(cell_text))
                    cell_scls = tuple(_extract_local_scales(cell_text))
                    cell_pers = tuple(_non_range_periods(extract_periods(cell_text)))

                    eff_periods = cell_pers or c_per or row_periods
                    eff_qclass = row_qclass
                    if eff_qclass == "monetary":
                        eff_qclass = _classify_row_or_context(f"{row_label} {col_hdr_text} {cell_text}")

                    # Priority with verbatim source span tracking: cell > col header > row label > table banner
                    if cell_curs:
                        eff_curs, cur_span, cur_off = cell_curs, cell_text, (cell_s, cell_e)
                    elif c_cur:
                        eff_curs, cur_span, cur_off = c_cur, col_hdr_text, col_hdr_off
                    elif row_curs:
                        eff_curs, cur_span, cur_off = row_curs, row_label, row_label_off
                    elif tbl_banner_cur:
                        eff_curs, cur_span, cur_off = tuple(tbl_banner_cur), tbl_hdr_span, tbl_hdr_offsets
                    else:
                        eff_curs, cur_span, cur_off = (), None, None

                    if eff_qclass == "per_share" or (tbl_exc_ps and _PER_SHARE_CONTEXT_RE.search(row_label)):
                        eff_qclass = "per_share"
                        if cell_scls:
                            eff_scls, scl_span, scl_off = cell_scls, cell_text, (cell_s, cell_e)
                        elif c_scl:
                            eff_scls, scl_span, scl_off = c_scl, col_hdr_text, col_hdr_off
                        elif row_scls:
                            eff_scls, scl_span, scl_off = row_scls, row_label, row_label_off
                        else:
                            eff_scls, scl_span, scl_off = (), None, None
                    elif (
                        eff_qclass in ("percent", "count_or_unscaled", "ratio")
                        or (tbl_exc_sc and _COUNT_LABEL_RE.search(row_label))
                        or (tbl_exc_pr and (_PERCENT_OR_BPS_RE.search(row_label) or _RATIO_OR_MULTIPLE_RE.search(row_label)))
                    ):
                        eff_curs, cur_span, cur_off = (), None, None
                        eff_scls, scl_span, scl_off = (), None, None
                    else:
                        if cell_scls:
                            eff_scls, scl_span, scl_off = cell_scls, cell_text, (cell_s, cell_e)
                        elif c_scl:
                            eff_scls, scl_span, scl_off = c_scl, col_hdr_text, col_hdr_off
                        elif row_scls:
                            eff_scls, scl_span, scl_off = row_scls, row_label, row_label_off
                        elif tbl_banner_scl:
                            eff_scls, scl_span, scl_off = tuple(tbl_banner_scl), tbl_hdr_span, tbl_hdr_offsets
                        else:
                            eff_scls, scl_span, scl_off = (), None, None

                    gov_span = cur_span or scl_span
                    gov_off = cur_off or scl_off
                    gov_conflict = tbl_conflict and (cur_off == tbl_hdr_offsets or scl_off == tbl_hdr_offsets)
                    has_gov = bool(eff_curs or eff_scls)
                    line_noisy = tbl_noisy or (
                        page.route_hint == "image"
                        and (_is_noisy_ocr_line(r_strip) or _is_noisy_ocr_line(col_hdr_text))
                    )
                    for m in mentions:
                        qclass_m = "percent" if m["is_percent"] else eff_qclass
                        raw_sl = cell_text[m["start"] : m["end"]]
                        lws = len(raw_sl) - len(raw_sl.lstrip())
                        tws = len(raw_sl) - len(raw_sl.rstrip())
                        entries.append(
                            _EvidenceEntry(
                                evidence_id=page.evidence_id,
                                route_hint=page.route_hint,
                                decimal=m["decimal"],
                                abs_decimal=m["abs_decimal"],
                                is_negative=m["is_negative"],
                                is_percent=m["is_percent"],
                                periods=eff_periods,
                                currencies=eff_curs if qclass_m in ("monetary", "per_share") else (),
                                scales=eff_scls if qclass_m == "monetary" else (),
                                label_tokens=row_label_tokens | _extract_label_tokens(col_hdr_text),
                                quantity_class=qclass_m,
                                evidence_span=f"{row_label} | {col_hdr_text} | {cell_text}",
                                evidence_offsets=(cell_s + m["start"] + lws, cell_s + m["end"] - tws),
                                header_span=gov_span,
                                header_offsets=gov_off,
                                currency_source_span=cur_span if qclass_m in ("monetary", "per_share") else None,
                                currency_source_offsets=cur_off if qclass_m in ("monetary", "per_share") else None,
                                scale_source_span=scl_span if qclass_m == "monetary" else None,
                                scale_source_offsets=scl_off if qclass_m == "monetary" else None,
                                header_conflicting=gov_conflict,
                                header_noisy_ocr=line_noisy,
                                has_governing_unit_source=has_gov,
                            )
                        )
                idx += 1
            continue

        # --- Case B: Plain-Text Lines (Headers, Banners, Multi-Column & Single-Line Rows) ---
        masked_line = _mask_date_days(stripped)
        line_mentions = [m for m in extract_numeric_mentions(masked_line) if not m["is_year_like"]]
        line_non_pct = [m for m in line_mentions if not m["is_percent"]]
        line_periods = tuple(_non_range_periods(extract_periods(stripped)))
        line_curs = tuple(_extract_local_currencies(stripped))
        line_scls = tuple(_extract_local_scales(stripped))
        line_noisy = page.route_hint == "image" and _is_noisy_ocr_line(stripped)

        if not line_mentions:
            if _is_governing_unit_header(stripped):
                parts = [p.strip() for p in re.split(r"\s{2,}|\t", stripped) if p.strip()]
                if (
                    col_periods
                    and len(parts) == len(col_periods)
                    and all(_STANDALONE_UNIT_HEADER_TOKEN_RE.match(p) for p in parts)
                ):
                    col_currencies = [tuple(_extract_local_currencies(p)) for p in parts]
                    col_scales = [tuple(_extract_local_scales(p)) for p in parts]
                    col_header_span = stripped
                    col_header_offsets = stripped_off
                    col_header_noisy = line_noisy
                else:
                    _, cur_conf = _resolve_unique_currency(list(line_curs))
                    banner_currencies = line_curs
                    banner_scales = line_scls
                    banner_span = stripped
                    banner_offsets = stripped_off
                    banner_conflicting = cur_conf or len(line_scls) > 1
                    banner_noisy = line_noisy
                    banner_exc_per_share = bool(_EXCEPTION_PER_SHARE_RE.search(stripped))
                    banner_exc_share_count = bool(_EXCEPTION_SHARE_COUNT_RE.search(stripped))
                    banner_exc_pct_ratio = bool(_EXCEPTION_PERCENT_RATIO_RE.search(stripped))
            elif line_noisy and (line_curs or line_scls):
                banner_currencies = line_curs
                banner_scales = line_scls
                banner_span = stripped
                banner_offsets = stripped_off
                banner_conflicting = True
                banner_noisy = True

            if line_periods:
                if len(line_periods) >= 2:
                    col_periods = line_periods
                    col_currencies = []
                    col_scales = []
                    col_header_span = stripped
                    col_header_offsets = stripped_off
                    col_header_noisy = line_noisy
                else:
                    col_periods = line_periods
            idx += 1
            continue

        # Multi-column aligned plain-text table row matching active column periods
        if (
            len(col_periods) >= 2
            and not line_periods
            and len(line_non_pct) == len(col_periods)
            and re.search(r"[A-Za-z]{2,}", stripped)
        ):
            row_labels = _extract_label_tokens(stripped)
            row_qclass = _classify_row_or_context(stripped)
            lead_ws = len(raw_line) - len(raw_line.lstrip())
            for c_idx, (c_per, m) in enumerate(zip(col_periods, line_non_pct, strict=True)):
                c_cur = col_currencies[c_idx] if c_idx < len(col_currencies) else ()
                c_scl = col_scales[c_idx] if c_idx < len(col_scales) else ()
                win_s = max(0, m["start"] - 4)
                win_e = min(len(stripped), m["end"] + 10)
                cell_win = stripped[win_s:win_e]
                cell_win_off = (l_start + lead_ws + win_s, l_start + lead_ws + win_e)
                m_curs = tuple(_extract_local_currencies(cell_win))
                m_scls = tuple(_extract_local_scales(cell_win))

                if m_curs:
                    eff_curs, cur_span, cur_off = m_curs, cell_win, cell_win_off
                elif c_cur:
                    eff_curs, cur_span, cur_off = c_cur, col_header_span, col_header_offsets
                elif banner_currencies:
                    eff_curs, cur_span, cur_off = banner_currencies, banner_span, banner_offsets
                else:
                    eff_curs, cur_span, cur_off = (), None, None

                if row_qclass == "per_share" or (
                    banner_exc_per_share and _PER_SHARE_CONTEXT_RE.search(stripped)
                ):
                    row_qclass = "per_share"
                    if m_scls:
                        eff_scls, scl_span, scl_off = m_scls, cell_win, cell_win_off
                    elif c_scl:
                        eff_scls, scl_span, scl_off = c_scl, col_header_span, col_header_offsets
                    else:
                        eff_scls, scl_span, scl_off = (), None, None
                elif row_qclass in ("percent", "count_or_unscaled", "ratio"):
                    eff_curs, cur_span, cur_off = (), None, None
                    eff_scls, scl_span, scl_off = (), None, None
                else:
                    if m_scls:
                        eff_scls, scl_span, scl_off = m_scls, cell_win, cell_win_off
                    elif c_scl:
                        eff_scls, scl_span, scl_off = c_scl, col_header_span, col_header_offsets
                    elif banner_scales:
                        eff_scls, scl_span, scl_off = banner_scales, banner_span, banner_offsets
                    else:
                        eff_scls, scl_span, scl_off = (), None, None

                gov_span = cur_span or scl_span
                gov_off = cur_off or scl_off
                has_gov = bool(eff_curs or eff_scls)
                raw_sl = stripped[m["start"] : m["end"]]
                lws = len(raw_sl) - len(raw_sl.lstrip())
                tws = len(raw_sl) - len(raw_sl.rstrip())
                entries.append(
                    _EvidenceEntry(
                        evidence_id=page.evidence_id,
                        route_hint=page.route_hint,
                        decimal=m["decimal"],
                        abs_decimal=m["abs_decimal"],
                        is_negative=m["is_negative"],
                        is_percent=False,
                        periods=(c_per,),
                        currencies=eff_curs if row_qclass in ("monetary", "per_share") else (),
                        scales=eff_scls if row_qclass == "monetary" else (),
                        label_tokens=row_labels,
                        quantity_class=row_qclass,
                        evidence_span=stripped,
                        evidence_offsets=(
                            l_start + lead_ws + m["start"] + lws,
                            l_start + lead_ws + m["end"] - tws,
                        ),
                        header_span=gov_span,
                        header_offsets=gov_off,
                        currency_source_span=cur_span if row_qclass in ("monetary", "per_share") else None,
                        currency_source_offsets=cur_off if row_qclass in ("monetary", "per_share") else None,
                        scale_source_span=scl_span if row_qclass == "monetary" else None,
                        scale_source_offsets=scl_off if row_qclass == "monetary" else None,
                        header_conflicting=banner_conflicting and (cur_off == banner_offsets or scl_off == banner_offsets),
                        header_noisy_ocr=line_noisy or col_header_noisy or banner_noisy,
                        has_governing_unit_source=has_gov,
                    )
                )
            idx += 1
            continue

        # General line / prose / single-value table row
        lead_ws = len(raw_line) - len(raw_line.lstrip())
        eff_periods = line_periods or (col_periods if len(col_periods) == 1 else ())
        row_labels = _extract_label_tokens(stripped)
        for m in line_mentions:
            before_m = stripped[: m["start"]]
            after_m = stripped[m["end"] :]
            qclass_m = "percent" if m["is_percent"] else _classify_row_or_context(
                stripped, after_text=after_m, before_text=before_m
            )
            raw_digits = m["raw"].lstrip("($+-").rstrip(")")
            if raw_digits.startswith("0") and len(raw_digits) > 1 and "." not in raw_digits:
                qclass_m = "date_or_code"

            win_s = max(0, m["start"] - 10)
            win_e = min(len(stripped), m["end"] + 16)
            local_win = stripped[win_s:win_e]
            local_win_off = (l_start + lead_ws + win_s, l_start + lead_ws + win_e)
            local_curs = tuple(_extract_local_currencies(local_win))
            local_scls = tuple(_extract_local_scales(local_win))

            if local_curs:
                eff_curs, cur_span, cur_off = local_curs, local_win, local_win_off
            elif line_curs:
                eff_curs, cur_span, cur_off = line_curs, stripped, stripped_off
            elif banner_currencies:
                eff_curs, cur_span, cur_off = banner_currencies, banner_span, banner_offsets
            else:
                eff_curs, cur_span, cur_off = (), None, None

            if qclass_m == "per_share" or (
                banner_exc_per_share and _PER_SHARE_CONTEXT_RE.search(stripped)
            ):
                qclass_m = "per_share"
                if local_scls:
                    eff_scls, scl_span, scl_off = local_scls, local_win, local_win_off
                elif line_scls:
                    eff_scls, scl_span, scl_off = line_scls, stripped, stripped_off
                else:
                    eff_scls, scl_span, scl_off = (), None, None
            elif qclass_m in ("percent", "count_or_unscaled", "ratio", "date_or_code"):
                eff_curs, cur_span, cur_off = (), None, None
                eff_scls, scl_span, scl_off = (), None, None
            else:
                if local_scls:
                    eff_scls, scl_span, scl_off = local_scls, local_win, local_win_off
                elif line_scls:
                    eff_scls, scl_span, scl_off = line_scls, stripped, stripped_off
                elif banner_scales:
                    eff_scls, scl_span, scl_off = banner_scales, banner_span, banner_offsets
                else:
                    eff_scls, scl_span, scl_off = (), None, None

            has_gov = bool(local_curs or local_scls or banner_span)
            gov_span = cur_span or scl_span
            gov_off = cur_off or scl_off
            raw_sl = stripped[m["start"] : m["end"]]
            lws = len(raw_sl) - len(raw_sl.lstrip())
            tws = len(raw_sl) - len(raw_sl.rstrip())
            entries.append(
                _EvidenceEntry(
                    evidence_id=page.evidence_id,
                    route_hint=page.route_hint,
                    decimal=m["decimal"],
                    abs_decimal=m["abs_decimal"],
                    is_negative=m["is_negative"],
                    is_percent=m["is_percent"],
                    periods=eff_periods,
                    currencies=eff_curs if qclass_m in ("monetary", "per_share") else (),
                    scales=eff_scls if qclass_m == "monetary" else (),
                    label_tokens=row_labels,
                    quantity_class=qclass_m,
                    evidence_span=stripped,
                    evidence_offsets=(
                        l_start + lead_ws + m["start"] + lws,
                        l_start + lead_ws + m["end"] - tws,
                    ),
                    header_span=gov_span,
                    header_offsets=gov_off,
                    currency_source_span=cur_span if qclass_m in ("monetary", "per_share") else None,
                    currency_source_offsets=cur_off if qclass_m in ("monetary", "per_share") else None,
                    scale_source_span=scl_span if qclass_m == "monetary" else None,
                    scale_source_offsets=scl_off if qclass_m == "monetary" else None,
                    header_conflicting=banner_conflicting and (cur_off == banner_offsets or scl_off == banner_offsets),
                    header_noisy_ocr=line_noisy or banner_noisy,
                    has_governing_unit_source=has_gov,
                )
            )
        idx += 1

    return entries


# ---------------------------------------------------------------------------
# 4. Answer Field Extraction & Inline Formatter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AnswerField:
    field_id: str
    numeric_raw: str
    decimal: Decimal
    abs_decimal: Decimal
    is_negative: bool
    has_parentheses: bool
    start: int
    end: int
    span_text: str
    periods: tuple[str, ...]
    label_tokens: frozenset[str]
    quantity_class: str
    has_currency: bool
    has_scale: bool
    local_currencies: tuple[tuple[str, str], ...]
    local_scales: tuple[str, ...]


def _split_answer_spans_with_offsets(answer: str) -> list[tuple[int, int, str]]:
    """Split answer into clause/conjunction spans preserving exact character offsets."""
    spans: list[tuple[int, int, str]] = []
    sent_bounds: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(
        r"\n|(?<!\bU\.S)(?<!\bRs)(?<!\bLtd)(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bNo)(?<!\bSt)(?<!\d)\.(?=\s|$)|;",
        answer,
    ):
        sent_bounds.append((pos, m.start()))
        pos = m.end()
    sent_bounds.append((pos, len(answer)))

    for s_start, s_end in sent_bounds:
        seg = answer[s_start:s_end]
        if not seg.strip():
            continue
        masked = _mask_date_days(seg)
        nums = [m for m in extract_numeric_mentions(masked) if not m["is_year_like"] and not m["is_percent"]]
        if len(nums) >= 2:
            sub_pos = 0
            parts: list[tuple[int, int]] = []
            for cm in _CONJUNCTION_SPLIT_RE.finditer(seg):
                parts.append((s_start + sub_pos, s_start + cm.start()))
                sub_pos = cm.end()
            parts.append((s_start + sub_pos, s_end))
            num_parts = sum(
                1
                for ps, pe in parts
                if any(not m["is_year_like"] for m in extract_numeric_mentions(_mask_date_days(answer[ps:pe])))
            )
            if num_parts >= 2:
                for ps, pe in parts:
                    if answer[ps:pe].strip():
                        spans.append((ps, pe, answer[ps:pe]))
                continue
        spans.append((s_start, s_end, seg))
    return spans


def _extract_answer_fields(answer: str, question: str) -> list[_AnswerField]:
    """Extract ordered numeric claim fields with exact offsets in ``answer``."""
    q_periods = _non_range_periods(extract_periods(question))
    a_periods = _non_range_periods(extract_periods(answer))
    fallback_periods: tuple[str, ...] = ()
    if len(a_periods) == 1:
        fallback_periods = (a_periods[0],)
    elif not a_periods and len(q_periods) == 1:
        fallback_periods = (q_periods[0],)

    date_spans = [m.span() for m in _DATE_DAY_PHRASE_RE.finditer(answer)]
    period_spans = [m.span() for m in _PERIOD_OCCURRENCE_RE.finditer(answer)]
    fields: list[_AnswerField] = []
    f_counter = 0

    for sp_start, sp_end, sp_text in _split_answer_spans_with_offsets(answer):
        sp_periods = tuple(_non_range_periods(extract_periods(sp_text)))
        mentions = extract_numeric_mentions(sp_text)
        for m in mentions:
            if m["is_year_like"]:
                continue
            raw_slice = sp_text[m["start"] : m["end"]]
            lead_ws = len(raw_slice) - len(raw_slice.lstrip())
            trail_ws = len(raw_slice) - len(raw_slice.rstrip())
            abs_s = sp_start + m["start"] + lead_ws
            abs_e = sp_start + m["end"] - trail_ws
            if any(ds <= abs_s and abs_e <= de for ds, de in date_spans):
                continue
            if any(ps <= abs_s and abs_e <= pe for ps, pe in period_spans):
                continue

            raw_before = answer[max(sp_start, abs_s - 48) : abs_s]
            raw_after = answer[abs_e : min(sp_end, abs_e + 36)]
            before_text = raw_before.rsplit(", ", 1)[-1]
            after_text = raw_after.split(", ", 1)[0]
            local_before = answer[max(sp_start, abs_s - 12) : abs_s]
            local_after = answer[abs_e : min(sp_end, abs_e + 16)]

            raw_digits = m["raw"].lstrip("($+-").rstrip(")")
            if m["is_percent"]:
                qclass = "percent"
            elif raw_digits.startswith("0") and len(raw_digits) > 1 and "." not in raw_digits:
                qclass = "date_or_code"
            elif re.match(r"^\s*[xX]\b", after_text):
                qclass = "ratio"
            else:
                qclass = _classify_row_or_context(
                    f"{before_text} {m['raw']} {after_text}",
                    after_text=after_text,
                    before_text=before_text,
                )

            immediate_cur = _extract_local_currencies(local_before + m["raw"] + local_after[:6])
            immediate_scl = _extract_local_scales(m["raw"] + local_after)
            non_yr_in_span = [
                x for x in mentions if not x["is_year_like"] and not x["is_percent"]
            ]
            span_cur = _extract_local_currencies(sp_text) if len(non_yr_in_span) == 1 else []
            span_scl = _extract_local_scales(sp_text) if len(non_yr_in_span) == 1 else []

            eff_cur = tuple(immediate_cur or span_cur)
            eff_scl = tuple(immediate_scl or span_scl)

            mention_periods = sp_periods or fallback_periods
            if len(mention_periods) > 1:
                p_matches = [
                    (abs(pm.start() - m["start"]), normalize_period(pm.group(0)))
                    for pm in _PERIOD_OCCURRENCE_RE.finditer(sp_text)
                ]
                p_matches = [(d, p) for d, p in p_matches if p and "-" not in p]
                if p_matches:
                    p_matches.sort(key=lambda item: item[0])
                    mention_periods = (p_matches[0][1],)

            f_counter += 1
            fields.append(
                _AnswerField(
                    field_id=f"F{f_counter}",
                    numeric_raw=m["raw"],
                    decimal=m["decimal"],
                    abs_decimal=m["abs_decimal"],
                    is_negative=m["is_negative"],
                    has_parentheses=m["has_parentheses"],
                    start=abs_s,
                    end=abs_e,
                    span_text=sp_text,
                    periods=mention_periods,
                    label_tokens=_extract_label_tokens(sp_text),
                    quantity_class=qclass,
                    has_currency=bool(eff_cur),
                    has_scale=bool(eff_scl),
                    local_currencies=eff_cur,
                    local_scales=eff_scl,
                )
            )
    return fields


def _format_inline_amount(
    raw_token: str,
    *,
    add_currency: str | None,
    add_scale: str | None,
) -> str:
    """Format inline currency/scale beside ``raw_token`` preserving exact literal & sign."""
    result = raw_token
    if add_currency:
        if add_currency in _SYMBOL_CURRENCIES:
            result = f"{add_currency}{result}"
        else:
            result = f"{add_currency} {result}"
    if add_scale:
        result = f"{result} {add_scale}"
    return result


def _numeric_signature(text: str) -> list[tuple[Decimal, bool, bool, bool]]:
    return [
        (m["decimal"], m["is_negative"], m["is_percent"], m["is_year_like"])
        for m in extract_numeric_mentions(_mask_date_days(text))
    ]


def _parse_vcm_flags(flags: list[dict[str, Any]]) -> tuple[set[Decimal], bool]:
    """Parse affected numeric magnitudes from ``VALUE_CONTEXT_MISMATCH`` flags.

    Returns ``(affected_abs_decimals, has_unlocalizable_flag)``. If any
    ``VALUE_CONTEXT_MISMATCH`` flag cannot be reliably localized to concrete
    Decimal magnitudes, ``has_unlocalizable_flag`` is ``True``.
    """
    affected: set[Decimal] = set()
    unlocalizable = False
    for flag in flags:
        if flag.get("code") != "VALUE_CONTEXT_MISMATCH":
            continue
        msg = str(flag.get("message") or "")
        match = re.search(r"value\(s\)\s*\[([^\]]+)\]", msg)
        if not match:
            unlocalizable = True
            continue
        raw_items = [item.strip().strip("'\"") for item in match.group(1).split(",") if item.strip()]
        parsed_any = False
        for item in raw_items:
            try:
                affected.add(abs(Decimal(item)))
                parsed_any = True
            except Exception:
                unlocalizable = True
        if not parsed_any:
            unlocalizable = True
    return affected, unlocalizable


def _verify_unit_traceability(
    decisions: list[FieldDecision],
    verified_pages: dict[str, VerifiedEvidencePage],
) -> list[str]:
    """Verify every applied unit and recorded span maps verbatim to its cited page."""
    errors: list[str] = []
    for d in decisions:
        if d.decision != "applied":
            continue
        if not d.evidence_id or d.evidence_id not in verified_pages:
            errors.append(f"traceability_invariant_failed:missing_page:{d.field_id}")
            continue
        body = verified_pages[d.evidence_id].body
        if not d.evidence_offsets or len(d.evidence_offsets) != 2:
            errors.append(f"traceability_invariant_failed:missing_value_offsets:{d.field_id}")
            continue
        es, ee = d.evidence_offsets
        if not (0 <= es < ee <= len(body)):
            errors.append(f"traceability_invariant_failed:invalid_value_offsets:{d.field_id}")

        for span_name, span_val, span_off in (
            ("label", d.label_span, d.label_offsets),
            ("amount", d.amount_span, d.amount_offsets),
            ("period", d.period_span, d.period_offsets),
            ("context", d.context_source_span, d.context_source_offsets),
        ):
            if span_val is not None:
                if not span_off or len(span_off) != 2:
                    errors.append(f"traceability_invariant_failed:missing_{span_name}_offsets:{d.field_id}")
                else:
                    xs, xe = span_off
                    if not (0 <= xs < xe <= len(body)) or body[xs:xe] != span_val:
                        errors.append(f"traceability_invariant_failed:{span_name}_slice_mismatch:{d.field_id}")

        if d.added_currency is not None:
            if not d.currency_source_span or not d.currency_source_offsets or len(d.currency_source_offsets) != 2:
                errors.append(f"traceability_invariant_failed:missing_currency_span:{d.field_id}")
            else:
                cs, ce = d.currency_source_offsets
                if not (0 <= cs < ce <= len(body)) or body[cs:ce] != d.currency_source_span:
                    errors.append(f"traceability_invariant_failed:currency_slice_mismatch:{d.field_id}")
                else:
                    span_toks = {tok for tok, _ in _extract_local_currencies(d.currency_source_span)}
                    if d.added_currency not in span_toks:
                        errors.append(f"traceability_invariant_failed:currency_not_in_span:{d.field_id}")

        if d.currency_inheritance_mode == "bracket_dollar_anchors":
            if d.added_currency != "$":
                errors.append(f"traceability_invariant_failed:anchor_non_dollar_currency:{d.field_id}")
            if (
                not d.anchor_above_span
                or not d.anchor_above_offsets
                or len(d.anchor_above_offsets) != 2
                or not d.anchor_below_span
                or not d.anchor_below_offsets
                or len(d.anchor_below_offsets) != 2
            ):
                errors.append(f"traceability_invariant_failed:missing_bracket_anchors:{d.field_id}")
            else:
                as0, as1 = d.anchor_above_offsets
                bs0, bs1 = d.anchor_below_offsets
                if not (0 <= as0 < as1 <= len(body)) or body[as0:as1] != d.anchor_above_span:
                    errors.append(f"traceability_invariant_failed:anchor_above_slice_mismatch:{d.field_id}")
                elif "$" not in {tok for tok, _ in _extract_local_currencies(d.anchor_above_span)}:
                    errors.append(f"traceability_invariant_failed:anchor_above_missing_dollar:{d.field_id}")
                if not (0 <= bs0 < bs1 <= len(body)) or body[bs0:bs1] != d.anchor_below_span:
                    errors.append(f"traceability_invariant_failed:anchor_below_slice_mismatch:{d.field_id}")
                elif "$" not in {tok for tok, _ in _extract_local_currencies(d.anchor_below_span)}:
                    errors.append(f"traceability_invariant_failed:anchor_below_missing_dollar:{d.field_id}")
                if (0 <= es < len(body)) and (0 <= as0 < len(body)) and (0 <= bs0 < len(body)):
                    line_a = body[:as0].count("\n")
                    line_t = body[:es].count("\n")
                    line_b = body[:bs0].count("\n")
                    if len({line_a, line_t, line_b}) != 3 or not (line_a < line_t < line_b):
                        errors.append(f"traceability_invariant_failed:anchor_row_order_invalid:{d.field_id}")

        if d.added_scale is not None:
            if not d.scale_source_span or not d.scale_source_offsets or len(d.scale_source_offsets) != 2:
                errors.append(f"traceability_invariant_failed:missing_scale_span:{d.field_id}")
            else:
                ss, se = d.scale_source_offsets
                if not (0 <= ss < se <= len(body)) or body[ss:se] != d.scale_source_span:
                    errors.append(f"traceability_invariant_failed:scale_slice_mismatch:{d.field_id}")
                else:
                    span_scls = set(_extract_local_scales(d.scale_source_span))
                    if d.added_scale not in span_scls:
                        errors.append(f"traceability_invariant_failed:scale_not_in_span:{d.field_id}")
    return errors


def _build_reconstructor_helpers() -> ReconstructorHelpers:
    return ReconstructorHelpers(
        extract_local_currencies=_extract_local_currencies,
        resolve_unique_currency=_resolve_unique_currency,
        extract_local_scales=_extract_local_scales,
        extract_label_tokens=_extract_label_tokens,
        is_noisy_ocr_line=_is_noisy_ocr_line,
        is_governing_unit_header=_is_governing_unit_header,
        classify_row_or_context=_classify_row_or_context,
        mask_date_days=_mask_date_days,
        split_md_cells_with_offsets=_split_md_cells_with_offsets,
        standalone_unit_header_token_re=_STANDALONE_UNIT_HEADER_TOKEN_RE,
        exception_per_share_re=_EXCEPTION_PER_SHARE_RE,
        exception_share_count_re=_EXCEPTION_SHARE_COUNT_RE,
        exception_percent_ratio_re=_EXCEPTION_PERCENT_RATIO_RE,
        per_share_context_re=_PER_SHARE_CONTEXT_RE,
        count_label_re=_COUNT_LABEL_RE,
        percent_or_bps_re=_PERCENT_OR_BPS_RE,
        ratio_or_multiple_re=_RATIO_OR_MULTIPLE_RE,
    )


# ---------------------------------------------------------------------------
# 5. Core E8a Entrypoint (Live Coordinator & Offline Replay)
# ---------------------------------------------------------------------------


def complete_financial_answer(
    *,
    question: str,
    answer: str | None,
    answer_status: str | None,
    cited_ids: list[str],
    citations: list[dict[str, Any]],
    prompt: str | None,
    prompt_sha256: str | None,
    evidence_pages_meta: list[dict[str, Any]],
    initial_e1_report: ValidationReport | dict[str, Any] | None = None,
    executed_route: str | None = None,
    reader_model: str | None = None,
    crops: list[Any] | None = None,
    final_answer_source: str = "reader",
    calculation_status: str = "disabled",
    enabled: bool = True,
    variant: str = "deterministic_complete",
    _recursion_guard: bool = False,
) -> CompletionResult:
    """Deterministically complete missing inline currency/scale on direct text answers."""
    if variant not in E8A_VARIANT_TO_RULE_VERSION:
        raise ValueError(
            f"Unknown E8a variant {variant!r}; expected one of {tuple(E8A_VARIANT_TO_RULE_VERSION)}."
        )
    active_rule_version = E8A_VARIANT_TO_RULE_VERSION[variant]
    use_v3_table = variant in (
        "v3a_explicit",
        "v3b_bracket_dollar",
        "v3c_contextual",
        "v3bc_bracket_and_contextual",
    )
    allow_bracket_dollar = variant in ("v3b_bracket_dollar", "v3bc_bracket_and_contextual")
    use_contextual = variant in ("v3c_contextual", "v3bc_bracket_and_contextual")

    t0 = perf_counter()
    clean_cited = list(dict.fromkeys(str(cid) for cid in cited_ids if str(cid).strip()))
    preserved_citations = [dict(c) for c in citations]

    def _passthrough(
        reason: str,
        *,
        status: str = "pass_through",
        flags_before: list[dict[str, Any]] | None = None,
    ) -> CompletionResult:
        fb = flags_before or []
        return CompletionResult(
            enabled=enabled,
            rule_version=active_rule_version,
            execution_status="skipped" if not enabled else "ok",
            completion_status="disabled" if not enabled else status,
            eligibility_reason=reason,
            original_answer=answer,
            completed_answer=None,
            delivered_answer=answer,
            answer_changed=False,
            original_evidence_ids=clean_cited,
            preserved_evidence_ids=list(clean_cited),
            citations=preserved_citations,
            numeric_invariant_passed=True,
            e1_flags_before=fb,
            e1_flags_after=list(fb),
            field_decisions=[],
            rejection_reasons=[],
            shared_validator_limitations=[],
            seconds=round(perf_counter() - t0, 6),
        )

    if not enabled:
        return _passthrough("e8a_disabled", status="disabled")

    # --- Eligibility Gates (Decision 7) ---
    if final_answer_source in ("e2", "e2_abstention") or calculation_status == "computed":
        return _passthrough("e2_candidate_bypass")

    if answer_status == "NOT_COVERED" or (isinstance(answer, str) and answer.strip() == "NOT_COVERED"):
        return _passthrough("refusal_bypass")

    if answer_status in ("invalid_citation", "invalid_response") or not clean_cited:
        return _passthrough("invalid_citation_bypass")

    if answer_status != "answered" or not isinstance(answer, str) or not answer.strip():
        return _passthrough(f"non_answered_status:{answer_status}")

    if (
        executed_route == "vision"
        or bool(crops)
        or (isinstance(reader_model, str) and "vl" in reader_model.casefold())
    ):
        return _passthrough("vision_read_bypass")

    if _CALCULATION_QUESTION_RE.search(question) or _CALCULATION_EXPR_RE.search(answer):
        return _passthrough("calculation_bypass")

    # --- Verify Reader-Visible Evidence (raises PromptIntegrityError on tampering) ---
    verified_pages = parse_and_verify_reader_visible_evidence(
        prompt=prompt,
        prompt_sha256=prompt_sha256,
        evidence_pages_meta=evidence_pages_meta,
        cited_ids=clean_cited,
    )
    ev_refs: dict[str, EvidenceRef] = {
        eid: page.to_evidence_ref() for eid, page in verified_pages.items()
    }

    # --- Initial Frozen E1 Trigger Gate ---
    if initial_e1_report is None:
        e1_before_obj = validate_financial_answer(
            question=question,
            answer=answer,
            evidence=ev_refs,
            cited_ids=clean_cited,
            enabled=True,
        )
        e1_before_dict = e1_before_obj.to_dict()
    elif isinstance(initial_e1_report, ValidationReport):
        e1_before_dict = initial_e1_report.to_dict()
    else:
        e1_before_dict = dict(initial_e1_report)

    flags_before = list(e1_before_dict.get("flags") or [])
    before_codes = {str(f.get("code")) for f in flags_before}

    if "INVALID_REFUSAL_PROTOCOL" in before_codes or "REFUSAL_WITH_CITATIONS" in before_codes:
        return _passthrough("refusal_bypass", flags_before=flags_before)
    if "UNKNOWN_EVIDENCE_ID" in before_codes or "MISSING_CITATIONS" in before_codes:
        return _passthrough("invalid_citation_bypass", flags_before=flags_before)

    # Parse ONLY cited reader-visible pages up front so we can also detect currencies
    # outside frozen E1's vocabulary (e.g. CHF, CAD, SGD, S$) without modifying E1.
    cited_entries: list[_EvidenceEntry | ReconstructedEntry] = []
    v3_entries_by_page: dict[str, list[ReconstructedEntry]] = {}
    if use_v3_table:
        rec_helpers = _build_reconstructor_helpers()
        for cid in clean_cited:
            vp = verified_pages[cid]
            page_recs = reconstruct_page_entries(
                evidence_id=vp.evidence_id,
                route_hint=vp.route_hint,
                body=vp.body,
                usable_text=vp.usable_text,
                helpers=rec_helpers,
            )
            if use_contextual:
                page_recs = apply_contextual_inheritance(
                    body=vp.body,
                    route_hint=vp.route_hint,
                    entries=page_recs,
                    helpers=rec_helpers,
                )
            v3_entries_by_page[cid] = page_recs
            cited_entries.extend(page_recs)
    else:
        for cid in clean_cited:
            cited_entries.extend(_extract_evidence_entries(verified_pages[cid]))

    has_non_frozen_e1_governing_currency = any(
        e.has_governing_unit_source
        and any(tok not in _FROZEN_E1_CURRENCY_TOKENS for tok, _ in e.currencies)
        for e in cited_entries
    )
    has_v3_table_currency_evidence = use_v3_table and any(
        (e.has_governing_unit_source and bool(e.currencies))
        or bool(getattr(e, "explicit_cell_currencies", ()))
        for e in cited_entries
    )
    has_v3_table_scale_evidence = use_v3_table and any(
        e.has_governing_unit_source and bool(e.scales)
        for e in cited_entries
    )
    answer_fields = _extract_answer_fields(answer, question)
    has_bare_monetary_field = any(
        af.quantity_class in ("monetary", "per_share") and not af.has_currency
        for af in answer_fields
    )
    has_bare_scale_field = any(
        af.quantity_class == "monetary" and not af.has_scale
        for af in answer_fields
    )
    q_has_monetary_hint = bool(_MONETARY_QUESTION_HINT_RE.search(question))
    q_is_non_monetary = bool(
        re.search(
            r"\b(?:how\s+many|number\s+of|count\s+of|stock\s+code|ticker|percentage|margin|ratio|multiple)\b",
            question,
            re.IGNORECASE,
        )
    )
    local_cur_trigger = (
        has_bare_monetary_field
        and (
            (has_non_frozen_e1_governing_currency and q_has_monetary_hint)
            or (has_v3_table_currency_evidence and not q_is_non_monetary)
        )
    )
    local_scl_trigger = (
        has_v3_table_scale_evidence
        and has_bare_scale_field
        and not q_is_non_monetary
    )

    need_currency_trigger = ("MISSING_CURRENCY" in before_codes) or local_cur_trigger
    need_scale_trigger = ("MISSING_SCALE" in before_codes) or local_scl_trigger
    activation_sources: list[str] = []
    if "MISSING_CURRENCY" in before_codes:
        activation_sources.append("e1_missing_currency")
    if "MISSING_SCALE" in before_codes:
        activation_sources.append("e1_missing_scale")
    if local_cur_trigger and "MISSING_CURRENCY" not in before_codes:
        activation_sources.append("local_currency_detector")
    if local_scl_trigger and "MISSING_SCALE" not in before_codes:
        activation_sources.append("local_scale_detector")

    if not activation_sources:
        return _passthrough("no_missing_currency_or_scale", flags_before=flags_before)

    before_vcm_mags, has_unlocalized_vcm = _parse_vcm_flags(flags_before)

    # --- Match Each Field Independently Against Cited Evidence ---
    q_label_tokens = _extract_label_tokens(question)
    field_decisions: list[FieldDecision] = []
    proposed_edits: list[tuple[int, int, str, FieldDecision, Decimal]] = []
    shared_limitations: list[str] = []
    targeted_currency_tokens: list[str] = []
    targeted_scale_tokens: list[str] = []

    for af in answer_fields:
        if af.quantity_class in ("percent", "count_or_unscaled", "ratio", "date_or_code"):
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=af.quantity_class,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=False,
                    scale_missing_detected=False,
                    currency_decision="not_needed",
                    scale_decision="not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="not_needed",
                    reason=f"excluded_quantity_class:{af.quantity_class}",
                    evidence_id=None,
                    evidence_span=None,
                    evidence_offsets=None,
                    header_span=None,
                    header_offsets=None,
                    remaining_currency_omission=False,
                    remaining_scale_omission=False,
                )
            )
            continue

        cur_missing = need_currency_trigger and not af.has_currency
        scl_missing = need_scale_trigger and not af.has_scale and af.quantity_class == "monetary"
        if not cur_missing and not scl_missing:
            if need_currency_trigger and af.has_currency:
                for tok, _ in af.local_currencies:
                    if tok not in _FROZEN_E1_CURRENCY_TOKENS:
                        shared_limitations.append(f"frozen_e1_unrecognized_currency:{tok}")
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=af.quantity_class,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=False,
                    scale_missing_detected=False,
                    currency_decision="not_needed",
                    scale_decision="not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="not_needed",
                    reason="units_already_present_or_not_triggered",
                    evidence_id=None,
                    evidence_span=None,
                    evidence_offsets=None,
                    header_span=None,
                    header_offsets=None,
                    remaining_currency_omission=False,
                    remaining_scale_omission=False,
                )
            )
            continue

        # Conservative guard: if an existing VALUE_CONTEXT_MISMATCH cannot be localized to
        # specific numeric fields, skip every field rather than guessing.
        if has_unlocalized_vcm:
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=af.quantity_class,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="unlocalized_existing_value_context_mismatch",
                    evidence_id=None,
                    evidence_span=None,
                    evidence_offsets=None,
                    header_span=None,
                    header_offsets=None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        field_in_prior_vcm = af.abs_decimal in before_vcm_mags

        # 1. Exact signed value match within cited evidence
        val_matches = [
            e for e in cited_entries if e.decimal == af.decimal and not e.is_percent
        ]
        if not val_matches:
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=af.quantity_class,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="no_exact_signed_value_match_in_cited_evidence",
                    evidence_id=None,
                    evidence_span=None,
                    evidence_offsets=None,
                    header_span=None,
                    header_offsets=None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        # 2. Period column narrowing (strict when field has prior VALUE_CONTEXT_MISMATCH
        #    or when V3 table reconstruction detected uncertain alignment).
        candidates = val_matches
        if use_v3_table:
            aligned_vals = [e for e in candidates if not getattr(e, "alignment_uncertain", False)]
            if not aligned_vals:
                field_decisions.append(
                    FieldDecision(
                        field_id=af.field_id,
                        numeric_raw=af.numeric_raw,
                        quantity_class=af.quantity_class,
                        before=af.numeric_raw,
                        after=af.numeric_raw,
                        answer_span=[af.start, af.end],
                        currency_missing_detected=cur_missing,
                        scale_missing_detected=scl_missing,
                        currency_decision="skipped" if cur_missing else "not_needed",
                        scale_decision="skipped" if scl_missing else "not_needed",
                        added_currency=None,
                        added_scale=None,
                        decision="skipped",
                        reason="uncertain_table_column_alignment",
                        evidence_id=candidates[0].evidence_id,
                        evidence_span=candidates[0].evidence_span,
                        evidence_offsets=list(candidates[0].evidence_offsets),
                        header_span=candidates[0].header_span,
                        header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                        remaining_currency_omission=cur_missing,
                        remaining_scale_omission=scl_missing,
                    )
                )
                continue
            candidates = aligned_vals

        if af.periods:
            p_matches = [
                e for e in candidates if e.periods and set(e.periods).intersection(af.periods)
            ]
            if p_matches:
                candidates = p_matches
            elif field_in_prior_vcm:
                candidates = []
            else:
                candidates = [e for e in candidates if not e.periods]
        if not candidates:
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=af.quantity_class,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="existing_value_context_mismatch_period_mismatch" if field_in_prior_vcm else "period_column_mismatch",
                    evidence_id=None,
                    evidence_span=None,
                    evidence_offsets=None,
                    header_span=None,
                    header_offsets=None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        # 2b. Subcolumn disambiguation in V3 (skip competing subcolumns when unnamed)
        if use_v3_table and len(candidates) > 1:
            subcol_sets = {getattr(e, "subcolumn_tokens", frozenset()) for e in candidates}
            non_empty_subcols = {s for s in subcol_sets if s}
            if len(non_empty_subcols) > 1:
                sub_claim = [
                    e for e in candidates
                    if getattr(e, "subcolumn_tokens", frozenset()) & af.label_tokens
                ]
                sub_q = [
                    e for e in candidates
                    if getattr(e, "subcolumn_tokens", frozenset()) & q_label_tokens
                ]
                if sub_claim:
                    candidates = sub_claim
                elif sub_q:
                    candidates = sub_q
                else:
                    field_decisions.append(
                        FieldDecision(
                            field_id=af.field_id,
                            numeric_raw=af.numeric_raw,
                            quantity_class=af.quantity_class,
                            before=af.numeric_raw,
                            after=af.numeric_raw,
                            answer_span=[af.start, af.end],
                            currency_missing_detected=cur_missing,
                            scale_missing_detected=scl_missing,
                            currency_decision="skipped" if cur_missing else "not_needed",
                            scale_decision="skipped" if scl_missing else "not_needed",
                            added_currency=None,
                            added_scale=None,
                            decision="skipped",
                            reason="ambiguous_competing_subcolumns",
                            evidence_id=candidates[0].evidence_id,
                            evidence_span=candidates[0].evidence_span,
                            evidence_offsets=list(candidates[0].evidence_offsets),
                            header_span=candidates[0].header_span,
                            header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                            remaining_currency_omission=cur_missing,
                            remaining_scale_omission=scl_missing,
                        )
                    )
                    continue

        # 3. Label overlap narrowing (claim labels first, then question labels)
        if len(candidates) > 1 and af.label_tokens:
            ov = [len(e.label_tokens & af.label_tokens) for e in candidates]
            max_ov = max(ov)
            if max_ov > 0:
                candidates = [e for e, score in zip(candidates, ov, strict=True) if score == max_ov]
        if len(candidates) > 1 and q_label_tokens:
            ov_q = [len(e.label_tokens & q_label_tokens) for e in candidates]
            max_q = max(ov_q)
            if max_q > 0:
                candidates = [e for e, score in zip(candidates, ov_q, strict=True) if score == max_q]

        # When a field is affected by prior VALUE_CONTEXT_MISMATCH, require strict unique
        # direct label+period evidence alignment; otherwise skip conservatively.
        if field_in_prior_vcm:
            direct_label_ok = (not af.label_tokens) or bool(candidates[0].label_tokens & af.label_tokens)
            if len(candidates) != 1 or not direct_label_ok:
                field_decisions.append(
                    FieldDecision(
                        field_id=af.field_id,
                        numeric_raw=af.numeric_raw,
                        quantity_class=af.quantity_class,
                        before=af.numeric_raw,
                        after=af.numeric_raw,
                        answer_span=[af.start, af.end],
                        currency_missing_detected=cur_missing,
                        scale_missing_detected=scl_missing,
                        currency_decision="skipped" if cur_missing else "not_needed",
                        scale_decision="skipped" if scl_missing else "not_needed",
                        added_currency=None,
                        added_scale=None,
                        decision="skipped",
                        reason="existing_value_context_mismatch_unlocalized",
                        evidence_id=candidates[0].evidence_id,
                        evidence_span=candidates[0].evidence_span,
                        evidence_offsets=list(candidates[0].evidence_offsets),
                        header_span=candidates[0].header_span,
                        header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                        remaining_currency_omission=cur_missing,
                        remaining_scale_omission=scl_missing,
                    )
                )
                continue

        # 4. Safety checks on narrowed candidates
        if any(e.header_noisy_ocr for e in candidates):
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=af.quantity_class,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="ambiguous_noisy_ocr_header",
                    evidence_id=candidates[0].evidence_id,
                    evidence_span=candidates[0].evidence_span,
                    evidence_offsets=list(candidates[0].evidence_offsets),
                    header_span=candidates[0].header_span,
                    header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        if any(e.header_conflicting for e in candidates):
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=af.quantity_class,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="conflicting_governing_header",
                    evidence_id=candidates[0].evidence_id,
                    evidence_span=candidates[0].evidence_span,
                    evidence_offsets=list(candidates[0].evidence_offsets),
                    header_span=candidates[0].header_span,
                    header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        ev_classes = {e.quantity_class for e in candidates}
        if len(ev_classes) > 1:
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class="unknown",
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason=f"ambiguous_repeated_value_classes:{sorted(ev_classes)}",
                    evidence_id=candidates[0].evidence_id,
                    evidence_span=candidates[0].evidence_span,
                    evidence_offsets=list(candidates[0].evidence_offsets),
                    header_span=candidates[0].header_span,
                    header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        matched_qclass = next(iter(ev_classes))
        effective_qclass = (
            "per_share"
            if (af.quantity_class == "per_share" or matched_qclass == "per_share")
            else matched_qclass
        )
        if effective_qclass in ("percent", "count_or_unscaled", "ratio", "date_or_code"):
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=effective_qclass,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=False,
                    scale_missing_detected=False,
                    currency_decision="not_needed",
                    scale_decision="not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="not_needed",
                    reason=f"evidence_non_monetary:{effective_qclass}",
                    evidence_id=candidates[0].evidence_id,
                    evidence_span=candidates[0].evidence_span,
                    evidence_offsets=list(candidates[0].evidence_offsets),
                    header_span=candidates[0].header_span,
                    header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                    remaining_currency_omission=False,
                    remaining_scale_omission=False,
                )
            )
            continue

        if effective_qclass == "per_share":
            scl_missing = False

        # V3-B ONLY: check strict bracketed literal '$' anchor eligibility when explicit currency is absent
        bracket_anchors: tuple[tuple[str, tuple[int, int]], tuple[str, tuple[int, int]]] | None = None
        if (
            allow_bracket_dollar
            and cur_missing
            and len(candidates) == 1
            and isinstance(candidates[0], ReconstructedEntry)
            and not candidates[0].currencies
        ):
            page_recs = v3_entries_by_page.get(candidates[0].evidence_id, [])
            bracket_anchors = resolve_bracketed_dollar_anchors(candidates[0], page_recs)

        if not any(e.has_governing_unit_source for e in candidates) and bracket_anchors is None:
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=effective_qclass,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="no_governing_unit_header_or_cell_evidence",
                    evidence_id=candidates[0].evidence_id,
                    evidence_span=candidates[0].evidence_span,
                    evidence_offsets=list(candidates[0].evidence_offsets),
                    header_span=None,
                    header_offsets=None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        all_cur_pairs = [pair for e in candidates for pair in e.currencies]
        resolved_cur, cur_conflict = _resolve_unique_currency(all_cur_pairs)
        all_scales = list(dict.fromkeys(s for e in candidates for s in e.scales))
        scl_conflict = len(all_scales) > 1

        if len(candidates) > 1:
            per_cand_curs = {
                _resolve_unique_currency(list(e.currencies))[0] for e in candidates
            }
            per_cand_scls = {tuple(e.scales) for e in candidates}
            if len(per_cand_curs) > 1 or len(per_cand_scls) > 1:
                field_decisions.append(
                    FieldDecision(
                        field_id=af.field_id,
                        numeric_raw=af.numeric_raw,
                        quantity_class=effective_qclass,
                        before=af.numeric_raw,
                        after=af.numeric_raw,
                        answer_span=[af.start, af.end],
                        currency_missing_detected=cur_missing,
                        scale_missing_detected=scl_missing,
                        currency_decision="skipped" if cur_missing else "not_needed",
                        scale_decision="skipped" if scl_missing else "not_needed",
                        added_currency=None,
                        added_scale=None,
                        decision="skipped",
                        reason="ambiguous_repeated_value_conflicting_units",
                        evidence_id=candidates[0].evidence_id,
                        evidence_span=candidates[0].evidence_span,
                        evidence_offsets=list(candidates[0].evidence_offsets),
                        header_span=candidates[0].header_span,
                        header_offsets=list(candidates[0].header_offsets) if candidates[0].header_offsets else None,
                        remaining_currency_omission=cur_missing,
                        remaining_scale_omission=scl_missing,
                    )
                )
                continue

        add_cur: str | None = None
        cur_dec = "not_needed"
        cur_skip_reason: str | None = None
        cur_inh_mode: str | None = None
        anchor_above_span: str | None = None
        anchor_above_offsets: list[int] | None = None
        anchor_below_span: str | None = None
        anchor_below_offsets: list[int] | None = None
        eff_cur_src_span: str | None = None
        eff_cur_src_off: list[int] | None = None

        primary = candidates[0]
        if cur_missing:
            if cur_conflict:
                cur_dec = "skipped"
                cur_skip_reason = "conflicting_currencies_in_evidence"
            elif resolved_cur is not None:
                add_cur = resolved_cur
                cur_dec = "applied"
                cur_inh_mode = getattr(primary, "contextual_currency_mode", None) or "explicit"
                eff_cur_src_span = primary.currency_source_span
                eff_cur_src_off = (
                    list(primary.currency_source_offsets)
                    if primary.currency_source_offsets is not None
                    else None
                )
            elif bracket_anchors is not None:
                (a_span, a_off), (b_span, b_off) = bracket_anchors
                add_cur = "$"
                cur_dec = "applied"
                cur_inh_mode = "bracket_dollar_anchors"
                eff_cur_src_span = a_span
                eff_cur_src_off = list(a_off)
                anchor_above_span = a_span
                anchor_above_offsets = list(a_off)
                anchor_below_span = b_span
                anchor_below_offsets = list(b_off)
            else:
                cur_dec = "skipped"
                cur_skip_reason = "no_governing_currency_in_evidence"

        add_scl: str | None = None
        scl_dec = "not_needed"
        scl_skip_reason: str | None = None
        if scl_missing:
            if scl_conflict:
                scl_dec = "skipped"
                scl_skip_reason = "conflicting_scales_in_evidence"
            elif not all_scales:
                scl_dec = "skipped"
                scl_skip_reason = "no_governing_scale_in_evidence"
            else:
                add_scl = all_scales[0]
                scl_dec = "applied"

        prim_label_span = getattr(primary, "label_span", None)
        prim_label_off = getattr(primary, "label_offsets", None)
        prim_amt_span = getattr(primary, "amount_span", None)
        prim_amt_off = getattr(primary, "amount_offsets", None)
        prim_per_span = getattr(primary, "period_span", None)
        prim_per_off = getattr(primary, "period_offsets", None)

        if add_cur is None and add_scl is None:
            skip_reasons = [r for r in (cur_skip_reason, scl_skip_reason) if r]
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=effective_qclass,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision=cur_dec,
                    scale_decision=scl_dec,
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="; ".join(skip_reasons) or "unresolvable_unit",
                    evidence_id=primary.evidence_id,
                    evidence_span=primary.evidence_span,
                    evidence_offsets=list(primary.evidence_offsets),
                    header_span=primary.header_span,
                    header_offsets=list(primary.header_offsets) if primary.header_offsets else None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                    label_span=prim_label_span,
                    label_offsets=list(prim_label_off) if prim_label_off else None,
                    amount_span=prim_amt_span,
                    amount_offsets=list(prim_amt_off) if prim_amt_off else None,
                    period_span=prim_per_span,
                    period_offsets=list(prim_per_off) if prim_per_off else None,
                )
            )
            continue

        if (af.start > 0 and answer[af.start - 1] in {"/", ":"} and not answer[af.start - 1].isspace()) or (
            af.end < len(answer) and answer[af.end] in {"/", "_"}
        ):
            field_decisions.append(
                FieldDecision(
                    field_id=af.field_id,
                    numeric_raw=af.numeric_raw,
                    quantity_class=effective_qclass,
                    before=af.numeric_raw,
                    after=af.numeric_raw,
                    answer_span=[af.start, af.end],
                    currency_missing_detected=cur_missing,
                    scale_missing_detected=scl_missing,
                    currency_decision="skipped" if cur_missing else "not_needed",
                    scale_decision="skipped" if scl_missing else "not_needed",
                    added_currency=None,
                    added_scale=None,
                    decision="skipped",
                    reason="syntax_boundary_unsafe",
                    evidence_id=primary.evidence_id,
                    evidence_span=primary.evidence_span,
                    evidence_offsets=list(primary.evidence_offsets),
                    header_span=primary.header_span,
                    header_offsets=list(primary.header_offsets) if primary.header_offsets else None,
                    remaining_currency_omission=cur_missing,
                    remaining_scale_omission=scl_missing,
                )
            )
            continue

        formatted = _format_inline_amount(
            af.numeric_raw,
            add_currency=add_cur,
            add_scale=add_scl,
        )
        if add_cur is not None:
            targeted_currency_tokens.append(add_cur)
            if add_cur not in _FROZEN_E1_CURRENCY_TOKENS:
                shared_limitations.append(f"frozen_e1_unrecognized_currency:{add_cur}")
        if add_scl is not None:
            targeted_scale_tokens.append(add_scl)

        if cur_inh_mode == "bracket_dollar_anchors" and use_contextual and (
            getattr(primary, "contextual_scale_mode", None) is not None
        ):
            edit_reason = "bracket_dollar_and_contextual_resolved"
        elif cur_inh_mode == "bracket_dollar_anchors":
            edit_reason = "bracket_dollar_anchors_resolved"
        elif use_contextual and (
            getattr(primary, "contextual_currency_mode", None) is not None
            or getattr(primary, "contextual_scale_mode", None) is not None
            or getattr(primary, "contextual_period_mode", None) is not None
        ):
            edit_reason = "contextual_declaration_resolved"
        else:
            edit_reason = "governed_unit_resolved"

        scl_inh_mode: str | None = None
        if use_contextual and add_scl is not None:
            scl_inh_mode = getattr(primary, "contextual_scale_mode", None) or "explicit"
        per_inh_mode: str | None = (
            getattr(primary, "contextual_period_mode", None) if use_contextual else None
        )
        ctx_src_span = getattr(primary, "context_source_span", None) if use_contextual else None
        ctx_src_off_raw = getattr(primary, "context_source_offsets", None) if use_contextual else None
        ctx_scope = getattr(primary, "context_scope", None) if use_contextual else None

        fd = FieldDecision(
            field_id=af.field_id,
            numeric_raw=af.numeric_raw,
            quantity_class=effective_qclass,
            before=af.numeric_raw,
            after=formatted,
            answer_span=[af.start, af.end],
            currency_missing_detected=cur_missing,
            scale_missing_detected=scl_missing,
            currency_decision=cur_dec,
            scale_decision=scl_dec,
            added_currency=add_cur,
            added_scale=add_scl,
            decision="applied",
            reason=edit_reason,
            evidence_id=primary.evidence_id,
            evidence_span=primary.evidence_span,
            evidence_offsets=list(primary.evidence_offsets),
            header_span=primary.header_span or eff_cur_src_span,
            header_offsets=(
                list(primary.header_offsets)
                if primary.header_offsets
                else (list(eff_cur_src_off) if eff_cur_src_off else None)
            ),
            currency_source_span=eff_cur_src_span if add_cur is not None else None,
            currency_source_offsets=eff_cur_src_off if add_cur is not None else None,
            scale_source_span=primary.scale_source_span if add_scl is not None else None,
            scale_source_offsets=(
                list(primary.scale_source_offsets)
                if (add_scl is not None and primary.scale_source_offsets is not None)
                else None
            ),
            remaining_currency_omission=bool(cur_missing and add_cur is None),
            remaining_scale_omission=bool(scl_missing and add_scl is None),
            label_span=prim_label_span,
            label_offsets=list(prim_label_off) if prim_label_off else None,
            amount_span=prim_amt_span,
            amount_offsets=list(prim_amt_off) if prim_amt_off else None,
            period_span=prim_per_span,
            period_offsets=list(prim_per_off) if prim_per_off else None,
            currency_inheritance_mode=cur_inh_mode,
            anchor_above_span=anchor_above_span,
            anchor_above_offsets=anchor_above_offsets,
            anchor_below_span=anchor_below_span,
            anchor_below_offsets=anchor_below_offsets,
            scale_inheritance_mode=scl_inh_mode,
            period_inheritance_mode=per_inh_mode,
            context_source_span=ctx_src_span,
            context_source_offsets=list(ctx_src_off_raw) if ctx_src_off_raw is not None else None,
            context_scope=ctx_scope,
        )
        field_decisions.append(fd)
        proposed_edits.append((af.start, af.end, formatted, fd, af.abs_decimal))

    if not proposed_edits:
        any_skipped = any(d.decision == "skipped" for d in field_decisions)
        rem_cur = sum(1 for d in field_decisions if d.remaining_currency_omission)
        rem_scl = sum(1 for d in field_decisions if d.remaining_scale_omission)
        return CompletionResult(
            enabled=True,
            rule_version=active_rule_version,
            execution_status="ok",
            completion_status="skipped" if any_skipped else "pass_through",
            eligibility_reason="no_safe_field_edits" if any_skipped else "no_eligible_omissions",
            original_answer=answer,
            completed_answer=None,
            delivered_answer=answer,
            answer_changed=False,
            original_evidence_ids=clean_cited,
            preserved_evidence_ids=list(clean_cited),
            citations=preserved_citations,
            numeric_invariant_passed=True,
            e1_flags_before=flags_before,
            e1_flags_after=list(flags_before),
            activation_sources=activation_sources,
            remaining_currency_omission_count=rem_cur,
            remaining_scale_omission_count=rem_scl,
            field_decisions=field_decisions,
            rejection_reasons=[],
            shared_validator_limitations=list(dict.fromkeys(shared_limitations)),
            seconds=round(perf_counter() - t0, 6),
        )

    # --- Apply Edits & Verify Hard Invariants (Reject Whole Edit on Any Failure) ---
    rejection_reasons: list[str] = []
    sorted_edits = sorted(proposed_edits, key=lambda item: item[0])
    for i in range(1, len(sorted_edits)):
        if sorted_edits[i][0] < sorted_edits[i - 1][1]:
            rejection_reasons.append("conflicting_overlapping_edit_spans")
            break

    # Invariant 0: Verbatim traceability of every added currency and scale to cited body
    trace_errors = _verify_unit_traceability(field_decisions, verified_pages)
    if trace_errors:
        rejection_reasons.extend(trace_errors)

    candidate_answer = answer
    if not rejection_reasons:
        for s_pos, e_pos, repl, _, _ in reversed(sorted_edits):
            candidate_answer = candidate_answer[:s_pos] + repl + candidate_answer[e_pos:]

    # Invariant 1: Exact numerical literals, signs, percents, years preserved
    numeric_ok = _numeric_signature(candidate_answer) == _numeric_signature(answer)
    if not numeric_ok:
        rejection_reasons.append("numeric_preservation_invariant_failed")

    # Invariant 2: Dates / periods preserved identically
    if extract_periods(candidate_answer) != extract_periods(answer):
        rejection_reasons.append("period_preservation_invariant_failed")

    # Invariant 3: Post-E8a frozen E1 recheck — zero NEW errors AND no unresolved
    # VALUE_CONTEXT_MISMATCH on any edited field.
    e1_after_report = validate_financial_answer(
        question=question,
        answer=candidate_answer,
        evidence=ev_refs,
        cited_ids=clean_cited,
        enabled=True,
    )
    e1_after_dict = e1_after_report.to_dict()
    flags_after = list(e1_after_dict.get("flags") or [])

    before_error_keys = {
        (f.get("code"), f.get("field")) for f in flags_before if f.get("severity") == "error"
    }
    after_error_keys = {
        (f.get("code"), f.get("field")) for f in flags_after if f.get("severity") == "error"
    }
    new_errors = after_error_keys - before_error_keys
    if new_errors:
        rejection_reasons.append(f"new_e1_validation_errors:{sorted(new_errors)}")

    after_vcm_mags, after_has_unlocalized_vcm = _parse_vcm_flags(flags_after)
    if after_has_unlocalized_vcm:
        rejection_reasons.append("unlocalized_value_context_mismatch_after_edit")
    new_vcm_mags = after_vcm_mags - before_vcm_mags
    if new_vcm_mags:
        rejection_reasons.append(
            f"new_value_context_mismatch_introduced:{sorted(str(v) for v in new_vcm_mags)}"
        )
    for _, _, _, edited_fd, edited_abs in sorted_edits:
        if edited_abs in after_vcm_mags:
            rejection_reasons.append(
                f"unresolved_value_context_mismatch_on_edited_field:{edited_fd.field_id}"
            )

    # Invariant 4: Targeted omissions resolved
    after_codes = {str(f.get("code")) for f in flags_after}
    all_cur_fields_edited = all(d.currency_decision != "skipped" for d in field_decisions)
    all_scl_fields_edited = all(d.scale_decision != "skipped" for d in field_decisions)
    if (
        targeted_currency_tokens
        and all_cur_fields_edited
        and all(tok in _FROZEN_E1_CURRENCY_TOKENS for tok in targeted_currency_tokens)
        and "MISSING_CURRENCY" in after_codes
    ):
        rejection_reasons.append("unresolved_targeted_currency_omission_in_e1")
    if (
        targeted_scale_tokens
        and all_scl_fields_edited
        and all(tok in _FROZEN_E1_SCALE_TOKENS for tok in targeted_scale_tokens)
        and "MISSING_SCALE" in after_codes
    ):
        has_per_share = any(d.quantity_class == "per_share" for d in field_decisions)
        if has_per_share:
            shared_limitations.append("frozen_e1_missing_scale_on_per_share_exception")
        else:
            rejection_reasons.append("unresolved_targeted_scale_omission_in_e1")

    if not rejection_reasons:
        post_fields = _extract_answer_fields(candidate_answer, question)
        if len(post_fields) != len(answer_fields):
            rejection_reasons.append("answer_field_count_changed_after_edit")
        else:
            for pre_d, post_f in zip(field_decisions, post_fields, strict=True):
                if pre_d.added_currency and not post_f.has_currency:
                    rejection_reasons.append(f"targeted_currency_not_visible_after_edit:{pre_d.field_id}")
                if pre_d.added_scale and not post_f.has_scale:
                    rejection_reasons.append(f"targeted_scale_not_visible_after_edit:{pre_d.field_id}")

    # Invariant 5: Idempotence check
    if not rejection_reasons and not _recursion_guard:
        second_pass = complete_financial_answer(
            question=question,
            answer=candidate_answer,
            answer_status=answer_status,
            cited_ids=clean_cited,
            citations=preserved_citations,
            prompt=prompt,
            prompt_sha256=prompt_sha256,
            evidence_pages_meta=evidence_pages_meta,
            initial_e1_report=e1_after_report,
            executed_route=executed_route,
            reader_model=reader_model,
            crops=crops,
            final_answer_source=final_answer_source,
            calculation_status=calculation_status,
            enabled=True,
            variant=variant,
            _recursion_guard=True,
        )
        if second_pass.answer_changed:
            rejection_reasons.append("idempotence_check_failed")

    if rejection_reasons:
        rejected_decisions = [
            FieldDecision(
                field_id=d.field_id,
                numeric_raw=d.numeric_raw,
                quantity_class=d.quantity_class,
                before=d.before,
                after=d.before,
                answer_span=d.answer_span,
                currency_missing_detected=d.currency_missing_detected,
                scale_missing_detected=d.scale_missing_detected,
                currency_decision="rejected" if d.currency_decision == "applied" else d.currency_decision,
                scale_decision="rejected" if d.scale_decision == "applied" else d.scale_decision,
                added_currency=None,
                added_scale=None,
                decision="rejected" if d.decision == "applied" else d.decision,
                reason="; ".join(rejection_reasons) if d.decision == "applied" else d.reason,
                evidence_id=d.evidence_id,
                evidence_span=d.evidence_span,
                evidence_offsets=d.evidence_offsets,
                header_span=d.header_span,
                header_offsets=d.header_offsets,
                currency_source_span=d.currency_source_span,
                currency_source_offsets=d.currency_source_offsets,
                scale_source_span=d.scale_source_span,
                scale_source_offsets=d.scale_source_offsets,
                remaining_currency_omission=d.currency_missing_detected,
                remaining_scale_omission=d.scale_missing_detected,
                label_span=d.label_span,
                label_offsets=d.label_offsets,
                amount_span=d.amount_span,
                amount_offsets=d.amount_offsets,
                period_span=d.period_span,
                period_offsets=d.period_offsets,
                currency_inheritance_mode=None,
                anchor_above_span=None,
                anchor_above_offsets=None,
                anchor_below_span=None,
                anchor_below_offsets=None,
            )
            for d in field_decisions
        ]
        rem_cur_rej = sum(1 for d in rejected_decisions if d.remaining_currency_omission)
        rem_scl_rej = sum(1 for d in rejected_decisions if d.remaining_scale_omission)
        return CompletionResult(
            enabled=True,
            rule_version=active_rule_version,
            execution_status="ok",
            completion_status="rejected",
            eligibility_reason="edit_rejected_safety_invariant",
            original_answer=answer,
            completed_answer=None,
            delivered_answer=answer,
            answer_changed=False,
            original_evidence_ids=clean_cited,
            preserved_evidence_ids=list(clean_cited),
            citations=preserved_citations,
            numeric_invariant_passed=numeric_ok,
            e1_flags_before=flags_before,
            e1_flags_after=list(flags_before),
            activation_sources=activation_sources,
            remaining_currency_omission_count=rem_cur_rej,
            remaining_scale_omission_count=rem_scl_rej,
            field_decisions=rejected_decisions,
            rejection_reasons=rejection_reasons,
            shared_validator_limitations=list(dict.fromkeys(shared_limitations)),
            seconds=round(perf_counter() - t0, 6),
        )

    rem_cur_final = sum(1 for d in field_decisions if d.remaining_currency_omission)
    rem_scl_final = sum(1 for d in field_decisions if d.remaining_scale_omission)
    has_unresolved = (
        rem_cur_final > 0
        or rem_scl_final > 0
        or any(d.decision == "skipped" for d in field_decisions)
    )
    final_status = "partial" if has_unresolved else "applied"
    return CompletionResult(
        enabled=True,
        rule_version=active_rule_version,
        execution_status="ok",
        completion_status=final_status,
        eligibility_reason="eligible_direct_text_read",
        original_answer=answer,
        completed_answer=candidate_answer,
        delivered_answer=candidate_answer,
        answer_changed=True,
        original_evidence_ids=clean_cited,
        preserved_evidence_ids=list(clean_cited),
        citations=preserved_citations,
        numeric_invariant_passed=True,
        e1_flags_before=flags_before,
        e1_flags_after=flags_after,
        activation_sources=activation_sources,
        remaining_currency_omission_count=rem_cur_final,
        remaining_scale_omission_count=rem_scl_final,
        field_decisions=field_decisions,
        rejection_reasons=[],
        shared_validator_limitations=list(dict.fromkeys(shared_limitations)),
        seconds=round(perf_counter() - t0, 6),
    )
