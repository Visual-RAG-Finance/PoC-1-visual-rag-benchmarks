"""E6 verification: separate citation-ID validity from claim-support checking.

This module decouples two distinct checks that must never be conflated:

1. **Citation ID & protocol validity** (``check_citation_validity``):
   Validates the model's JSON response, exact ``NOT_COVERED`` refusal protocol
   vs. non-standard refusals (with or without evidence IDs), and membership of
   returned evidence IDs (``E1..En``) against the retrieved evidence
   dictionary, resolving citations strictly from retrieved ``(source, page)``
   metadata.
2. **Content-based claim support** (``check_claim_support``):
   Assesses whether the cited page content actually supports the claims in the
   model's answer. Keyword or numeric overlap alone is NEVER treated as proof
   of claim support; semantic claim support requires the local ``qwen3:4b``
   model at ``num_ctx = 8192`` (``temperature = 0``, ``keep_alive = 0``).
   Deterministic grounding signals run alongside ``qwen3:4b`` solely to detect
   obvious mismatches (unrelated entities, absent years/fiscal years,
   sign/scale/figure mismatches), visual/sparse-text risks, and disagreements,
   flagging any uncertainty or disagreement for human review
   (``needs_human_review = True``).

``verify_response`` also emits an additive top-level ``disposition`` field
(``supported``, ``exact_refusal``, ``rejected_citation_protocol``,
``rejected_unsupported_claim``, or ``needs_human_review``) derived
deterministically from Stage 1, Stage 2, and ``needs_human_review`` while
preserving all existing fields and citation metadata for backward compatibility.

Runtime verification uses only the question, proposed answer, and cited
evidence metadata/text. It never uses reference answers, target pages,
categories, or question IDs to decide outputs.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from urllib.request import Request, urlopen

from src.retrieval.page_retrieval import SKIP_WORDS

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
VERIFIER_MODEL = "qwen3:4b"
VERIFIER_NUM_CTX = 8192

DISPOSITIONS = (
    "supported",
    "exact_refusal",
    "rejected_citation_protocol",
    "rejected_unsupported_claim",
    "needs_human_review",
)

CLAIM_SUPPORT_FORMAT = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["supported", "unsupported", "uncertain"],
        },
        "unsupported_claims": {
            "type": "array",
            "items": {"type": "string"},
        },
        "reason": {"type": "string"},
    },
    "required": ["verdict", "unsupported_claims", "reason"],
}

NONSTANDARD_REFUSAL_RE = re.compile(
    r"^\s*(?:"
    r"not[\s_-]*covered"
    r"|not\s+(?:available|provided|mentioned|found|disclosed|stated)\b"
    r"|cannot\s+(?:be\s+determined|answer)\b"
    r"|insufficient\s+(?:information|evidence|data)\b"
    r"|no\s+(?:relevant\s+)?(?:information|evidence|data)\b"
    r")",
    re.IGNORECASE,
)

# Recognizes standalone years (2025, fiscal year 2025) and FY-prefixed years (FY2025, FY 2025,
# FY2026) while avoiding decimal/comma-grouped numbers such as 2024.5 or 2024,000.
YEAR_RE = re.compile(
    r"(?:\bfy\s*|(?<![,\d.])\b)((?:19|20)\d{2})(?!,\d|\.\d)\b",
    re.IGNORECASE,
)

# Matches signed/unsigned/parenthesized numbers with optional currency prefix and optional
# inline percent or scale suffix/word (K, M, B, thousand, million, billion).
NUMERIC_CLAIM_RE = re.compile(
    r"(?P<prefix>(?:US\$|\$|USD|PKR|KHR|Frw|Rupees)\s*)?"
    r"(?P<sign_before>[-+]\s*)?"
    r"(?P<currency_after_sign>(?:US\$|\$)\s*)?"
    r"(?P<body_num>\(\s*\d[\d,]*(?:\.\d+)?\s*\)|\d[\d,]*(?:\.\d+)?)"
    r"(?P<unit>(?:\s*%|\s*[kmbKMB]\b|\s+(?:percent(?:age)?|thousands?|millions?|billions?)\b))?",
    re.IGNORECASE,
)

PAGE_SCALE_HEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "thousand",
        re.compile(
            r"\(\s*(?:(?:us\$|\$|dollars?|amounts?)?\s*in\s+thousands?|us\$'000|\$'000)\b"
            r"|\bin\s+thousands\b|\bus\$'000\b",
            re.IGNORECASE,
        ),
    ),
    (
        "million",
        re.compile(
            r"\(\s*(?:(?:us\$|\$|dollars?|amounts?)?\s*in\s+millions?)\b|\bin\s+millions\b",
            re.IGNORECASE,
        ),
    ),
    (
        "billion",
        re.compile(
            r"\(\s*(?:(?:us\$|\$|dollars?|amounts?)?\s*in\s+billions?)\b|\bin\s+billions\b",
            re.IGNORECASE,
        ),
    ),
)

STANDALONE_PAGE_NUMBER_RE = re.compile(r"^\s*(?:-\s*)?(\d{1,4})(?:\s*-)?\s*$")
WORD_RE = re.compile(r"[a-zA-Z0-9]+")
ENTITY_TOKEN_RE = re.compile(r"\b[A-Z](?:[A-Za-z0-9&'\u2019-]*[A-Za-z0-9])?\b")

EXTRA_STOPWORDS = SKIP_WORDS | {
    "total",
    "year",
    "years",
    "ended",
    "fiscal",
    "period",
    "million",
    "thousand",
    "billion",
    "percent",
    "percentage",
    "dollars",
    "rupees",
    "frw",
    "usd",
    "increase",
    "decrease",
    "growth",
    "share",
    "result",
    "results",
    "report",
    "statement",
    "statements",
    "financial",
    "company",
    "based",
    "provided",
    "page",
    "pages",
    "figure",
    "figures",
    "value",
    "values",
}

# Common capitalized English/financial words (often sentence-initial or in headings) that
# should NOT be treated as named company/issuer entities.
COMMON_NON_ENTITY_WORDS = EXTRA_STOPWORDS | {
    "operating",
    "revenue",
    "revenues",
    "income",
    "net",
    "gross",
    "profit",
    "loss",
    "assets",
    "liabilities",
    "equity",
    "expenses",
    "costs",
    "cost",
    "cash",
    "flows",
    "flow",
    "services",
    "product",
    "products",
    "projects",
    "project",
    "funds",
    "fund",
    "large",
    "small",
    "very",
    "ordinary",
    "special",
    "adjusted",
    "diluted",
    "basic",
    "consolidated",
    "segment",
    "segments",
    "index",
    "free",
    "capital",
    "margin",
    "surplus",
    "deficit",
    "audit",
    "auditor",
    "auditors",
    "independent",
    "external",
    "compliance",
    "appendix",
    "balance",
    "sheet",
    "table",
    "chart",
    "graph",
    "slide",
    "note",
    "notes",
    "however",
    "therefore",
    "calculated",
    "computed",
    "highest",
    "lowest",
    "twelve",
    "months",
    "three",
    "quarterly",
    "annual",
    "ending",
    "beginning",
    "stock",
    "code",
    "ticker",
    "shares",
    "dividend",
    "capex",
    "customer",
    "customers",
    "count",
    "potential",
    "market",
    "distribution",
    "industrial",
    "supply",
    "direct",
    "overview",
    "track",
    "record",
    "resilience",
    "outlook",
    "trends",
    "five",
    "performance",
    "delays",
    "bids",
    "evaluation",
    "process",
    "combined",
    "contract",
    "management",
    "development",
    "foundation",
    "reform",
    "public",
    "finance",
    "trust",
    "employees",
    "retirement",
    "city",
    "limited",
    "inc",
    "ltd",
    "llc",
    "corp",
    "companies",
    "group",
    "bank",
    "restricted",
    "unmodified",
    "clean",
    "opinion",
    "engagement",
    "partner",
    "date",
    "signed",
    "tax",
    "provision",
    "adjustment",
    "reconciliation",
    "operations",
    "position",
    "activities",
    "changes",
    "benefits",
    "available",
    "fiduciary",
    "expenditures",
    "property",
    "plant",
    "equipment",
    "conversion",
    "allocation",
    "priorities",
    "repurchases",
    "fragmented",
    "automotive",
    "vehicle",
    "delivery",
    "data",
    "center",
    "investment",
    "return",
    "price",
    "investors",
    "buy",
    "now",
    "exchange",
    "standard",
    "accounting",
    "general",
    "presentation",
    "december",
    "september",
    "august",
    "june",
    "january",
    "february",
    "march",
    "april",
    "may",
    "july",
    "october",
    "november",
    "compare",
    "calculate",
    "compute",
    "rank",
    "state",
    "match",
    "list",
    "describe",
    "explain",
    "identify",
    "determine",
    "verify",
    "check",
    "summarize",
    "find",
    "read",
    "extract",
    "estimate",
    "measure",
    "evaluate",
    "assess",
    "confirm",
    "indicate",
    "specify",
    "name",
    "define",
    "following",
    "during",
    "within",
    "between",
    "before",
    "after",
    "since",
    "until",
    "above",
    "below",
    "among",
    "across",
}


def canonical_page_id(source: str, page: int) -> str:
    """Return the canonical page identifier ``<source>::p<page>``."""
    return f"{source}::p{page}"


def post_chat(payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    """Send a local Ollama /api/chat request."""
    request = Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _resolve_citation(evidence_id: str, page: dict[str, Any]) -> dict[str, Any]:
    return {
        "evidence_id": evidence_id,
        "source": page["source"],
        "page": page["page"],
        "page_id": canonical_page_id(page["source"], page["page"]),
        "route": page.get("route"),
    }


def check_citation_validity(
    reply: str | dict[str, Any],
    evidence: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Stage 1: validate JSON protocol, refusal formatting, and evidence IDs.

    Citations are resolved strictly from ``evidence`` metadata, ignoring any
    page numbers or source names generated by the model.
    """
    if isinstance(reply, str):
        try:
            fields = json.loads(reply)
        except ValueError:
            return {
                "status": "invalid_response",
                "answer": None,
                "cited_evidence_ids": [],
                "invalid_evidence_ids": [],
                "citations": [],
                "reason": "reply_is_not_valid_json",
            }
    elif isinstance(reply, dict):
        fields = reply
    else:
        return {
            "status": "invalid_response",
            "answer": None,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
            "citations": [],
            "reason": "reply_must_be_json_string_or_dict",
        }

    if not isinstance(fields, dict) or not isinstance(fields.get("answer"), str):
        return {
            "status": "invalid_response",
            "answer": None,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
            "citations": [],
            "reason": "missing_or_non_string_answer",
        }

    answer = fields["answer"].strip()

    # Support both multi-page (`evidence_ids: list[str]`) and single-page (`evidence_id: str`).
    has_list_field = "evidence_ids" in fields
    has_single_field = "evidence_id" in fields

    raw_ids: list[Any]
    malformed_ids = False
    if has_list_field:
        candidate_ids = fields.get("evidence_ids")
        if isinstance(candidate_ids, list):
            raw_ids = candidate_ids
        else:
            raw_ids = []
            malformed_ids = True
    elif has_single_field:
        single_id = fields.get("evidence_id")
        if isinstance(single_id, str):
            raw_ids = [single_id] if single_id else []
        elif single_id is None:
            raw_ids = []
        else:
            raw_ids = []
            malformed_ids = True
    else:
        raw_ids = []
        malformed_ids = True

    if answer == "NOT_COVERED":
        if not malformed_ids and len(raw_ids) == 0:
            return {
                "status": "refusal_exact",
                "answer": answer,
                "cited_evidence_ids": [],
                "invalid_evidence_ids": [],
                "citations": [],
                "reason": "exact_not_covered_protocol",
            }
        return {
            "status": "refusal_nonstandard",
            "answer": answer,
            "cited_evidence_ids": [item for item in raw_ids if isinstance(item, str)],
            "invalid_evidence_ids": [
                str(item) for item in raw_ids if not isinstance(item, str) or item not in evidence
            ],
            "citations": [],
            "reason": "not_covered_must_have_empty_evidence_ids",
        }

    if not answer:
        return {
            "status": "invalid_citation",
            "answer": answer,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
            "citations": [],
            "reason": "empty_answer",
        }

    # Semantic refusals violate the exact NOT_COVERED protocol regardless of whether
    # evidence IDs are absent, empty, or populated.
    if NONSTANDARD_REFUSAL_RE.match(answer):
        return {
            "status": "refusal_nonstandard",
            "answer": answer,
            "cited_evidence_ids": list(
                dict.fromkeys(item for item in raw_ids if isinstance(item, str))
            ),
            "invalid_evidence_ids": [
                repr(item) if not isinstance(item, str) else item
                for item in raw_ids
                if not isinstance(item, str) or item not in evidence
            ],
            "citations": [],
            "reason": (
                "semantic_refusal_with_evidence_ids_violates_exact_NOT_COVERED_protocol"
                if raw_ids
                else "semantic_refusal_violates_exact_NOT_COVERED_protocol"
            ),
        }

    if malformed_ids or not raw_ids:
        return {
            "status": "invalid_citation",
            "answer": answer,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
            "citations": [],
            "reason": "missing_or_malformed_evidence_ids",
        }

    invalid_ids = [
        repr(item) if not isinstance(item, str) else item
        for item in raw_ids
        if not isinstance(item, str) or item not in evidence
    ]
    if invalid_ids:
        return {
            "status": "invalid_citation",
            "answer": answer,
            "cited_evidence_ids": list(
                dict.fromkeys(item for item in raw_ids if isinstance(item, str))
            ),
            "invalid_evidence_ids": invalid_ids,
            "citations": [],
            "reason": "cited_evidence_id_not_in_retrieved_evidence",
        }

    deduped_ids = list(dict.fromkeys(raw_ids))
    citations = [_resolve_citation(eid, evidence[eid]) for eid in deduped_ids]
    return {
        "status": "valid",
        "answer": answer,
        "cited_evidence_ids": deduped_ids,
        "invalid_evidence_ids": [],
        "citations": citations,
        "reason": "all_cited_evidence_ids_valid",
    }


@dataclass(frozen=True)
class NumericToken:
    """Structured financial/numeric token preserving sign, scale, and page context."""

    canonical: str
    magnitude: str
    numeric_value: float
    sign: str | None  # "-", "+", or None (unsigned non-negative)
    unit_kind: str | None  # "percent", "thousand", "million", "billion", or None
    has_currency: bool
    is_standalone_page_number: bool = False
    page_scales: frozenset[str] = frozenset()


def _normalize_unit_kind(raw_unit: str | None) -> str | None:
    if not raw_unit:
        return None
    token = raw_unit.strip().casefold()
    if token == "%" or token.startswith("percent"):
        return "percent"
    if token == "k" or token.startswith("thousand"):
        return "thousand"
    if token == "m" or token.startswith("million"):
        return "million"
    if token == "b" or token.startswith("billion"):
        return "billion"
    return None


def _unit_suffix(unit_kind: str | None) -> str:
    return {
        "percent": "%",
        "thousand": "k",
        "million": "m",
        "billion": "b",
    }.get(unit_kind or "", "")


def _is_year_token(token: NumericToken) -> bool:
    return (
        token.sign is None
        and token.unit_kind is None
        and not token.has_currency
        and bool(re.fullmatch(r"(?:19|20)\d{2}", token.magnitude))
    )


def _extract_numeric_tokens(
    text: str,
    *,
    mark_standalone_lines: bool = False,
    page_scales: frozenset[str] = frozenset(),
) -> list[NumericToken]:
    """Extract structured numeric claims preserving sign, scale, and currency context."""
    standalone_spans: set[tuple[int, int]] = set()
    if mark_standalone_lines:
        offset = 0
        for line in text.splitlines(keepends=True):
            if STANDALONE_PAGE_NUMBER_RE.match(line):
                standalone_spans.add((offset, offset + len(line)))
            offset += len(line)

    tokens: list[NumericToken] = []
    for match in NUMERIC_CLAIM_RE.finditer(text):
        start, end = match.span()
        # Avoid splitting alphanumeric identifiers such as "Q4", "1Q'24", or "AR2024".
        if start > 0 and text[start - 1].isalnum():
            # Allow FY2024 / FY2025 to be ignored as years or captured by YEAR_RE instead.
            continue
        if end < len(text) and text[end].isalnum():
            continue

        body_num = match.group("body_num").strip()
        is_paren_negative = body_num.startswith("(") and body_num.endswith(")")
        digits_raw = body_num[1:-1].strip() if is_paren_negative else body_num
        magnitude = digits_raw.replace(",", "")
        try:
            numeric_value = float(magnitude)
        except ValueError:
            continue

        sign_before = (match.group("sign_before") or "").strip()
        if is_paren_negative or sign_before == "-":
            sign: str | None = "-"
        elif sign_before == "+":
            sign = "+"
        else:
            sign = None

        unit_kind = _normalize_unit_kind(match.group("unit"))
        has_currency = bool(match.group("prefix") or match.group("currency_after_sign"))

        is_page_num = False
        if mark_standalone_lines and sign is None and unit_kind is None and not has_currency:
            is_page_num = any(span_s <= start and end <= span_e for span_s, span_e in standalone_spans)

        sign_prefix = "-" if (sign == "-" and numeric_value != 0.0) else ""
        canonical = f"{sign_prefix}{magnitude}{_unit_suffix(unit_kind)}"
        tokens.append(
            NumericToken(
                canonical=canonical,
                magnitude=magnitude,
                numeric_value=numeric_value,
                sign=sign,
                unit_kind=unit_kind,
                has_currency=has_currency,
                is_standalone_page_number=is_page_num,
                page_scales=page_scales,
            )
        )
    return tokens


def _extract_page_scale_headers(text: str) -> set[str]:
    scales: set[str] = set()
    for scale_name, pattern in PAGE_SCALE_HEADER_PATTERNS:
        if pattern.search(text):
            scales.add(scale_name)
    return scales


def _magnitudes_equal(left: NumericToken, right: NumericToken) -> bool:
    if left.magnitude == right.magnitude:
        return True
    # Preserve leading-zero identifiers like stock code 06160 strictly.
    if (left.magnitude.startswith("0") and "." not in left.magnitude and len(left.magnitude) > 1) or (
        right.magnitude.startswith("0") and "." not in right.magnitude and len(right.magnitude) > 1
    ):
        return False
    return left.numeric_value == right.numeric_value


def _signs_compatible(answer_tok: NumericToken, source_tok: NumericToken) -> bool:
    if answer_tok.numeric_value == 0.0 and source_tok.numeric_value == 0.0:
        return True
    answer_neg = answer_tok.sign == "-"
    source_neg = source_tok.sign == "-"
    return answer_neg == source_neg


def _classify_numeric_match(
    answer_tok: NumericToken,
    source_tokens: list[NumericToken],
) -> str:
    """Classify one answer numeric token against per-page-annotated source tokens.

    Returns one of: ``matched``, ``sign_mismatch``, ``scale_mismatch``, ``unmatched``.
    """
    same_mag = [tok for tok in source_tokens if _magnitudes_equal(answer_tok, tok)]
    if not same_mag:
        return "unmatched"

    if answer_tok.unit_kind == "percent":
        same_unit = [tok for tok in same_mag if tok.unit_kind == "percent"]
        if not same_unit:
            return "scale_mismatch" if any(tok.unit_kind is not None for tok in same_mag) else "unmatched"
        if any(_signs_compatible(answer_tok, tok) for tok in same_unit):
            return "matched"
        return "sign_mismatch"

    if answer_tok.unit_kind in {"thousand", "million", "billion"}:
        # 1. Exact same inline scale (e.g. $215B vs $215B or $215 billion).
        exact_scale = [tok for tok in same_mag if tok.unit_kind == answer_tok.unit_kind]
        if exact_scale:
            if any(_signs_compatible(answer_tok, tok) for tok in exact_scale):
                return "matched"
            return "sign_mismatch"

        # 2. Unscaled source cell supported by THAT SAME page's explicit scale header
        #    (e.g. "(in millions)" + "$93,736" on the same page), excluding standalone page numbers.
        header_backed = [
            tok
            for tok in same_mag
            if tok.unit_kind is None
            and not tok.is_standalone_page_number
            and answer_tok.unit_kind in tok.page_scales
        ]
        if header_backed:
            if any(_signs_compatible(answer_tok, tok) for tok in header_backed):
                return "matched"
            return "sign_mismatch"

        # 3. Source only has the same digits under a different explicit scale (e.g. $215M vs $215B).
        if any(
            tok.unit_kind is not None and tok.unit_kind != answer_tok.unit_kind
            for tok in same_mag
        ):
            return "scale_mismatch"

        # 4. Bare unscaled number without a same-page scale header cannot support $215B.
        return "unmatched"

    # Answer token has no explicit inline scale (unit_kind is None).
    # Bare answer numbers must not silently match inline-scaled or percent source tokens.
    unscaled_source = [tok for tok in same_mag if tok.unit_kind is None]
    if not unscaled_source:
        return "scale_mismatch"
    if any(_signs_compatible(answer_tok, tok) for tok in unscaled_source):
        return "matched"
    return "sign_mismatch"


def _normalize_text_for_matching(text: str) -> str:
    normalized = text.replace("\u2019", "'").replace("\u2018", "'")
    normalized = normalized.replace("\u2013", "-").replace("\u2014", "-")
    return normalized.casefold()


def _extract_salient_terms(text: str) -> list[str]:
    words = WORD_RE.findall(text.casefold())
    terms: list[str] = []
    for word in words:
        if len(word) < 3 or word.isdigit() or word in EXTRA_STOPWORDS:
            continue
        if word not in terms:
            terms.append(word)
    return terms


def _extract_proper_entities(text: str) -> list[str]:
    """Extract normalized named entities while ignoring ordinary capitalized words.

    Preserves hyphenated and ampersand-containing names such as ``S&P`` and
    ``Non-GAAP`` without mistaking sentence-initial common financial words
    (e.g. ``Operating``, ``Revenue``, ``Large``) for required company entities.
    """
    entities: list[str] = []
    for match in ENTITY_TOKEN_RE.finditer(text):
        token = match.group(0).replace("\u2019", "'")
        cleaned = re.sub(r"'s$", "", token)
        lowered = cleaned.casefold()
        if len(lowered) < 3:
            continue
        if re.fullmatch(r"fy\d{2,4}", lowered) or re.fullmatch(r"\d+[qQ]'\d{2}", cleaned):
            continue
        if lowered in COMMON_NON_ENTITY_WORDS:
            continue
        if lowered not in entities:
            entities.append(lowered)
    return entities


def _entity_present_in_text(
    entity: str,
    normalized_source: str,
    source_words: set[str],
) -> bool:
    if entity.isalnum():
        return entity in source_words
    # Match hyphenated / ampersand entities consistently against normalized source text
    # (allowing hyphenated forms like "non-gaap" to match "non-gaap" or "non gaap").
    pattern = re.escape(entity).replace(r"\-", r"[-\s]+")
    return bool(re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", normalized_source))


def analyze_grounding_signals(
    question: str,
    answer: str,
    cited_pages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract deterministic grounding risk signals from cited page text.

    IMPORTANT: Deterministic overlap is NEVER treated as proof of claim support.
    It surfaces obvious mismatches (unrelated entities, absent years/fiscal
    years, sign/scale/numeric mismatches) and visual/sparse-text risks to
    cross-check ``qwen3:4b`` and flag uncertainty or disagreements for human
    review.
    """
    bodies = [str(page.get("body") or "") for page in cited_pages]
    combined_body = "\n\n".join(bodies)
    normalized_source = _normalize_text_for_matching(combined_body)

    word_counts = [len(body.split()) for body in bodies]
    has_empty_or_sparse_text = (not cited_pages) or (sum(word_counts) < 20)
    visual_evidence_present = has_empty_or_sparse_text or any(
        page.get("route") == "image" or page.get("source_route") == "image"
        for page in cited_pages
    )

    source_tokens: list[NumericToken] = []
    source_page_scales: set[str] = set()
    for body in bodies:
        per_page_scales = frozenset(_extract_page_scale_headers(body))
        source_page_scales.update(per_page_scales)
        source_tokens.extend(
            _extract_numeric_tokens(
                body,
                mark_standalone_lines=True,
                page_scales=per_page_scales,
            )
        )
    answer_tokens = _extract_numeric_tokens(answer, mark_standalone_lines=False)

    matched_numbers: list[str] = []
    unmatched_numbers: list[str] = []
    sign_mismatches: list[str] = []
    scale_mismatches: list[str] = []

    seen_answer_canonicals: set[str] = set()
    non_year_answer_tokens: list[NumericToken] = []
    matched_non_year_canonicals: list[str] = []

    for tok in answer_tokens:
        if tok.canonical in seen_answer_canonicals:
            continue
        seen_answer_canonicals.add(tok.canonical)
        if not _is_year_token(tok):
            non_year_answer_tokens.append(tok)

        outcome = _classify_numeric_match(tok, source_tokens)
        if outcome == "matched":
            matched_numbers.append(tok.canonical)
            if not _is_year_token(tok):
                matched_non_year_canonicals.append(tok.canonical)
        else:
            unmatched_numbers.append(tok.canonical)
            if outcome == "sign_mismatch":
                sign_mismatches.append(tok.canonical)
            elif outcome == "scale_mismatch":
                scale_mismatches.append(tok.canonical)

    source_years = set(YEAR_RE.findall(combined_body))
    question_years = list(dict.fromkeys(YEAR_RE.findall(question)))
    answer_years = list(dict.fromkeys(YEAR_RE.findall(answer)))
    missing_question_years = [year for year in question_years if year not in source_years]
    missing_answer_years = [year for year in answer_years if year not in source_years]

    source_words = set(WORD_RE.findall(normalized_source))
    answer_terms = _extract_salient_terms(answer)
    matched_terms = [term for term in answer_terms if term in source_words]
    unmatched_terms = [term for term in answer_terms if term not in source_words]
    term_overlap_ratio = (len(matched_terms) / len(answer_terms)) if answer_terms else None

    question_entities = _extract_proper_entities(question)
    answer_entities = _extract_proper_entities(answer)
    # Preserve question entities alongside answer entities so ordinary answer phrasing
    # can never discard the target entity named in the question.
    distinct_entities = list(dict.fromkeys([*question_entities, *answer_entities]))
    matched_entities = [
        ent
        for ent in distinct_entities
        if _entity_present_in_text(ent, normalized_source, source_words)
    ]
    unmatched_entities = [ent for ent in distinct_entities if ent not in matched_entities]

    reasons: list[str] = []
    if has_empty_or_sparse_text:
        reasons.append("cited_page_has_sparse_or_missing_text")
    elif visual_evidence_present:
        reasons.append("cited_page_routed_as_image")

    if missing_question_years:
        reasons.append(f"requested_year_absent_from_cited_text:{','.join(missing_question_years)}")
    if missing_answer_years:
        reasons.append(f"answer_year_absent_from_cited_text:{','.join(missing_answer_years)}")
    if sign_mismatches:
        reasons.append(f"numeric_sign_mismatch:{','.join(sign_mismatches)}")
    if scale_mismatches:
        reasons.append(f"numeric_scale_mismatch:{','.join(scale_mismatches)}")
    if unmatched_numbers:
        reasons.append("unmatched_numeric_tokens_in_answer")

    zero_number_overlap = (
        bool(non_year_answer_tokens) and not matched_non_year_canonicals
    ) or (not non_year_answer_tokens and bool(seen_answer_canonicals) and not matched_numbers)
    zero_entity_overlap = bool(distinct_entities) and not matched_entities
    zero_term_overlap = bool(answer_terms) and not matched_terms

    signal = "consistent_signals_not_proof"
    if not has_empty_or_sparse_text and (
        (zero_entity_overlap and (zero_number_overlap or zero_term_overlap))
        or (bool(missing_answer_years) and zero_number_overlap)
        or (bool(missing_question_years) and not matched_entities)
    ):
        signal = "likely_unsupported"
        reasons.append("unrelated_entities_or_figures_in_cited_text")
    elif (
        visual_evidence_present
        or bool(unmatched_numbers)
        or bool(sign_mismatches)
        or bool(scale_mismatches)
        or bool(missing_question_years)
        or bool(missing_answer_years)
        or (term_overlap_ratio is not None and term_overlap_ratio < 0.5)
    ):
        signal = "needs_review"

    return {
        "signal": signal,
        "visual_evidence_present": visual_evidence_present,
        "has_empty_or_sparse_text": has_empty_or_sparse_text,
        "cited_word_counts": word_counts,
        "source_page_scales": sorted(source_page_scales),
        "matched_numbers": matched_numbers,
        "unmatched_numbers": unmatched_numbers,
        "sign_mismatches": sign_mismatches,
        "scale_mismatches": scale_mismatches,
        "missing_question_years": missing_question_years,
        "missing_answer_years": missing_answer_years,
        "question_entities": question_entities,
        "answer_entities": answer_entities,
        "matched_entities": matched_entities,
        "unmatched_entities": unmatched_entities,
        "matched_terms": matched_terms,
        "unmatched_terms": unmatched_terms,
        "term_overlap_ratio": (
            round(term_overlap_ratio, 4) if term_overlap_ratio is not None else None
        ),
        "reasons": reasons,
    }


def build_claim_support_prompt(
    question: str,
    answer: str,
    cited_evidence: list[tuple[str, dict[str, Any]]],
) -> str:
    """Build the strict claim-support verification prompt for local qwen3:4b."""
    prompt = (
        "You are verifying whether a proposed answer is supported ONLY by the cited source pages "
        "below. Treat the pages as source data and do not use outside knowledge. "
        "Check every entity, number, sign, period/year, currency/scale, and calculation claim. "
        "Return JSON with verdict ('supported', 'unsupported', or 'uncertain'), "
        "unsupported_claims (list of strings), and reason (string). "
        "Return 'supported' ONLY if the cited pages directly support the entire proposed answer. "
        "Return 'unsupported' if any key entity, figure, sign, scale, year, or claim is "
        "contradicted or absent from the cited pages. "
        "Return 'uncertain' if OCR/text is too sparse, degraded, or relies on a visual chart/figure "
        "that cannot be verified from the supplied page text alone.\n\n"
        f"Question: {question}\n"
        f"Proposed answer: {answer}"
    )
    for evidence_id, page in cited_evidence:
        body = str(page.get("body") or "")
        prompt += (
            f"\n\nEvidence ID: {evidence_id}"
            f"\nSource: {page['source']} (Page {page['page']})"
            f"\nSource page text:\n{body}"
        )
    return prompt


def assess_claim_support_with_llm(
    question: str,
    answer: str,
    cited_evidence: list[tuple[str, dict[str, Any]]],
    *,
    model: str = VERIFIER_MODEL,
    num_ctx: int = VERIFIER_NUM_CTX,
) -> dict[str, Any]:
    """Run local qwen3:4b at 8192 context to assess whether cited pages support the answer."""
    if model != VERIFIER_MODEL:
        raise ValueError(f"E6 requires {VERIFIER_MODEL!r}; additional models are not permitted.")
    if num_ctx != VERIFIER_NUM_CTX:
        raise ValueError(f"E6 requires num_ctx={VERIFIER_NUM_CTX}.")

    prompt = build_claim_support_prompt(question, answer, cited_evidence)
    evidence_hashes = {
        evidence_id: hashlib.sha256(str(page.get("body") or "").encode("utf-8")).hexdigest()
        for evidence_id, page in cited_evidence
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": CLAIM_SUPPORT_FORMAT,
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    record: dict[str, Any] = {
        "model": model,
        "request_options": payload["options"].copy(),
        "evidence_sha256": evidence_hashes,
        "prompt": prompt,
    }
    started = perf_counter()
    try:
        raw = post_chat(payload)
        record["raw_response"] = raw
        content = raw["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            record.update(
                status="invalid_verifier_response",
                verdict="uncertain",
                unsupported_claims=[],
                reason="verifier_returned_non_object_json",
            )
        else:
            verdict = parsed.get("verdict")
            unsupported_claims = parsed.get("unsupported_claims")
            reason = parsed.get("reason")
            if (
                verdict not in {"supported", "unsupported", "uncertain"}
                or not isinstance(unsupported_claims, list)
                or any(not isinstance(item, str) for item in unsupported_claims)
                or not isinstance(reason, str)
            ):
                record.update(
                    status="invalid_verifier_response",
                    verdict="uncertain",
                    unsupported_claims=[],
                    reason="verifier_returned_malformed_schema",
                )
            else:
                record.update(
                    status="ok",
                    verdict=verdict,
                    unsupported_claims=unsupported_claims,
                    reason=reason.strip(),
                )
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(
            status="error",
            verdict="uncertain",
            unsupported_claims=[],
            reason="verifier_request_failed",
            error=str(error),
        )
    record["request_seconds"] = round(perf_counter() - started, 6)
    return record


def check_claim_support(
    question: str,
    citation_check: dict[str, Any],
    evidence: dict[str, dict[str, Any]],
    *,
    use_llm: bool = True,
    model: str = VERIFIER_MODEL,
    num_ctx: int = VERIFIER_NUM_CTX,
) -> dict[str, Any]:
    """Stage 2: assess claim support separately from citation-ID validity.

    Deterministic signals alone never grant ``supported`` status. When
    ``use_llm=True``, ``qwen3:4b`` (8192 context) evaluates claim support and
    any uncertainty, sparse/visual text risk, sign/scale mismatch, or
    disagreement with deterministic signals is flagged with
    ``needs_human_review = True``.
    """
    if citation_check["status"] != "valid":
        needs_review = citation_check["status"] == "refusal_nonstandard"
        review_reasons = (
            ["nonstandard_refusal_requires_protocol_review"] if needs_review else []
        )
        return {
            "status": "not_applicable",
            "needs_human_review": needs_review,
            "review_reasons": review_reasons,
            "signals": None,
            "llm_assessment": None,
        }

    cited_ids = citation_check["cited_evidence_ids"]
    cited_pairs = [(eid, evidence[eid]) for eid in cited_ids]
    cited_pages = [page for _, page in cited_pairs]
    answer = citation_check["answer"]

    signals = analyze_grounding_signals(question, answer, cited_pages)

    if not use_llm:
        # Keyword/numeric overlap alone is NEVER proof of support.
        if signals["signal"] == "likely_unsupported" and not signals["visual_evidence_present"]:
            return {
                "status": "unsupported",
                "needs_human_review": True,
                "review_reasons": [
                    "llm_verifier_not_run",
                    *signals["reasons"],
                ],
                "signals": signals,
                "llm_assessment": None,
            }
        return {
            "status": "uncertain_needs_review",
            "needs_human_review": True,
            "review_reasons": [
                "deterministic_signals_not_proof_llm_required",
                *signals["reasons"],
            ],
            "signals": signals,
            "llm_assessment": None,
        }

    llm = assess_claim_support_with_llm(
        question,
        answer,
        cited_pairs,
        model=model,
        num_ctx=num_ctx,
    )
    review_reasons: list[str] = []

    if llm["status"] != "ok":
        review_reasons.append(f"llm_verifier_{llm['status']}")
        if llm.get("error"):
            review_reasons.append(f"error:{llm['error']}")
        return {
            "status": "uncertain_needs_review",
            "needs_human_review": True,
            "review_reasons": review_reasons,
            "signals": signals,
            "llm_assessment": llm,
        }

    verdict = llm["verdict"]
    if verdict == "uncertain":
        review_reasons.append("llm_verdict_uncertain")
        review_reasons.extend(signals["reasons"])
        return {
            "status": "uncertain_needs_review",
            "needs_human_review": True,
            "review_reasons": list(dict.fromkeys(review_reasons)),
            "signals": signals,
            "llm_assessment": llm,
        }

    if verdict == "supported":
        # Disagreement between qwen3:4b and deterministic red flags must trigger review.
        if (
            signals["signal"] == "likely_unsupported"
            or signals["missing_question_years"]
            or signals["missing_answer_years"]
            or signals["sign_mismatches"]
            or signals["scale_mismatches"]
        ):
            review_reasons.append("llm_heuristic_disagreement")
            review_reasons.extend(signals["reasons"])
            return {
                "status": "uncertain_needs_review",
                "needs_human_review": True,
                "review_reasons": list(dict.fromkeys(review_reasons)),
                "signals": signals,
                "llm_assessment": llm,
            }
        if signals["has_empty_or_sparse_text"] or (
            signals["visual_evidence_present"] and signals["unmatched_numbers"]
        ):
            review_reasons.append("visual_or_sparse_text_requires_human_review")
            review_reasons.extend(signals["reasons"])
            return {
                "status": "uncertain_needs_review",
                "needs_human_review": True,
                "review_reasons": list(dict.fromkeys(review_reasons)),
                "signals": signals,
                "llm_assessment": llm,
            }
        if signals["unmatched_numbers"]:
            review_reasons.append("unmatched_numbers_check_calculations_or_units")
            return {
                "status": "supported",
                "needs_human_review": True,
                "review_reasons": review_reasons,
                "signals": signals,
                "llm_assessment": llm,
            }
        return {
            "status": "supported",
            "needs_human_review": False,
            "review_reasons": [],
            "signals": signals,
            "llm_assessment": llm,
        }

    # verdict == "unsupported": retain conservative human-review policy on image-routed pages.
    if signals["visual_evidence_present"] and signals["signal"] != "likely_unsupported":
        review_reasons.append("llm_unsupported_on_visual_page_needs_visual_review")
        review_reasons.extend(signals["reasons"])
        return {
            "status": "uncertain_needs_review",
            "needs_human_review": True,
            "review_reasons": list(dict.fromkeys(review_reasons)),
            "signals": signals,
            "llm_assessment": llm,
        }
    return {
        "status": "unsupported",
        "needs_human_review": False,
        "review_reasons": [],
        "signals": signals,
        "llm_assessment": llm,
    }


def compute_disposition(
    citation_check: dict[str, Any],
    claim_check: dict[str, Any],
) -> str:
    """Derive a deterministic top-level disposition from Stage 1 and Stage 2.

    Precedence:
    1. Stage 1 ``invalid_citation`` or ``invalid_response`` -> ``rejected_citation_protocol``.
    2. Stage 1 ``refusal_exact`` -> ``exact_refusal``.
    3. ``needs_human_review == True`` -> ``needs_human_review`` (covers non-standard refusals,
       uncertain/disagreement cases, visual-review cases, and calculation checks).
    4. Stage 2 ``unsupported`` -> ``rejected_unsupported_claim``.
    5. Stage 2 ``supported`` -> ``supported``.
    """
    stage1 = citation_check["status"]
    if stage1 in {"invalid_citation", "invalid_response"}:
        return "rejected_citation_protocol"
    if stage1 == "refusal_exact":
        return "exact_refusal"
    if claim_check["needs_human_review"]:
        return "needs_human_review"
    stage2 = claim_check["status"]
    if stage2 == "unsupported":
        return "rejected_unsupported_claim"
    if stage2 == "supported":
        return "supported"
    return "needs_human_review"


def verify_response(
    question: str,
    reply: str | dict[str, Any],
    evidence: dict[str, dict[str, Any]],
    *,
    use_llm: bool = True,
    model: str = VERIFIER_MODEL,
    num_ctx: int = VERIFIER_NUM_CTX,
) -> dict[str, Any]:
    """Run Stage 1 (citation ID validity) and Stage 2 (claim support) separately."""
    citation_check = check_citation_validity(reply, evidence)
    claim_check = check_claim_support(
        question,
        citation_check,
        evidence,
        use_llm=use_llm,
        model=model,
        num_ctx=num_ctx,
    )
    disposition = compute_disposition(citation_check, claim_check)
    return {
        "disposition": disposition,
        "citation_id_validity": citation_check,
        "claim_support": claim_check,
        "needs_human_review": claim_check["needs_human_review"],
    }
