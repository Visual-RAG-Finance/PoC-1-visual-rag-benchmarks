"""E1: Non-mutating financial field validator against metadata-grounded evidence."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any

from src.finance.types import (
    CURRENCY_ALIASES,
    SCALE_ALIASES,
    EvidenceRef,
    extract_currencies,
    extract_numeric_mentions,
    extract_periods,
    extract_scales,
    normalize_evidence_map,
    normalize_period,
)

_MONETARY_QUESTION_RE = re.compile(
    r"\b(?:revenue|revenues|sales|income|profit|loss|eps|assets|liabilities|equity|"
    r"expenses?|expenditures?|cash|flow|fcf|surplus|deficit|funds?|margin|dividend|"
    r"capex|capital|amount|price|cost|costs|position|budget|variance|salary|pay|"
    r"growth|increase|decrease|currency|scale|dollar|dollars|rupees|frw|riels?|"
    r"usd|pkr|rwf|khr|eur|gbp|hkd)\b",
    re.IGNORECASE,
)
_CALCULATION_QUESTION_RE = re.compile(
    r"\b(?:calculate|compute|margin|growth|yoy|year-over-year|share\s+of|percentage|"
    r"combined|total\s+of|sum|difference|variance|increase|decrease|ratio)\b",
    re.IGNORECASE,
)
_SEMANTIC_REFUSAL_RE = re.compile(
    r"\b(?:not\s+covered|cannot\s+be\s+determined|not\s+supported\s+by\s+the|"
    r"not\s+provided\s+in\s+the|insufficient\s+(?:data|evidence)|"
    r"does\s+not\s+(?:contain|state|specify|include)\s+(?:the|any))\b",
    re.IGNORECASE,
)
_NEGATIVE_CONTEXT_RE = re.compile(
    r"\b(?:negative|loss|deficit|decrease|outflow|outflows|used\s+in|"
    r"expenditure|minus|less|decline|drop|steepest\s+negative)\b",
    re.IGNORECASE,
)
_EXPLICIT_CONVERSION_RE = re.compile(
    r"(?:=|equivalent\s+to|converted\s+(?:to|from)|i\.e\.|or\s+(?:about\s+)?[$€£¥]?[\d,.]+)",
    re.IGNORECASE,
)
_PERIOD_ASK_RE = re.compile(
    r"\b(?:which\s+(?:fiscal\s+)?year|in\s+what\s+year|which\s+(?:single\s+)?month|what\s+date)\b",
    re.IGNORECASE,
)
_MONTH_NAME_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\b",
    re.IGNORECASE,
)
_DATE_DAY_PHRASE_RE = re.compile(
    r"\b(?:(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december)\s+(?:[12]?\d|3[01])(?:st|nd|rd|th)?|"
    r"(?:[12]?\d|3[01])(?:st|nd|rd|th)?\s+(?:january|february|march|april|may|june|july|august|"
    r"september|october|november|december))\b",
    re.IGNORECASE,
)
_DUAL_UNIT_ASK_RE = re.compile(
    r"\b(?:(?:dollar|dollars|rupees|frw|riels?|amount)\s+and\s+(?:percentage|percent|%))(?!\w)",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bU\.S)(?<!\bRs)(?<!\bLtd)(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bNo)(?<!\bSt)"
    r"(?<!\d)\.(?=\s|$)|;"
)
_CONJUNCTION_SPLIT_RE = re.compile(
    r",\s+(?:while|whereas|and|but)\s+|\s+(?:while|whereas)\s+",
    re.IGNORECASE,
)
_PERIOD_OCCURRENCE_RE = re.compile(
    r"\bQ[1-4]\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|\b[1-4]Q\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|\bFY\s*['’\-]?\s*(?:19|20)?\d{2}\b"
    r"|(?<![\d.,])(?:19\d{2}|20\d{2})(?!\d)",
    re.IGNORECASE,
)
_LABEL_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "than",
        "that",
        "the",
        "their",
        "this",
        "to",
        "under",
        "was",
        "were",
        "what",
        "when",
        "which",
        "while",
        "whereas",
        "with",
        "amount",
        "amounts",
        "fiscal",
        "year",
        "ended",
        "december",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "fy",
    }
    | {tok for k in CURRENCY_ALIASES for tok in re.findall(r"[a-z]+", k)}
    | {tok for k in SCALE_ALIASES for tok in re.findall(r"[a-z]+", k)}
)


@dataclass(frozen=True)
class FinancialContextRecord:
    """Single unit/period-scoped financial evidence entry extracted from one page."""

    evidence_id: str
    periods: tuple[str, ...]
    currencies: tuple[str, ...]
    scales: tuple[str, ...]
    label_tokens: frozenset[str]
    mentions: tuple[dict[str, Any], ...]
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize context record for ValidationReport diagnostics."""
        return {
            "evidence_id": self.evidence_id,
            "periods": list(self.periods),
            "currencies": list(self.currencies),
            "scales": list(self.scales),
            "labels": sorted(self.label_tokens),
            "values": [m["raw"] for m in self.mentions],
        }


@dataclass(frozen=True)
class AnswerClaim:
    """One period/unit-scoped numeric claim parsed from the model answer."""

    text: str
    periods: tuple[str, ...]
    currencies: tuple[str, ...]
    scales: tuple[str, ...]
    label_tokens: frozenset[str]
    non_percent_mentions: tuple[dict[str, Any], ...]
    percent_mentions: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ValidationFlag:
    """Single validation issue detected without mutating the model answer."""

    code: str
    severity: str
    field: str
    message: str
    evidence_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize flag to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ValidationReport:
    """Complete E1 validation output preserving the original answer verbatim."""

    enabled: bool
    status: str
    passed: bool | None
    answer_unchanged: str
    resolved_citations: list[dict[str, Any]]
    detected_evidence_context: dict[str, Any]
    detected_answer_fields: dict[str, Any]
    flags: list[ValidationFlag]
    missing_fields: list[str]
    mismatches: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize validation report to a JSON-compatible dictionary."""
        payload = asdict(self)
        payload["flags"] = [flag.to_dict() for flag in self.flags]
        return payload


def _non_range_periods(periods: list[str]) -> list[str]:
    return [period for period in periods if "-" not in period]


def _mask_date_days(text: str) -> str:
    return _DATE_DAY_PHRASE_RE.sub(lambda m: " " * len(m.group(0)), text)


def _non_year_mentions(text: str) -> list[dict[str, Any]]:
    cleaned = _mask_date_days(text)
    return [m for m in extract_numeric_mentions(cleaned) if not m["is_year_like"]]


def _non_year_non_percent_mentions(text: str) -> list[dict[str, Any]]:
    cleaned = _mask_date_days(text)
    return [
        m
        for m in extract_numeric_mentions(cleaned)
        if not m["is_year_like"] and not m["is_percent"]
    ]


def _extract_label_tokens(text: str) -> frozenset[str]:
    tokens = set()
    for tok in re.findall(r"[A-Za-z]{2,}", text.casefold()):
        if tok in _LABEL_STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s"):
            tokens.add(tok[:-1])
        tokens.add(tok)
    return frozenset(tokens)


def _split_clauses(text: str) -> list[str]:
    clauses: list[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        for part in _SENTENCE_SPLIT_RE.split(stripped):
            cleaned = part.strip()
            if cleaned:
                clauses.append(cleaned)
    return clauses


def _split_by_periods(clause: str) -> list[str]:
    periods = _non_range_periods(extract_periods(clause))
    mentions = _non_year_non_percent_mentions(clause)
    if len(periods) < 2 or len(mentions) < 2:
        return [clause]

    conj_parts = [p.strip() for p in _CONJUNCTION_SPLIT_RE.split(clause) if p.strip()]
    if len(conj_parts) >= 2 and all(
        len(_non_range_periods(extract_periods(p))) <= 1 and _non_year_mentions(p)
        for p in conj_parts
    ):
        return conj_parts

    matches = list(_PERIOD_OCCURRENCE_RE.finditer(clause))
    distinct_matches: list[re.Match[str]] = []
    seen_norm: set[str] = set()
    for m in matches:
        norm = normalize_period(m.group(0))
        if norm and norm not in seen_norm:
            seen_norm.add(norm)
            distinct_matches.append(m)
    if len(distinct_matches) >= 2:
        start_spans = [
            clause[distinct_matches[i].start() : (
                distinct_matches[i + 1].start()
                if i + 1 < len(distinct_matches)
                else len(clause)
            )].strip()
            for i in range(len(distinct_matches))
        ]
        if all(_non_year_mentions(span) for span in start_spans):
            return start_spans

        end_spans = [
            clause[(distinct_matches[i - 1].end() if i > 0 else 0) : distinct_matches[i].end()].strip()
            for i in range(len(distinct_matches))
        ]
        if all(_non_year_mentions(span) for span in end_spans):
            return end_spans

    return [clause]


def _split_md_cells(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _extract_evidence_contexts(scope_refs: list[EvidenceRef]) -> list[FinancialContextRecord]:
    """Extract period/unit/label-scoped numeric records from each cited evidence page."""
    records: list[FinancialContextRecord] = []
    for ref in scope_refs:
        if not ref.body:
            continue
        lines = ref.body.splitlines()
        header_periods: tuple[str, ...] = ()
        header_currencies: tuple[str, ...] = ()
        header_scales: tuple[str, ...] = ()
        pending_col_periods: tuple[str, ...] = ()

        idx = 0
        while idx < len(lines):
            raw_line = lines[idx]
            stripped = raw_line.strip()
            if not stripped:
                idx += 1
                continue

            # Markdown table block
            if (
                "|" in stripped
                and idx + 1 < len(lines)
                and _MD_TABLE_SEP_RE.match(lines[idx + 1].strip())
            ):
                headers = _split_md_cells(stripped)
                col_periods = [tuple(_non_range_periods(extract_periods(h))) for h in headers]
                col_currencies = [tuple(extract_currencies(h)) for h in headers]
                col_scales = [
                    tuple(s for s in extract_scales(h) if s != "units") for h in headers
                ]
                idx += 2
                while idx < len(lines):
                    row_line = lines[idx].strip()
                    if not row_line or "|" not in row_line:
                        break
                    cells = _split_md_cells(row_line)
                    row_label_text = cells[0] if cells else ""
                    row_label_tokens = _extract_label_tokens(row_label_text)
                    row_periods = tuple(_non_range_periods(extract_periods(row_label_text)))
                    row_currencies = tuple(extract_currencies(row_label_text))
                    row_scales = tuple(
                        s for s in extract_scales(row_label_text) if s != "units"
                    )
                    for col_idx, cell_text in enumerate(cells):
                        cell_mentions = _non_year_mentions(cell_text)
                        if not cell_mentions:
                            continue
                        cp = col_periods[col_idx] if col_idx < len(col_periods) else ()
                        cc = col_currencies[col_idx] if col_idx < len(col_currencies) else ()
                        cs = col_scales[col_idx] if col_idx < len(col_scales) else ()

                        eff_periods = (
                            tuple(_non_range_periods(extract_periods(cell_text)))
                            or cp
                            or row_periods
                            or header_periods
                        )
                        eff_currencies = (
                            tuple(extract_currencies(cell_text))
                            or cc
                            or row_currencies
                            or header_currencies
                        )
                        eff_scales = (
                            tuple(s for s in extract_scales(cell_text) if s != "units")
                            or cs
                            or row_scales
                            or header_scales
                        )
                        records.append(
                            FinancialContextRecord(
                                evidence_id=ref.id,
                                periods=eff_periods,
                                currencies=eff_currencies,
                                scales=eff_scales,
                                label_tokens=row_label_tokens | _extract_label_tokens(cell_text),
                                mentions=tuple(cell_mentions),
                                text=f"{row_label_text} | {headers[col_idx] if col_idx < len(headers) else ''} | {cell_text}",
                            )
                        )
                    idx += 1
                pending_col_periods = ()
                continue

            # Plain-text clauses on this line
            for clause in _SENTENCE_SPLIT_RE.split(stripped):
                clause_clean = clause.strip()
                if not clause_clean:
                    continue
                clause_mentions = _non_year_non_percent_mentions(clause_clean)
                clause_all_mentions = _non_year_mentions(clause_clean)
                clause_periods = tuple(_non_range_periods(extract_periods(clause_clean)))
                clause_currencies = tuple(extract_currencies(clause_clean))
                clause_scales = tuple(
                    s for s in extract_scales(clause_clean) if s != "units"
                )

                if not clause_mentions and not clause_all_mentions:
                    # Header-only clause updates page/section defaults without emitting values.
                    if clause_periods:
                        header_periods = clause_periods
                        pending_col_periods = (
                            clause_periods if len(clause_periods) >= 2 else ()
                        )
                    if clause_currencies:
                        header_currencies = clause_currencies
                    if clause_scales:
                        header_scales = clause_scales
                    continue

                # Multi-column plain-text table row aligned with pending column periods
                if (
                    pending_col_periods
                    and not clause_periods
                    and len(clause_mentions) == len(pending_col_periods)
                    and re.search(r"[A-Za-z]{2,}", clause_clean)
                ):
                    eff_currencies = clause_currencies or header_currencies
                    eff_scales = clause_scales or header_scales
                    row_labels = _extract_label_tokens(clause_clean)
                    for col_period, mention in zip(
                        pending_col_periods, clause_mentions, strict=True
                    ):
                        records.append(
                            FinancialContextRecord(
                                evidence_id=ref.id,
                                periods=(col_period,),
                                currencies=eff_currencies,
                                scales=eff_scales,
                                label_tokens=row_labels,
                                mentions=(mention,),
                                text=clause_clean,
                            )
                        )
                    continue

                for span in _split_by_periods(clause_clean):
                    span_mentions = _non_year_mentions(span)
                    if not span_mentions:
                        continue
                    span_periods = tuple(_non_range_periods(extract_periods(span)))
                    span_currencies = tuple(extract_currencies(span))
                    span_scales = tuple(s for s in extract_scales(span) if s != "units")
                    eff_periods = span_periods or clause_periods or header_periods
                    eff_currencies = span_currencies or clause_currencies or header_currencies
                    eff_scales = span_scales or clause_scales or header_scales
                    records.append(
                        FinancialContextRecord(
                            evidence_id=ref.id,
                            periods=eff_periods,
                            currencies=eff_currencies,
                            scales=eff_scales,
                            label_tokens=_extract_label_tokens(span),
                            mentions=tuple(span_mentions),
                            text=span,
                        )
                    )
            idx += 1
    return records


def _extract_answer_claims(answer: str, q_single_periods: list[str]) -> list[AnswerClaim]:
    """Split the model answer into period/unit-scoped numeric claims."""
    answer_periods_all = _non_range_periods(extract_periods(answer))
    fallback_periods: tuple[str, ...] = ()
    if len(answer_periods_all) == 1:
        fallback_periods = (answer_periods_all[0],)
    elif not answer_periods_all and len(q_single_periods) == 1:
        fallback_periods = (q_single_periods[0],)

    claims: list[AnswerClaim] = []
    for clause in _split_clauses(answer):
        clause_periods = tuple(_non_range_periods(extract_periods(clause)))
        clause_currencies = tuple(extract_currencies(clause))
        clause_scales = tuple(s for s in extract_scales(clause) if s != "units")
        for span in _split_by_periods(clause):
            mentions = extract_numeric_mentions(span)
            non_percent = tuple(
                m for m in mentions if not m["is_percent"] and not m["is_year_like"]
            )
            percent = tuple(m for m in mentions if m["is_percent"])
            if not non_percent:
                continue
            span_periods = tuple(_non_range_periods(extract_periods(span)))
            span_currencies = tuple(extract_currencies(span))
            span_scales = tuple(s for s in extract_scales(span) if s != "units")
            claims.append(
                AnswerClaim(
                    text=span,
                    periods=span_periods or clause_periods or fallback_periods,
                    currencies=span_currencies or clause_currencies,
                    scales=span_scales or clause_scales,
                    label_tokens=_extract_label_tokens(span),
                    non_percent_mentions=non_percent,
                    percent_mentions=percent,
                )
            )
    return claims


def _dedupe_preserve(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _field_present_in_answer(field_name: str, answer: str) -> bool:
    normalized_answer = " ".join(answer.casefold().split())
    cleaned = re.sub(r"\([^)]*\)", "", field_name).strip().casefold()
    if not cleaned:
        return True
    if cleaned in normalized_answer:
        return True
    tokens = [tok for tok in re.findall(r"[a-z0-9]+", cleaned) if len(tok) > 2]
    return bool(tokens) and all(tok in normalized_answer for tok in tokens)


def validate_financial_answer(
    question: str,
    answer: str,
    evidence: dict[str, EvidenceRef | dict[str, Any]] | list[EvidenceRef | dict[str, Any]],
    cited_ids: list[str] | None = None,
    *,
    requested_fields: list[str] | None = None,
    enabled: bool = True,
) -> ValidationReport:
    """Validate currency, scale, sign, period, citations, and requested fields.

    Leaves `answer` completely unchanged (`answer_unchanged`); never guesses missing units
    or rewrites model outputs.
    """
    if not enabled:
        return ValidationReport(
            enabled=False,
            status="disabled",
            passed=None,
            answer_unchanged=answer,
            resolved_citations=[],
            detected_evidence_context={},
            detected_answer_fields={},
            flags=[],
            missing_fields=[],
            mismatches=[],
        )

    evidence_map = normalize_evidence_map(evidence)
    flags: list[ValidationFlag] = []
    missing_fields: list[str] = []
    mismatches: list[str] = []

    raw_cited = list(dict.fromkeys(str(item) for item in (cited_ids or []) if str(item).strip()))
    resolved_citations: list[dict[str, Any]] = []
    cited_refs: list[EvidenceRef] = []
    unknown_ids: list[str] = []
    for ev_id in raw_cited:
        if ev_id in evidence_map:
            ref = evidence_map[ev_id]
            cited_refs.append(ref)
            resolved_citations.append(ref.to_citation())
        else:
            unknown_ids.append(ev_id)

    stripped_answer = answer.strip()
    if stripped_answer == "NOT_COVERED":
        if raw_cited:
            flags.append(
                ValidationFlag(
                    code="REFUSAL_WITH_CITATIONS",
                    severity="error",
                    field="citations",
                    message="Exact NOT_COVERED refusal must not include evidence citations.",
                    evidence_ids=raw_cited,
                )
            )
            mismatches.append("citations")
            return ValidationReport(
                enabled=True,
                status="refusal_invalid",
                passed=False,
                answer_unchanged=answer,
                resolved_citations=resolved_citations,
                detected_evidence_context={},
                detected_answer_fields={"refusal": True},
                flags=flags,
                missing_fields=missing_fields,
                mismatches=list(dict.fromkeys(mismatches)),
            )
        return ValidationReport(
            enabled=True,
            status="refusal_valid",
            passed=True,
            answer_unchanged=answer,
            resolved_citations=[],
            detected_evidence_context={},
            detected_answer_fields={"refusal": True},
            flags=[],
            missing_fields=[],
            mismatches=[],
        )

    if _SEMANTIC_REFUSAL_RE.search(stripped_answer):
        flags.append(
            ValidationFlag(
                code="INVALID_REFUSAL_PROTOCOL",
                severity="error",
                field="refusal",
                message="Semantic refusal detected instead of required exact NOT_COVERED token.",
                evidence_ids=raw_cited,
            )
        )
        mismatches.append("refusal")
        return ValidationReport(
            enabled=True,
            status="refusal_invalid",
            passed=False,
            answer_unchanged=answer,
            resolved_citations=resolved_citations,
            detected_evidence_context={},
            detected_answer_fields={"semantic_refusal": True},
            flags=flags,
            missing_fields=missing_fields,
            mismatches=list(dict.fromkeys(mismatches)),
        )

    if not raw_cited:
        flags.append(
            ValidationFlag(
                code="MISSING_CITATIONS",
                severity="error",
                field="citations",
                message="Answer has no cited evidence IDs.",
                evidence_ids=[],
            )
        )
        missing_fields.append("citations")
    if unknown_ids:
        flags.append(
            ValidationFlag(
                code="UNKNOWN_EVIDENCE_ID",
                severity="error",
                field="citations",
                message=f"Cited evidence IDs not present in retrieved evidence: {unknown_ids}",
                evidence_ids=unknown_ids,
            )
        )
        mismatches.append("citations")

    scope_refs = cited_refs if cited_refs else list(evidence_map.values())
    scope_ids = [ref.id for ref in scope_refs]
    evidence_text = "\n".join(ref.body for ref in scope_refs if ref.body)

    question_currencies = extract_currencies(question)
    evidence_currencies = extract_currencies(evidence_text)
    answer_currencies = extract_currencies(answer)

    question_scales = [s for s in extract_scales(question) if s != "units"]
    evidence_scales = [s for s in extract_scales(evidence_text) if s != "units"]
    answer_scales = [s for s in extract_scales(answer) if s != "units"]

    question_periods = extract_periods(question)
    evidence_periods = extract_periods(evidence_text)
    answer_periods = extract_periods(answer)

    answer_mentions = extract_numeric_mentions(answer)
    evidence_mentions = extract_numeric_mentions(evidence_text)
    non_percent_numbers = [
        m for m in answer_mentions if not m["is_percent"] and not m["is_year_like"]
    ]
    percent_numbers = [m for m in answer_mentions if m["is_percent"]]

    is_monetary_question = bool(_MONETARY_QUESTION_RE.search(question))
    is_calc_q = bool(_CALCULATION_QUESTION_RE.search(question))
    has_explicit_conversion = bool(_EXPLICIT_CONVERSION_RE.search(answer))

    ev_single_periods = _non_range_periods(evidence_periods)
    q_single_periods = _non_range_periods(question_periods)
    a_single_periods = _non_range_periods(answer_periods)

    evidence_contexts = _extract_evidence_contexts(scope_refs)
    answer_claims = _extract_answer_claims(answer, q_single_periods)
    q_label_tokens = _extract_label_tokens(question)

    ev_all_mags: set[Decimal] = {
        m["abs_decimal"] for m in evidence_mentions if not m["is_year_like"]
    }

    currency_applicable = bool(non_percent_numbers) and (
        bool(question_currencies)
        or bool(answer_currencies)
        or (bool(evidence_currencies) and is_monetary_question)
    )
    scale_applicable = bool(non_percent_numbers) and (
        bool(question_scales)
        or bool(answer_scales)
        or (bool(evidence_scales) and is_monetary_question)
    )

    ambiguous_detected = False

    if answer_claims:
        for claim in answer_claims:
            claim_mags = {m["abs_decimal"] for m in claim.non_percent_mentions}
            claim_currencies = list(claim.currencies) or answer_currencies
            claim_scales = list(claim.scales) or answer_scales

            # Narrow evidence context records by period -> label overlap -> value magnitude.
            candidates = evidence_contexts
            if claim.periods:
                period_matches = [
                    rec
                    for rec in candidates
                    if rec.periods and set(rec.periods).intersection(claim.periods)
                ]
                if period_matches:
                    candidates = period_matches

            if len(candidates) > 1:
                query_labels = claim.label_tokens | q_label_tokens
                if query_labels:
                    overlaps = [len(rec.label_tokens & query_labels) for rec in candidates]
                    max_ov = max(overlaps)
                    min_ov = min(overlaps)
                    if max_ov > 0 and max_ov > min_ov:
                        candidates = [
                            rec
                            for rec, ov in zip(candidates, overlaps, strict=True)
                            if ov == max_ov
                        ]

            value_matches: list[FinancialContextRecord] = []
            if not is_calc_q and candidates:
                value_matches = [
                    rec
                    for rec in candidates
                    if {m["abs_decimal"] for m in rec.mentions}.intersection(claim_mags)
                ]

            target_records = value_matches if value_matches else candidates
            target_ids = _dedupe_preserve([rec.evidence_id for rec in target_records]) or scope_ids

            target_currencies = _dedupe_preserve(
                [c for rec in target_records for c in rec.currencies]
            )
            candidate_currencies = _dedupe_preserve(
                [c for rec in candidates for c in rec.currencies]
            )
            target_scales = _dedupe_preserve(
                [s for rec in target_records for s in rec.scales]
            )
            candidate_scales = _dedupe_preserve(
                [s for rec in candidates for s in rec.scales]
            )

            # Ambiguous evidence context check (never guess when evidence conflicts).
            ambiguous_reasons: list[str] = []
            if currency_applicable:
                multi_cur_record = any(len(rec.currencies) > 1 for rec in target_records)
                effective_cur_pool = target_currencies
                if question_currencies:
                    narrowed_cur = [c for c in effective_cur_pool if c in question_currencies]
                    if narrowed_cur:
                        effective_cur_pool = narrowed_cur
                if multi_cur_record and not (
                    question_currencies and len(effective_cur_pool) == 1
                ):
                    ambiguous_reasons.append(f"conflicting currencies {target_currencies}")
                elif len(effective_cur_pool) > 1:
                    ambiguous_reasons.append(f"conflicting currencies {effective_cur_pool}")

            if scale_applicable:
                multi_scale_record = any(len(rec.scales) > 1 for rec in target_records)
                effective_scale_pool = target_scales
                if question_scales:
                    narrowed_scales = [s for s in effective_scale_pool if s in question_scales]
                    if narrowed_scales:
                        effective_scale_pool = narrowed_scales
                if multi_scale_record and not (
                    question_scales and len(effective_scale_pool) == 1
                ):
                    ambiguous_reasons.append(f"conflicting scales {target_scales}")
                elif len(effective_scale_pool) > 1:
                    ambiguous_reasons.append(f"conflicting scales {effective_scale_pool}")

            if ambiguous_reasons:
                ambiguous_detected = True
                flags.append(
                    ValidationFlag(
                        code="AMBIGUOUS_EVIDENCE_CONTEXT",
                        severity="warning",
                        field="context",
                        message=(
                            "Cited evidence has ambiguous context ("
                            + "; ".join(ambiguous_reasons)
                            + ") for the claim; refusing to guess."
                        ),
                        evidence_ids=target_ids,
                    )
                )
                mismatches.append("context")

            # 1. Currency check scoped to the matched context
            expected_claim_currencies = _dedupe_preserve(
                (target_currencies or candidate_currencies)
                if (target_currencies or candidate_currencies)
                else question_currencies
            )
            if currency_applicable:
                if expected_claim_currencies and not claim_currencies:
                    flags.append(
                        ValidationFlag(
                            code="MISSING_CURRENCY",
                            severity="error",
                            field="currency",
                            message=(
                                f"Answer states numeric values without currency; "
                                f"matched evidence context indicates {expected_claim_currencies}."
                            ),
                            evidence_ids=target_ids,
                        )
                    )
                    missing_fields.append("currency")
                elif expected_claim_currencies and claim_currencies:
                    unexpected = [
                        c for c in claim_currencies if c not in expected_claim_currencies
                    ]
                    if unexpected:
                        flags.append(
                            ValidationFlag(
                                code="CURRENCY_MISMATCH",
                                severity="error",
                                field="currency",
                                message=(
                                    f"Answer currency {unexpected} conflicts with "
                                    f"period/context currencies {expected_claim_currencies}."
                                ),
                                evidence_ids=target_ids,
                            )
                        )
                        mismatches.append("currency")

            # 2. Scale check scoped to the matched context
            expected_claim_scales = _dedupe_preserve(
                (target_scales or candidate_scales)
                if (target_scales or candidate_scales)
                else question_scales
            )
            if scale_applicable:
                if expected_claim_scales and not claim_scales:
                    flags.append(
                        ValidationFlag(
                            code="MISSING_SCALE",
                            severity="error",
                            field="scale",
                            message=(
                                f"Answer omits scale; matched evidence context indicates "
                                f"{expected_claim_scales}."
                            ),
                            evidence_ids=target_ids,
                        )
                    )
                    missing_fields.append("scale")
                elif expected_claim_scales and claim_scales:
                    unexpected_scales = [
                        s for s in claim_scales if s not in expected_claim_scales
                    ]
                    if unexpected_scales and not has_explicit_conversion:
                        flags.append(
                            ValidationFlag(
                                code="SCALE_MISMATCH",
                                severity="error",
                                field="scale",
                                message=(
                                    f"Answer scale {unexpected_scales} conflicts with "
                                    f"period/context scales {expected_claim_scales} "
                                    f"without explicit conversion."
                                ),
                                evidence_ids=target_ids,
                            )
                        )
                        mismatches.append("scale")

            # 3. Sign check scoped to the matched context
            sign_source_mentions = (
                [m for rec in target_records for m in rec.mentions]
                if target_records
                else evidence_mentions
            )
            if sign_source_mentions:
                ev_neg_mags = {
                    m["abs_decimal"]
                    for m in sign_source_mentions
                    if m["is_negative"] and not m["is_percent"] and not m["is_year_like"]
                }
                ev_pos_mags = {
                    m["abs_decimal"]
                    for m in sign_source_mentions
                    if not m["is_negative"] and not m["is_percent"] and not m["is_year_like"]
                }
                for mention in claim.non_percent_mentions:
                    mag = mention["abs_decimal"]
                    window = claim.text[
                        max(0, mention["start"] - 40) : min(len(claim.text), mention["end"] + 40)
                    ]
                    has_negative_prose = bool(_NEGATIVE_CONTEXT_RE.search(window)) or bool(
                        _NEGATIVE_CONTEXT_RE.search(answer)
                    )
                    if not mention["is_negative"] and not has_negative_prose:
                        if mag in ev_neg_mags and mag not in ev_pos_mags:
                            flags.append(
                                ValidationFlag(
                                    code="SIGN_MISMATCH",
                                    severity="error",
                                    field="sign",
                                    message=(
                                        f"Answer reports {mention['raw']} positively, whereas "
                                        f"matched evidence shows magnitude {mag} as negative."
                                    ),
                                    evidence_ids=target_ids,
                                )
                            )
                            mismatches.append("sign")
                            break
                    elif mention["is_negative"] and not is_calc_q:
                        if mag in ev_pos_mags and mag not in ev_neg_mags:
                            flags.append(
                                ValidationFlag(
                                    code="SIGN_MISMATCH",
                                    severity="error",
                                    field="sign",
                                    message=(
                                        f"Answer reports {mention['raw']} negatively, whereas "
                                        f"matched evidence shows magnitude {mag} as positive."
                                    ),
                                    evidence_ids=target_ids,
                                )
                            )
                            mismatches.append("sign")
                            break

            # 4. Context-scoped numeric value grounding check
            if (
                evidence_text
                and not is_calc_q
                and not has_explicit_conversion
                and candidates
            ):
                cand_mags = {
                    m["abs_decimal"]
                    for rec in candidates
                    for m in rec.mentions
                    if not m["is_year_like"]
                }
                if cand_mags and claim_mags and not claim_mags.intersection(cand_mags):
                    if claim_mags.intersection(ev_all_mags):
                        flags.append(
                            ValidationFlag(
                                code="VALUE_CONTEXT_MISMATCH",
                                severity="error",
                                field="value",
                                message=(
                                    f"Answer numeric value(s) {sorted(str(v) for v in claim_mags)} "
                                    f"do not match the evidence context for period(s) "
                                    f"{list(claim.periods) or q_single_periods}."
                                ),
                                evidence_ids=_dedupe_preserve(
                                    [rec.evidence_id for rec in candidates]
                                )
                                or scope_ids,
                            )
                        )
                        mismatches.append("value")
                    else:
                        flags.append(
                            ValidationFlag(
                                code="UNGROUNDED_NUMERIC_VALUE",
                                severity="warning",
                                field="grounding",
                                message=(
                                    "None of the answer's reported non-percentage numbers match "
                                    "values found in the cited evidence text."
                                ),
                                evidence_ids=target_ids,
                            )
                        )
                        mismatches.append("grounding")
    else:
        # Fallback when answer contains no non-percentage numeric values (e.g., currency/scale text-only).
        expected_currencies = _dedupe_preserve(question_currencies + evidence_currencies)
        if currency_applicable and expected_currencies and answer_currencies:
            unexpected = [c for c in answer_currencies if c not in expected_currencies]
            if unexpected:
                flags.append(
                    ValidationFlag(
                        code="CURRENCY_MISMATCH",
                        severity="error",
                        field="currency",
                        message=(
                            f"Answer currency {unexpected} conflicts with "
                            f"evidence/question currencies {expected_currencies}."
                        ),
                        evidence_ids=scope_ids,
                    )
                )
                mismatches.append("currency")

    # 4. Period check
    if evidence_text and q_single_periods:
        missing_q_periods = [p for p in q_single_periods if p not in ev_single_periods]
        if missing_q_periods:
            flags.append(
                ValidationFlag(
                    code="EVIDENCE_MISSING_REQUESTED_PERIOD",
                    severity="error",
                    field="period",
                    message=(
                        f"Requested period(s) {missing_q_periods} do not appear in "
                        f"cited evidence periods {ev_single_periods}."
                    ),
                    evidence_ids=scope_ids,
                )
            )
            mismatches.append("period")

    if evidence_text and a_single_periods:
        unsupported_a_periods = [p for p in a_single_periods if p not in ev_single_periods]
        if unsupported_a_periods:
            flags.append(
                ValidationFlag(
                    code="PERIOD_MISMATCH",
                    severity="error",
                    field="period",
                    message=(
                        f"Answer cites period(s) {unsupported_a_periods} not supported by "
                        f"cited evidence periods {ev_single_periods}."
                    ),
                    evidence_ids=scope_ids,
                )
            )
            mismatches.append("period")
        elif (
            q_single_periods
            and set(q_single_periods).issubset(ev_single_periods)
            and not set(q_single_periods).intersection(a_single_periods)
        ):
            flags.append(
                ValidationFlag(
                    code="PERIOD_MISMATCH",
                    severity="error",
                    field="period",
                    message=(
                        f"Answer cites period(s) {a_single_periods} instead of "
                        f"requested period(s) {q_single_periods}."
                    ),
                    evidence_ids=scope_ids,
                )
            )
            mismatches.append("period")

    if _PERIOD_ASK_RE.search(question) and not answer_periods and not _MONTH_NAME_RE.search(answer):
        flags.append(
            ValidationFlag(
                code="MISSING_PERIOD",
                severity="error",
                field="period",
                message="Question asks for a specific year/month/date, but answer omits a period.",
                evidence_ids=scope_ids,
            )
        )
        missing_fields.append("period")

    # 5. Requested fields & dual-unit checks
    for req_field in requested_fields or []:
        if not _field_present_in_answer(req_field, answer):
            flags.append(
                ValidationFlag(
                    code="MISSING_REQUESTED_FIELD",
                    severity="error",
                    field=req_field,
                    message=f"Requested field {req_field!r} is missing from the answer.",
                    evidence_ids=scope_ids,
                )
            )
            missing_fields.append(req_field)

    if _DUAL_UNIT_ASK_RE.search(question) and (not non_percent_numbers or not percent_numbers):
        flags.append(
            ValidationFlag(
                code="MISSING_REQUESTED_FIELD",
                severity="error",
                field="dual_units",
                message=(
                    "Question requests both monetary amount and percentage, "
                    "but answer omits one."
                ),
                evidence_ids=scope_ids,
            )
        )
        missing_fields.append("dual_units")

    if (
        evidence_text
        and non_percent_numbers
        and not is_calc_q
        and not has_explicit_conversion
        and not evidence_contexts
    ):
        ans_mags = {m["abs_decimal"] for m in non_percent_numbers}
        if ev_all_mags and ans_mags and not ans_mags.intersection(ev_all_mags):
            flags.append(
                ValidationFlag(
                    code="UNGROUNDED_NUMERIC_VALUE",
                    severity="warning",
                    field="grounding",
                    message=(
                        "None of the answer's reported non-percentage numbers match values "
                        "found in the cited evidence text."
                    ),
                    evidence_ids=scope_ids,
                )
            )
            mismatches.append("grounding")

    deduped_flags: list[ValidationFlag] = []
    seen_flag_keys: set[tuple[str, str, str]] = set()
    for flag in flags:
        key = (flag.code, flag.field, flag.message)
        if key not in seen_flag_keys:
            seen_flag_keys.add(key)
            deduped_flags.append(flag)

    passed = len(deduped_flags) == 0
    return ValidationReport(
        enabled=True,
        status="passed" if passed else "flagged",
        passed=passed,
        answer_unchanged=answer,
        resolved_citations=resolved_citations,
        detected_evidence_context={
            "evidence_ids": scope_ids,
            "currencies": evidence_currencies,
            "scales": evidence_scales,
            "periods": evidence_periods,
            "contexts": [rec.to_dict() for rec in evidence_contexts],
            "ambiguous": ambiguous_detected,
        },
        detected_answer_fields={
            "currencies": answer_currencies,
            "scales": answer_scales,
            "periods": answer_periods,
            "numeric_values": [m["raw"] for m in answer_mentions if not m["is_year_like"]],
        },
        flags=deduped_flags,
        missing_fields=list(dict.fromkeys(missing_fields)),
        mismatches=list(dict.fromkeys(mismatches)),
    )


def _extract_from_prompt(prompt: str) -> tuple[str, dict[str, str]]:
    question = ""
    bodies: dict[str, str] = {}
    q_match = re.search(r"Question:\s*(.+?)(?=\n\nEvidence ID:|\nEvidence ID:|\Z)", prompt, re.S)
    if q_match:
        question = q_match.group(1).strip()
    pattern = re.compile(
        r"Evidence ID:\s*(E\d+)\s*\nSource page text:\n(.*?)(?=\n\nEvidence ID:\s*E\d+|\Z)",
        re.S,
    )
    for match in pattern.finditer(prompt):
        bodies[match.group(1)] = match.group(2)
    return question, bodies


def audit_response_record(
    record: dict[str, Any],
    evidence_bodies: dict[str, str] | None = None,
    *,
    requested_fields: list[str] | None = None,
    enabled: bool = True,
) -> ValidationReport:
    """Audit one query record from `responses.jsonl` without modifying it."""
    prompt = str(record.get("prompt", ""))
    parsed_question, parsed_bodies = _extract_from_prompt(prompt)
    bodies = evidence_bodies if evidence_bodies is not None else parsed_bodies

    selected = record.get("selected_evidence")
    evidence_map: dict[str, dict[str, Any]] = {}
    if isinstance(selected, list) and selected:
        for idx, item in enumerate(selected, start=1):
            ev_id = str(item.get("id") or f"E{idx}")
            evidence_map[ev_id] = {
                "source": item["source"],
                "page": int(item["page"]),
                "route": item.get("route", "text"),
                "body": bodies.get(ev_id, ""),
            }
    elif isinstance(record.get("candidates"), list):
        for idx, item in enumerate(record["candidates"][:3], start=1):
            ev_id = f"E{idx}"
            evidence_map[ev_id] = {
                "source": item["source"],
                "page": int(item["page"]),
                "route": item.get("route", "text"),
                "body": bodies.get(ev_id, ""),
            }

    cited_ids: list[str] = []
    source_page_to_id = {
        (ref["source"], ref["page"]): ev_id for ev_id, ref in evidence_map.items()
    }
    raw_content = record.get("raw_response", {}).get("message", {}).get("content", "")
    parsed_raw: dict[str, Any] | None = None
    if isinstance(raw_content, str) and raw_content.strip():
        try:
            loaded = json.loads(raw_content)
            if isinstance(loaded, dict):
                parsed_raw = loaded
        except ValueError:
            parsed_raw = None

    if isinstance(record.get("citations"), list):
        for cit in record["citations"]:
            key = (cit.get("source"), cit.get("page"))
            if key in source_page_to_id:
                cited_ids.append(source_page_to_id[key])
    elif isinstance(record.get("citation"), dict):
        key = (record["citation"].get("source"), record["citation"].get("page"))
        if key in source_page_to_id:
            cited_ids.append(source_page_to_id[key])
    elif parsed_raw is not None:
        if isinstance(parsed_raw.get("evidence_ids"), list):
            cited_ids.extend(str(item) for item in parsed_raw["evidence_ids"] if str(item).strip())
        elif isinstance(parsed_raw.get("evidence_id"), str) and parsed_raw["evidence_id"].strip():
            cited_ids.append(parsed_raw["evidence_id"].strip())

    answer = record.get("answer")
    if answer is None:
        if record.get("status") == "NOT_COVERED":
            answer = "NOT_COVERED"
        elif parsed_raw is not None and "answer" in parsed_raw:
            answer = str(parsed_raw["answer"])
        else:
            answer = str(raw_content)

    return validate_financial_answer(
        question=parsed_question,
        answer=str(answer),
        evidence=evidence_map,
        cited_ids=cited_ids,
        requested_fields=requested_fields,
        enabled=enabled,
    )
