"""E1: Non-mutating financial field validator against metadata-grounded evidence."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.finance.types import (
    EvidenceRef,
    extract_currencies,
    extract_numeric_mentions,
    extract_periods,
    extract_scales,
    normalize_evidence_map,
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
_DUAL_UNIT_ASK_RE = re.compile(
    r"\b(?:(?:dollar|dollars|rupees|frw|riels?|amount)\s+and\s+(?:percentage|percent|%))(?!\w)",
    re.IGNORECASE,
)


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

    # 1. Currency check
    expected_currencies = list(dict.fromkeys(question_currencies + evidence_currencies))
    currency_applicable = bool(non_percent_numbers) and (
        bool(question_currencies)
        or bool(answer_currencies)
        or (bool(evidence_currencies) and is_monetary_question)
    )
    if currency_applicable:
        if expected_currencies and not answer_currencies:
            flags.append(
                ValidationFlag(
                    code="MISSING_CURRENCY",
                    severity="error",
                    field="currency",
                    message=(
                        f"Answer states numeric values without currency; "
                        f"evidence/question indicates {expected_currencies}."
                    ),
                    evidence_ids=scope_ids,
                )
            )
            missing_fields.append("currency")
        elif expected_currencies and answer_currencies:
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

    # 2. Scale check
    expected_scales = list(dict.fromkeys(question_scales + evidence_scales))
    scale_applicable = bool(non_percent_numbers) and (
        bool(question_scales)
        or bool(answer_scales)
        or (bool(evidence_scales) and is_monetary_question)
    )
    if scale_applicable:
        if expected_scales and not answer_scales:
            flags.append(
                ValidationFlag(
                    code="MISSING_SCALE",
                    severity="error",
                    field="scale",
                    message=(
                        f"Answer omits scale; evidence/question indicates {expected_scales}."
                    ),
                    evidence_ids=scope_ids,
                )
            )
            missing_fields.append("scale")
        elif expected_scales and answer_scales:
            unexpected_scales = [s for s in answer_scales if s not in expected_scales]
            if unexpected_scales and not _EXPLICIT_CONVERSION_RE.search(answer):
                flags.append(
                    ValidationFlag(
                        code="SCALE_MISMATCH",
                        severity="error",
                        field="scale",
                        message=(
                            f"Answer scale {unexpected_scales} conflicts with "
                            f"evidence/question scales {expected_scales} without explicit conversion."
                        ),
                        evidence_ids=scope_ids,
                    )
                )
                mismatches.append("scale")

    # 3. Sign check
    if evidence_mentions and non_percent_numbers:
        ev_neg_mags = {
            m["abs_decimal"]
            for m in evidence_mentions
            if m["is_negative"] and not m["is_percent"] and not m["is_year_like"]
        }
        ev_pos_mags = {
            m["abs_decimal"]
            for m in evidence_mentions
            if not m["is_negative"] and not m["is_percent"] and not m["is_year_like"]
        }
        is_calc_q = bool(_CALCULATION_QUESTION_RE.search(question))
        for mention in non_percent_numbers:
            mag = mention["abs_decimal"]
            window = answer[max(0, mention["start"] - 40) : min(len(answer), mention["end"] + 40)]
            has_negative_prose = bool(_NEGATIVE_CONTEXT_RE.search(window))
            if not mention["is_negative"] and not has_negative_prose:
                if mag in ev_neg_mags and mag not in ev_pos_mags:
                    flags.append(
                        ValidationFlag(
                            code="SIGN_MISMATCH",
                            severity="error",
                            field="sign",
                            message=(
                                f"Answer reports {mention['raw']} positively, whereas cited "
                                f"evidence shows magnitude {mag} as negative."
                            ),
                            evidence_ids=scope_ids,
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
                                f"Answer reports {mention['raw']} negatively, whereas cited "
                                f"evidence shows magnitude {mag} as positive."
                            ),
                            evidence_ids=scope_ids,
                        )
                    )
                    mismatches.append("sign")
                    break

    # 4. Period check
    ev_single_periods = _non_range_periods(evidence_periods)
    q_single_periods = _non_range_periods(question_periods)
    a_single_periods = _non_range_periods(answer_periods)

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

    # 5. Requested fields & numeric grounding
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

    if evidence_text and non_percent_numbers and not _CALCULATION_QUESTION_RE.search(question):
        ev_all_mags = {
            m["abs_decimal"] for m in evidence_mentions if not m["is_year_like"]
        }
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

    passed = len(flags) == 0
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
        },
        detected_answer_fields={
            "currencies": answer_currencies,
            "scales": answer_scales,
            "periods": answer_periods,
            "numeric_values": [m["raw"] for m in answer_mentions if not m["is_year_like"]],
        },
        flags=flags,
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
