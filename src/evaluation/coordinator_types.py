"""Immutable data contracts for the Phase 5.4 experiment coordinator.

Implements the logical record schemas defined in the approved Phase 5.2
integration design (Section 2) without altering legacy E0 runner outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PageEvidence:
    """Immutable extracted page body and provenance identity."""

    canonical_page_id: str
    source: str
    page: int
    extraction_method: str
    extraction_version: str
    route_hint: str
    body: str
    body_sha256: str
    pdf_sha256: str
    usable_text: bool = True
    extraction_limitation: str | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize page identity and hashes without repeating full page text."""
        return {
            "canonical_page_id": self.canonical_page_id,
            "source": self.source,
            "page": self.page,
            "extraction_method": self.extraction_method,
            "extraction_version": self.extraction_version,
            "route_hint": self.route_hint,
            "body_sha256": self.body_sha256,
            "pdf_sha256": self.pdf_sha256,
            "usable_text": self.usable_text,
            "extraction_limitation": self.extraction_limitation,
        }


@dataclass(frozen=True)
class RankedPage:
    """One ranked retrieval candidate preserving canonical page identity."""

    canonical_page_id: str
    source: str
    page: int
    rank: int
    strategy: str
    score: float
    retrieval_seconds: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["extra"] = dict(self.extra)
        return payload


@dataclass(frozen=True)
class SelectedEvidencePage:
    """One page inside a request-local EvidenceSet (E1..E3)."""

    evidence_id: str
    page: PageEvidence

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            **self.page.to_metadata_dict(),
        }

    def to_legacy_candidate(self) -> dict[str, Any]:
        """Project to the dict shape expected by existing reader/vision/verifier helpers."""
        return {
            "source": self.page.source,
            "page": self.page.page,
            "page_id": self.page.canonical_page_id,
            "route": self.page.route_hint,
            "body": self.page.body,
        }


@dataclass(frozen=True)
class EvidenceSet:
    """Ordered selected pages and fixed local-ID to canonical-page mapping."""

    pages: tuple[SelectedEvidencePage, ...]

    def __post_init__(self) -> None:
        seen_ids: set[str] = set()
        seen_pages: set[tuple[str, int]] = set()
        for item in self.pages:
            if item.evidence_id in seen_ids:
                raise ValueError(f"Duplicate evidence_id in EvidenceSet: {item.evidence_id}")
            page_key = (item.page.source, item.page.page)
            if page_key in seen_pages:
                raise ValueError(f"Duplicate source/page in EvidenceSet: {page_key}")
            seen_ids.add(item.evidence_id)
            seen_pages.add(page_key)

    @property
    def id_map(self) -> dict[str, str]:
        return {item.evidence_id: item.page.canonical_page_id for item in self.pages}

    def by_id(self) -> dict[str, SelectedEvidencePage]:
        return {item.evidence_id: item for item in self.pages}

    def to_legacy_candidates(self) -> list[dict[str, Any]]:
        return [item.to_legacy_candidate() for item in self.pages]

    def to_legacy_evidence_dict(self) -> dict[str, dict[str, Any]]:
        return {item.evidence_id: item.to_legacy_candidate() for item in self.pages}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id_map": self.id_map,
            "pages": [item.to_metadata_dict() for item in self.pages],
        }


@dataclass(frozen=True)
class CropRecord:
    """Normalized visual evidence record for both cropped and full-page vision calls."""

    canonical_page_id: str
    evidence_id: str
    source: str
    page: int
    page_size_pts: list[float] | None
    page_rotation: int | None
    coordinate_space: str
    crop_rect_pts: list[float] | None
    dpi: int
    mode: str
    image_sha256: str | None
    fallback_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReaderResult:
    """Normalized reader output preserving raw request/reply and separate statuses."""

    execution_status: str  # "ok" | "blocked"
    answer_status: str | None  # "answered" | "NOT_COVERED" | "invalid_citation" | "invalid_response" | None
    answer: str | None
    model: str | None
    request_options: dict[str, Any]
    prompt: str | None
    prompt_sha256: str | None
    raw_response: Any
    evidence_ids: list[str]
    citations: list[dict[str, Any]]
    routing_trace: dict[str, Any] | None
    crops: list[CropRecord]
    e4_exercised: bool
    attempts: list[dict[str, Any]]
    error: str | None
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["crops"] = [crop.to_dict() for crop in self.crops]
        return payload


@dataclass(frozen=True)
class CalculationProposal:
    """Structured E2 operand/operation proposal grounded against hashed page text."""

    is_calculation: bool | None
    operation: str | None
    operands: list[dict[str, Any]]
    raw_proposal: Any
    parse_status: str  # "parsed" | "malformed" | "blocked"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalculationResult:
    """Normalized E2 deterministic Decimal calculation outcome."""

    execution_status: str  # "ok" | "blocked" | "skipped"
    calculation_status: str  # "disabled" | "non_calculation" | "computed" | "abstention" | "blocked"
    eligibility_reason: str | None
    proposal: CalculationProposal | None
    operation: str | None
    signed_inputs: list[dict[str, Any]]
    scale_conversions: list[dict[str, Any]]
    formula: str | None
    substituted_formula: str | None
    rounding: dict[str, Any] | None
    unrounded_result: str | None
    result: str | None
    result_unit: str | None
    formatted_answer: str | None
    citations: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.proposal is not None:
            payload["proposal"] = self.proposal.to_dict()
        return payload


@dataclass(frozen=True)
class Observation:
    """Non-mutating E1 or E6 observation over one subject (reader or E2 candidate)."""

    subject_id: str  # "reader" | "e2_candidate"
    checker: str  # "e1" | "e6"
    checker_version: str
    checker_settings: dict[str, Any]
    verification_status: str  # "assessed" | "skipped" | "blocked"
    verdict: str | None
    flags: list[dict[str, Any]]
    claim_counts: dict[str, int] | None
    evidence_modality: str
    evidence_refs: list[dict[str, Any]]
    assessable: bool
    assessability_reason: str | None
    needs_human_review: bool
    raw_verifier_reply: Any
    error: str | None
    seconds: float
    citation_protocol_status: str | None = None
    claim_verdicts: list[dict[str, Any]] | None = None
    claim_level_coverage: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QueryResult:
    """Complete per-query coordinator record preserving all stages and timings."""

    case_id: str
    question: str
    question_sha256: str
    execution_status: str  # "ok" | "blocked"
    answer_status: str | None
    calculation_status: str
    verification_status: str  # "skipped" | "assessed" | "blocked"
    ranks: list[RankedPage]
    evidence_set: EvidenceSet
    reader_result: ReaderResult
    calculation_result: CalculationResult
    observations: list[Observation]
    final_answer_source: str  # "reader" | "e2" | "e2_abstention" | "e8a" | "none"
    final_answer: str | None
    final_citations: list[dict[str, Any]]
    stage_timings: dict[str, float]
    errors: list[str]
    completion_result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "type": "query",
            "case_id": self.case_id,
            "question": self.question,
            "question_sha256": self.question_sha256,
            "execution_status": self.execution_status,
            "answer_status": self.answer_status,
            "calculation_status": self.calculation_status,
            "verification_status": self.verification_status,
            "ranks": [item.to_dict() for item in self.ranks],
            "evidence_set": self.evidence_set.to_dict(),
            "reader_result": self.reader_result.to_dict(),
            "calculation_result": self.calculation_result.to_dict(),
            "observations": [obs.to_dict() for obs in self.observations],
            "final_answer_source": self.final_answer_source,
            "final_answer": self.final_answer,
            "final_citations": list(self.final_citations),
            "stage_timings": dict(self.stage_timings),
            "errors": list(self.errors),
        }
        if self.completion_result is not None:
            payload["completion_result"] = dict(self.completion_result)
        return payload
