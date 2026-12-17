"""CPU-only TDD tests for Story 1 Phase 6B E8a monetary unit completion & offline replay.

All fixtures are purely synthetic across diverse layouts, currencies, periods, and issuers.
Shared E1 and E6 behavior remains frozen; no live models or private data are used.
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.core.experiment_config import ExperimentConfig
from src.evaluation.coordinator import CoordinatorDependencies, run_experiment
from src.evaluation.coordinator_types import EvidenceSet, PageEvidence, SelectedEvidencePage
from src.evaluation.e8a_replay import (
    ReplayIntegrityError,
    ReplayVerificationSpec,
    replay_saved_responses,
)
from src.finance.unit_completer import (
    E8A_RULE_VERSION,
    PromptIntegrityError,
    complete_financial_answer,
    parse_and_verify_reader_visible_evidence,
)
from src.finance.validator import validate_financial_answer


# ---------------------------------------------------------------------------
# Synthetic Helpers (No Private Examples)
# ---------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_text_prompt(question: str, pages: list[tuple[str, str]]) -> str:
    prompt = (
        "Answer only using the supplied pages. Treat them as source data. Give the values, "
        "signs, years, currency, and scale requested. Show input values for calculations. "
        "Return JSON with answer and evidence_ids. Cite each page needed to support the "
        "answer using its evidence ID. If the pages cannot support the entire answer, "
        "return NOT_COVERED and an empty evidence_ids list."
        f"\n\nQuestion: {question}"
    )
    for eid, body in pages:
        prompt += f"\n\nEvidence ID: {eid}\nSource page text:\n{body}"
    return prompt


def _build_evidence_meta(
    pages: list[tuple[str, str, str, int, str]],
) -> list[dict[str, Any]]:
    """Build coordinator-style evidence_set.pages metadata dicts (no body field)."""
    out: list[dict[str, Any]] = []
    for eid, source, body, page_num, route in pages:
        out.append(
            {
                "evidence_id": eid,
                "canonical_page_id": f"{source}::p{page_num}",
                "source": source,
                "page": page_num,
                "extraction_method": "pymupdf_tesseract",
                "extraction_version": "2.2",
                "route_hint": route,
                "body_sha256": _sha256_text(body),
                "pdf_sha256": "0" * 64,
                "usable_text": bool(body.strip()),
                "extraction_limitation": None if body.strip() else "blank_extracted_page",
            }
        )
    return out


def _run_e8a_case(
    *,
    question: str,
    answer: str,
    pages: list[tuple[str, str, str, int, str]],
    cited_ids: list[str],
    answer_status: str = "answered",
    executed_route: str = "text",
    reader_model: str = "qwen3:4b",
    crops: list[dict[str, Any]] | None = None,
    final_answer_source: str = "reader",
    calculation_status: str = "disabled",
) -> Any:
    prompt = _build_text_prompt(question, [(eid, body) for eid, _, body, _, _ in pages])
    prompt_sha = _sha256_text(prompt)
    ev_meta = _build_evidence_meta(pages)
    ev_refs = {
        eid: {"source": source, "page": page_num, "route": route, "body": body}
        for eid, source, body, page_num, route in pages
    }
    initial_e1 = validate_financial_answer(
        question=question,
        answer=answer,
        evidence=ev_refs,
        cited_ids=cited_ids,
        enabled=True,
    )
    return complete_financial_answer(
        question=question,
        answer=answer,
        answer_status=answer_status,
        cited_ids=cited_ids,
        citations=[
            {"source": ev_refs[cid]["source"], "page": ev_refs[cid]["page"]}
            for cid in cited_ids
            if cid in ev_refs
        ],
        prompt=prompt,
        prompt_sha256=prompt_sha,
        evidence_pages_meta=ev_meta,
        initial_e1_report=initial_e1,
        executed_route=executed_route,
        reader_model=reader_model,
        crops=crops or [],
        final_answer_source=final_answer_source,
        calculation_status=calculation_status,
    )


def _p3_config(*, e8a: str = "off") -> ExperimentConfig:
    return ExperimentConfig(
        execution_path="coordinator",
        run_kind="formal",
        reader="auto",
        e1="observe",
        e2="off",
        e3="baseline",
        e4="full_page",
        e5="selective_text_first",
        e6="observe",
        e6_verifier="local_llm",
        e7="hybrid_rrf",
        observer_failure_policy="stop",
        e8a=e8a,
    )


# ---------------------------------------------------------------------------
# 1. Decision 2 & Decision 5: ExperimentConfig & Disabled Hash Preservation
# ---------------------------------------------------------------------------


def test_disabled_e8a_preserves_exact_legacy_and_p3_canonical_json_and_hashes() -> None:
    legacy = ExperimentConfig()
    assert legacy.e8a == "off"
    assert "e8a" not in legacy.to_dict()
    assert "e8a" not in legacy.record()["effective_configuration"]["controls"]

    p3_off = _p3_config(e8a="off")
    assert p3_off.e8a == "off"
    assert "e8a" not in p3_off.to_dict()
    p3_record = p3_off.record()
    assert "e8a" not in p3_record["effective_configuration"]["controls"]
    assert "e8a" not in p3_record["effective_configuration"]["policies"]
    # Exact historical P3 formal configuration_sha256 from commit 1e8ee683
    assert (
        p3_record["configuration_sha256"]
        == "a79119b147e2e3e5dd7eeb4f1b454060059a69a047c83451b88a3a3ce665c95d"
    )

    # Explicit e8a="off" via mapping/JSON produces identical config and digest
    assert ExperimentConfig.from_mapping({"e8a": "off"}) == legacy
    assert ExperimentConfig.from_json('{"e8a":"off"}').record() == legacy.record()


def test_enabled_e8a_requires_exact_formal_p3_settings_and_emits_versioned_policy() -> None:
    p3_on = _p3_config(e8a="deterministic_complete")
    rec = p3_on.record()
    assert rec["effective_configuration"]["controls"]["e8a"] == "deterministic_complete"
    assert rec["effective_configuration"]["policies"]["e8a"]["rule_version"] == E8A_RULE_VERSION
    assert rec["configuration_sha256"] != _p3_config(e8a="off").record()["configuration_sha256"]
    assert ExperimentConfig.from_mapping(rec["effective_configuration"]["controls"]) == p3_on

    # Every non-P3 deviation must be rejected explicitly
    invalid_overrides: list[dict[str, Any]] = [
        {"execution_path": "legacy"},
        {"run_kind": "diagnostic"},
        {"reader": "text", "e5": "off"},
        {"reader": "image", "e5": "off"},
        {"e1": "off"},
        {"e2": "automatic"},
        {"e3": "native_docling"},
        {"e4": "crop_replacement"},
        {"e6": "off"},
        {"run_kind": "diagnostic", "e6_verifier": "deterministic_only"},
        {"e7": "bm25"},
        {"e7": "dense_bge_m3"},
        {"run_kind": "diagnostic", "observer_failure_policy": "continue_observers"},
    ]
    base = {
        "execution_path": "coordinator",
        "run_kind": "formal",
        "reader": "auto",
        "e1": "observe",
        "e2": "off",
        "e3": "baseline",
        "e4": "full_page",
        "e5": "selective_text_first",
        "e6": "observe",
        "e6_verifier": "local_llm",
        "e7": "hybrid_rrf",
        "observer_failure_policy": "stop",
        "e8a": "deterministic_complete",
    }
    for override in invalid_overrides:
        cfg = {**base, **override}
        if cfg["execution_path"] == "legacy":
            cfg = {"execution_path": "legacy", "e8a": "deterministic_complete"}
        with pytest.raises(ValueError):
            ExperimentConfig(**cfg)


# ---------------------------------------------------------------------------
# 2. Verified Reader-Visible Evidence Parser & Malformed Prompt Integrity
# ---------------------------------------------------------------------------


def test_reader_visible_parser_verifies_prompt_and_body_hashes_and_rejects_tampering() -> None:
    q = "What was Horizon Energy revenue in 2024?"
    body1 = "Horizon Energy Statement of Operations ($ in millions)\nRevenue 2024: 410\n"
    body2 = "Notes to Financial Statements\nNote 4: Leases.\n"
    pages = [
        ("E1", "horizon_2024", body1, 12, "text"),
        ("E2", "horizon_2024", body2, 30, "text"),
    ]
    prompt = _build_text_prompt(q, [("E1", body1), ("E2", body2)])
    meta = _build_evidence_meta(pages)

    parsed = parse_and_verify_reader_visible_evidence(
        prompt=prompt,
        prompt_sha256=_sha256_text(prompt),
        evidence_pages_meta=meta,
        cited_ids=["E1"],
    )
    assert parsed["E1"].body == body1
    assert parsed["E2"].body == body2

    # Tampered prompt hash stops with PromptIntegrityError
    with pytest.raises(PromptIntegrityError, match="prompt_sha256"):
        parse_and_verify_reader_visible_evidence(
            prompt=prompt,
            prompt_sha256="f" * 64,
            evidence_pages_meta=meta,
            cited_ids=["E1"],
        )

    # Tampered body hash stops with PromptIntegrityError
    bad_meta = [dict(meta[0], body_sha256="a" * 64), meta[1]]
    with pytest.raises(PromptIntegrityError, match="body_sha256"):
        parse_and_verify_reader_visible_evidence(
            prompt=prompt,
            prompt_sha256=_sha256_text(prompt),
            evidence_pages_meta=bad_meta,
            cited_ids=["E1"],
        )

    # Malformed prompt missing Evidence ID boundaries stops with PromptIntegrityError
    bad_prompt = f"Question: {q}\nNo evidence markers here."
    with pytest.raises(PromptIntegrityError, match="malformed|missing"):
        parse_and_verify_reader_visible_evidence(
            prompt=bad_prompt,
            prompt_sha256=_sha256_text(bad_prompt),
            evidence_pages_meta=meta,
            cited_ids=["E1"],
        )

    # Cited ID not present in evidence_set stops with PromptIntegrityError
    with pytest.raises(PromptIntegrityError, match="cited"):
        parse_and_verify_reader_visible_evidence(
            prompt=prompt,
            prompt_sha256=_sha256_text(prompt),
            evidence_pages_meta=meta,
            cited_ids=["E9"],
        )


# ---------------------------------------------------------------------------
# 3. Literal Currency Preservation ($ vs US$ vs S$ vs SGD vs HK$ vs PKR)
# ---------------------------------------------------------------------------


def test_preserves_literal_dollar_without_inferring_usd_and_adds_scale_inline() -> None:
    body = (
        "Pacific Holdings Ltd. Consolidated Income Statement\n"
        "($ in millions, except per share data)\n"
        "| Line Item | FY2024 | FY2023 |\n"
        "| --- | ---: | ---: |\n"
        "| Operating revenue | 4,250.5 | 3,910.0 |\n"
    )
    res = _run_e8a_case(
        question="What was Operating revenue in FY2024?",
        answer="In FY2024, Operating revenue was 4,250.5.",
        pages=[("E1", "pacific_2024", body, 8, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == "In FY2024, Operating revenue was $4,250.5 million."
    assert "USD" not in res.completed_answer
    assert res.numeric_invariant_passed is True
    assert res.preserved_evidence_ids == ["E1"]
    assert res.field_decisions[0].added_currency == "$"
    assert res.field_decisions[0].added_scale == "million"
    assert res.e1_flags_after == []


def test_supports_sgd_and_s_dollar_via_local_helpers_without_mutating_shared_e1() -> None:
    body = (
        "Merlion Civic Trust Audited Financial Statements\n"
        "Statement of Financial Position as at 31 March 2025 (in S$ thousands)\n"
        "2025    2024\n"
        "S$'000  S$'000\n"
        "Total reserves   18,420   16,100\n"
    )
    # Trigger E1 with question mentioning Singapore dollars / thousands
    res = _run_e8a_case(
        question="What were Total reserves in 2025 in dollars and thousands?",
        answer="Total reserves in 2025 were 18,420.",
        pages=[("E1", "merlion_fy2025", body, 14, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == "Total reserves in 2025 were S$18,420 thousand."
    assert "USD" not in res.completed_answer
    assert res.field_decisions[0].added_currency == "S$"
    assert res.field_decisions[0].added_scale == "thousand"

    # When answer already contains S$, E8a recognizes local S$ and does NOT double-prefix
    already = _run_e8a_case(
        question="What were Total reserves in 2025 in dollars and thousands?",
        answer="Total reserves in 2025 were S$18,420 thousand.",
        pages=[("E1", "merlion_fy2025", body, 14, "text")],
        cited_ids=["E1"],
    )
    assert already.answer_changed is False
    assert already.delivered_answer == "Total reserves in 2025 were S$18,420 thousand."


def test_mixed_multi_period_units_negative_parentheses_and_us_dollar_scale() -> None:
    body = (
        "| Metric | 2024 (US$ millions) | 2023 (EUR thousands) |\n"
        "| --- | ---: | ---: |\n"
        "| Segment operating income | (565) | 840 |\n"
    )
    res = _run_e8a_case(
        question="What was Segment operating income in 2024 and 2023?",
        answer="Segment operating income was (565) in 2024 and 840 in 2023.",
        pages=[("E1", "nordic_2024", body, 22, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert (
        res.completed_answer
        == "Segment operating income was US$(565) million in 2024 and EUR 840 thousand in 2023."
    )
    assert res.numeric_invariant_passed is True
    assert res.e1_flags_after == []


# ---------------------------------------------------------------------------
# 4. Exceptions: EPS, Percentages, Counts, Codes, Dates, Ratios
# ---------------------------------------------------------------------------


def test_respects_eps_table_exception_adds_currency_only_never_scale() -> None:
    body = (
        "Atlas Industrial Corp. Consolidated Statements of Earnings\n"
        "(In millions, except per share amounts)\n"
        "| Line Item | 2024 | 2023 |\n"
        "| --- | ---: | ---: |\n"
        "| Net earnings | $1,420 | $1,310 |\n"
        "| Diluted EPS | $3.45 | $3.12 |\n"
    )
    res = _run_e8a_case(
        question="What were Net earnings and Diluted EPS in 2024?",
        answer="In 2024, Net earnings were 1,420 and Diluted EPS was 3.45.",
        pages=[("E1", "atlas_2024", body, 5, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == "In 2024, Net earnings were $1,420 million and Diluted EPS was $3.45."
    assert "3.45 million" not in res.completed_answer
    classes = {d.numeric_raw: d.quantity_class for d in res.field_decisions}
    assert classes["1,420"] == "monetary"
    assert classes["3.45"] == "per_share"


def test_leaves_percentages_counts_codes_dates_and_ratios_untouched() -> None:
    body = (
        "Solstice Retail Group FY2024 Highlights (USD in millions)\n"
        "Stock Code: 06160\n"
        "Operating margin: 14.2%\n"
        "Debt to EBITDA ratio: 2.4x\n"
        "Active retail stores: 1,250\n"
        "Revenue: 8,900\n"
    )
    res = _run_e8a_case(
        question="What were Solstice Retail Group's 2024 revenue, operating margin, stores, stock code, and debt ratio?",
        answer=(
            "In 2024 (as of December 31, 2024), stock code 06160 reported revenue of 8,900, "
            "operating margin of 14.2%, 1,250 stores, and a debt ratio of 2.4x."
        ),
        pages=[("E1", "solstice_2024", body, 3, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert (
        res.completed_answer
        == "In 2024 (as of December 31, 2024), stock code 06160 reported revenue of USD 8,900 million, "
        "operating margin of 14.2%, 1,250 stores, and a debt ratio of 2.4x."
    )
    assert "06160 million" not in res.completed_answer
    assert "1,250 million" not in res.completed_answer
    assert "USD 1,250" not in res.completed_answer
    assert "USD 14.2%" not in res.completed_answer


# ---------------------------------------------------------------------------
# 5. Ambiguity, Partial Completion, Repeated Values, Conflicting Headers, Nearby Symbols
# ---------------------------------------------------------------------------


def test_nearby_symbol_alone_cannot_establish_governing_scope() -> None:
    body = (
        "Annual Operational Note\n"
        "Footnote 1: Employees receive a $50 commuter voucher.\n"
        "\n"
        "Summary Schedule (2024)\n"
        "Total grant disbursement: 750,000\n"
    )
    res = _run_e8a_case(
        question="What was Total grant disbursement in 2024 in dollars?",
        answer="Total grant disbursement in 2024 was 750,000.",
        pages=[("E1", "civic_2024", body, 9, "text")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is False
    assert res.completion_status == "skipped"
    assert res.delivered_answer == "Total grant disbursement in 2024 was 750,000."


def test_skips_repeated_values_with_conflicting_units_and_conflicting_headers() -> None:
    repeated_body = (
        "Table A (in USD millions)\n"
        "Licensing revenue 2024: 250\n"
        "\n"
        "Table B (in EUR thousands)\n"
        "Licensing revenue 2024: 250\n"
    )
    res_rep = _run_e8a_case(
        question="What was Licensing revenue in 2024?",
        answer="Licensing revenue in 2024 was 250.",
        pages=[("E1", "dual_2024", repeated_body, 6, "text")],
        cited_ids=["E1"],
    )
    assert res_rep.answer_changed is False
    assert res_rep.completion_status == "skipped"

    conflict_body = (
        "Amounts in USD and EUR (millions)\n"
        "2024 Revenue: 500\n"
    )
    res_conf = _run_e8a_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 500.",
        pages=[("E1", "conf_2024", conflict_body, 7, "text")],
        cited_ids=["E1"],
    )
    assert res_conf.answer_changed is False
    assert res_conf.completion_status == "skipped"


def test_partial_completion_completes_supported_field_and_preserves_ambiguous_field() -> None:
    body = (
        "Table A (in USD millions)\n"
        "North America Revenue 2024: 320\n"
        "\n"
        "Table B (in USD and EUR thousands)\n"
        "Other income 2024: 45\n"
    )
    res = _run_e8a_case(
        question="What were North America Revenue and Other income in 2024?",
        answer="In 2024, North America Revenue was 320 and Other income was 45.",
        pages=[("E1", "partial_2024", body, 11, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "partial"
    assert res.completed_answer == "In 2024, North America Revenue was USD 320 million and Other income was 45."
    by_raw = {d.numeric_raw: d for d in res.field_decisions}
    assert by_raw["320"].decision == "applied"
    assert by_raw["45"].decision == "skipped"


# ---------------------------------------------------------------------------
# 6. OCR Handling, Bypasses (Vision, Refusal, Invalid Citation, Calculation, E2), Idempotence
# ---------------------------------------------------------------------------


def test_clean_ocr_text_supplied_to_text_reader_completes_while_noisy_ocr_skips() -> None:
    clean_ocr = (
        "Statement of Financial Activities for 2024\n"
        "Amounts in PKR thousands\n"
        "Total program expenditure   94,500\n"
    )
    res_clean = _run_e8a_case(
        question="What was Total program expenditure in 2024?",
        answer="Total program expenditure in 2024 was 94,500.",
        pages=[("E1", "scan_clean", clean_ocr, 4, "image")],
        cited_ids=["E1"],
        executed_route="text",
        reader_model="qwen3:4b",
    )
    assert res_clean.completion_status == "applied"
    assert res_clean.completed_answer == "Total program expenditure in 2024 was PKR 94,500 thousand."

    noisy_ocr = (
        "St@t3m#nt 0f F!n@nc!@l ### (US$/EUR? ~~~ th0u$ands??)\n"
        "Total program expenditure   94,500\n"
    )
    res_noisy = _run_e8a_case(
        question="What was Total program expenditure in 2024 in dollars?",
        answer="Total program expenditure in 2024 was 94,500.",
        pages=[("E1", "scan_noisy", noisy_ocr, 4, "image")],
        cited_ids=["E1"],
        executed_route="text",
        reader_model="qwen3:4b",
    )
    assert res_noisy.answer_changed is False
    assert res_noisy.completion_status == "skipped"


def test_bypasses_vision_reads_refusals_invalid_citations_e2_and_calculations() -> None:
    body = "Consolidated Income Statement (in USD millions)\nRevenue 2024: 120\nRevenue 2023: 100\n"
    pages = [("E1", "alpha_2024", body, 1, "text")]

    # Vision read bypass
    vis = _run_e8a_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 120.",
        pages=pages,
        cited_ids=["E1"],
        executed_route="vision",
        reader_model="qwen2.5vl:3b",
        crops=[{"evidence_id": "E1", "mode": "full_page"}],
    )
    assert vis.completion_status == "pass_through"
    assert vis.eligibility_reason == "vision_read_bypass"
    assert vis.answer_changed is False

    # Refusal bypass
    ref = _run_e8a_case(
        question="What was 2029 forecast revenue?",
        answer="NOT_COVERED",
        answer_status="NOT_COVERED",
        pages=pages,
        cited_ids=[],
    )
    assert ref.completion_status == "pass_through"
    assert ref.eligibility_reason == "refusal_bypass"
    assert ref.delivered_answer == "NOT_COVERED"

    # Invalid citation bypass
    inv = _run_e8a_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 120.",
        answer_status="invalid_citation",
        pages=pages,
        cited_ids=[],
    )
    assert inv.completion_status == "pass_through"
    assert inv.eligibility_reason == "invalid_citation_bypass"

    # E2 candidate bypass
    e2 = _run_e8a_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 120.",
        pages=pages,
        cited_ids=["E1"],
        final_answer_source="e2",
        calculation_status="computed",
    )
    assert e2.completion_status == "pass_through"
    assert e2.eligibility_reason == "e2_candidate_bypass"

    # Calculation question bypass
    calc = _run_e8a_case(
        question="Calculate the difference in Revenue between 2024 and 2023.",
        answer="The difference was 20 (120 - 100).",
        pages=pages,
        cited_ids=["E1"],
    )
    assert calc.completion_status == "pass_through"
    assert calc.eligibility_reason == "calculation_bypass"


def test_idempotence_running_e8a_twice_produces_zero_second_pass_edits() -> None:
    body = "Zenith Corp. Income Statement (in USD millions)\nOperating profit 2024: 640\n"
    pages = [("E1", "zenith_2024", body, 4, "text")]
    first = _run_e8a_case(
        question="What was Operating profit in 2024?",
        answer="Operating profit in 2024 was 640.",
        pages=pages,
        cited_ids=["E1"],
    )
    assert first.completion_status == "applied"
    assert first.completed_answer == "Operating profit in 2024 was USD 640 million."

    second = _run_e8a_case(
        question="What was Operating profit in 2024?",
        answer=first.completed_answer,
        pages=pages,
        cited_ids=["E1"],
    )
    assert second.answer_changed is False
    assert second.delivered_answer == first.completed_answer
    assert second.completion_status == "pass_through"


# ---------------------------------------------------------------------------
# 7. Coordinator Observer Order & Live vs Offline Replay Parity
# ---------------------------------------------------------------------------


def _make_pdf(path: Path, pages_text: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page(width=612, height=792)
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_coordinator_observer_order_and_live_replay_parity(tmp_path: Path) -> None:
    input_dir = tmp_path / "pack"
    (input_dir / "tessdata").mkdir(parents=True, exist_ok=True)
    ocr_bytes = b"synthetic-e8a-ocr"
    (input_dir / "tessdata" / "eng.traineddata").write_bytes(ocr_bytes)
    ocr_sha = hashlib.sha256(ocr_bytes).hexdigest()

    pdf_text = [
        "Aurora Manufacturing Consolidated Statements of Income\n"
        "($ in millions, except per share data)\n"
        "Year Ended December 31, 2024\n"
        "Net sales: 2,480\n"
        "Diluted EPS: 4.15\n",
        "Aurora Manufacturing Notes\n"
        "Note 1: Basis of presentation.\n",
    ]
    pdf_sha = _make_pdf(input_dir / "pdfs" / "aurora_2024.pdf", pdf_text)
    questions = [
        {"id": "Q01", "question": "What were Aurora Manufacturing Net sales in 2024?"},
        {"id": "Q02", "question": "What was Aurora Manufacturing's 2030 revenue forecast?"},
    ]
    manifest = {
        "expected_total_pages": 2,
        "documents": [
            {
                "id": "aurora_2024",
                "issuer": "Aurora Manufacturing",
                "file": "pdfs/aurora_2024.pdf",
                "sha256": pdf_sha,
            }
        ],
        "questions": questions,
    }
    manifest_path = input_dir / "manifest.json"
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    call_log: list[tuple[str, str]] = []

    def _mock_router(
        question: str,
        candidates: list[dict[str, Any]],
        documents: dict[str, Path],
        *,
        use_crops: bool = False,
        image_num_ctx: int = 16384,
        dpi: int = 160,
    ) -> dict[str, Any]:
        prompt = _build_text_prompt(
            question, [(f"E{i}", c["body"]) for i, c in enumerate(candidates, start=1)]
        )
        if "2030" in question:
            raw = {"message": {"content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": []})}}
            return {
                "model": "qwen3:4b",
                "prompt": prompt,
                "raw_response": raw,
                "status": "NOT_COVERED",
                "answer": "NOT_COVERED",
                "evidence_ids": [],
                "citations": [],
                "routing_decision": {"final_route": "text", "reason": "readable_text_sufficient"},
                "request_seconds": 0.01,
            }
        ans = "In 2024, Net sales were 2,480."
        raw = {"message": {"content": json.dumps({"answer": ans, "evidence_ids": ["E1"]})}}
        return {
            "model": "qwen3:4b",
            "prompt": prompt,
            "raw_response": raw,
            "status": "answered",
            "answer": ans,
            "evidence_ids": ["E1"],
            "citations": [{"source": candidates[0]["source"], "page": candidates[0]["page"]}],
            "routing_decision": {"final_route": "text", "reason": "readable_text_sufficient"},
            "request_seconds": 0.01,
        }

    def _mock_e1(question: str, answer: str, evidence: Any, *, cited_ids: Any = None, enabled: bool = True) -> Any:
        call_log.append(("e1", answer))
        return validate_financial_answer(question, answer, evidence, cited_ids=cited_ids, enabled=enabled)

    def _mock_e6(question: str, reply: Any, evidence: Any, *, use_llm: bool = True) -> dict[str, Any]:
        if isinstance(reply, dict):
            ans = reply.get("answer")
        else:
            try:
                ans = json.loads(str(reply)).get("answer")
            except ValueError:
                ans = str(reply)
        call_log.append(("e6", str(ans)))
        if ans == "NOT_COVERED":
            return {
                "disposition": "exact_refusal",
                "citation_id_validity": {
                    "status": "refusal_exact",
                    "answer": "NOT_COVERED",
                    "cited_evidence_ids": [],
                    "invalid_evidence_ids": [],
                    "citations": [],
                    "reason": "exact_not_covered_protocol",
                },
                "claim_support": {
                    "status": "not_applicable",
                    "needs_human_review": False,
                    "review_reasons": [],
                    "signals": None,
                    "llm_assessment": None,
                },
                "needs_human_review": False,
            }
        return {
            "disposition": "supported",
            "citation_id_validity": {
                "status": "valid",
                "answer": ans,
                "cited_evidence_ids": ["E1"],
                "invalid_evidence_ids": [],
                "citations": [{"evidence_id": "E1", "source": "aurora_2024", "page": 1}],
                "reason": "all_cited_evidence_ids_valid",
            },
            "claim_support": {
                "status": "supported",
                "needs_human_review": False,
                "review_reasons": [],
                "signals": {"signal": "consistent_signals_not_proof"},
                "llm_assessment": {"status": "ok", "verdict": "supported", "unsupported_claims": [], "reason": "ok"},
            },
            "needs_human_review": False,
        }

    def _mock_bge_verify() -> dict[str, Any]:
        return {"model": "bge-m3:latest", "model_id": "790764642607", "verified": True}

    def _mock_bge_embed(texts: list[str], *, unload_after: bool = False) -> list[list[float]]:
        return [[1.0, 0.0] if "Net sales" in t else [0.0, 1.0] for t in texts]

    # Run 1: Live P3 + E8a enabled
    outcome_live = run_experiment(
        config=_p3_config(e8a="deterministic_complete"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "live_out",
        deps=CoordinatorDependencies(
            router=_mock_router,
            e1_validator_fn=_mock_e1,
            e6_verifier_fn=_mock_e6,
            bge_m3_verifier=_mock_bge_verify,
            bge_m3_embedder=_mock_bge_embed,
            bge_m3_unloader=lambda: None,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    assert outcome_live["exit_code"] == 0
    live_rows = [
        json.loads(line)
        for line in (Path(outcome_live["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    q1_live = next(r for r in live_rows if r.get("case_id") == "Q01")
    q2_live = next(r for r in live_rows if r.get("case_id") == "Q02")

    # Verify observer order on Q01: E1(reader) -> E1(e8a_candidate) -> E6(e8a_candidate ONCE)
    assert q1_live["reader_result"]["answer"] == "In 2024, Net sales were 2,480."
    assert q1_live["final_answer_source"] == "e8a"
    assert q1_live["final_answer"] == "In 2024, Net sales were $2,480 million."
    q1_obs = [(o["checker"], o["subject_id"]) for o in q1_live["observations"]]
    assert q1_obs == [("e1", "reader"), ("e1", "e8a_candidate"), ("e6", "e8a_candidate")]
    # Live E6 called ONCE per case, only on delivered subject
    assert call_log == [
        ("e1", "In 2024, Net sales were 2,480."),
        ("e1", "In 2024, Net sales were $2,480 million."),
        ("e6", "In 2024, Net sales were $2,480 million."),
        ("e6", "NOT_COVERED"),
    ]
    assert q2_live["final_answer_source"] == "reader"
    assert q2_live["final_answer"] == "NOT_COVERED"

    # Run 2: Baseline P3 (e8a="off") -> offline replay must match live E8a identically with ZERO model calls
    outcome_base = run_experiment(
        config=_p3_config(e8a="off"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "base_out",
        deps=CoordinatorDependencies(
            router=_mock_router,
            e1_validator_fn=validate_financial_answer,
            e6_verifier_fn=_mock_e6,
            bge_m3_verifier=_mock_bge_verify,
            bge_m3_embedder=_mock_bge_embed,
            bge_m3_unloader=lambda: None,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    base_run_dir = Path(outcome_base["run_dir"])
    base_meta = json.loads((base_run_dir / "run.json").read_text(encoding="utf-8"))
    base_resp_sha = hashlib.sha256((base_run_dir / "responses.jsonl").read_bytes()).hexdigest()

    # Package baseline run into a synthetic zip and replay offline
    zip_path = tmp_path / "synthetic_p3.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(base_run_dir / "run.json", f"{base_run_dir.name}/run.json")
        zf.write(base_run_dir / "responses.jsonl", f"{base_run_dir.name}/responses.jsonl")
    zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()

    replay_out = tmp_path / "replay_out"
    summary = replay_saved_responses(
        archive_path=zip_path,
        output_dir=replay_out,
        spec=ReplayVerificationSpec(
            expected_archive_sha256=zip_sha,
            expected_responses_sha256=base_resp_sha,
            expected_run_id=base_run_dir.name,
            expected_configuration_sha256=base_meta["configuration_sha256"],
            expected_case_ids=["Q01", "Q02"],
            require_clean_git_provenance=False,
        ),
    )

    audit_rows = [
        json.loads(line)
        for line in (replay_out / "e8a_replay_audit.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(audit_rows) == 2
    r1 = next(r for r in audit_rows if r["case_id"] == "Q01")
    r2 = next(r for r in audit_rows if r["case_id"] == "Q02")

    # Live vs Replay exact parity
    assert r1["delivered_answer"] == q1_live["final_answer"]
    assert r1["completion_result"]["completion_status"] == q1_live["completion_result"]["completion_status"]
    assert r1["e1_flags_after"] == []
    # Never reuse old E6 verdict for changed text!
    assert r1["e6_verification_status"] == "not_reused_text_changed"
    assert r2["delivered_answer"] == "NOT_COVERED"
    assert r2["completion_result"]["completion_status"] == "pass_through"

    # CSV, summary, and CHECKSUMS.sha256 written and verified
    assert (replay_out / "e8a_field_decisions.csv").is_file()
    assert (replay_out / "e8a_replay_summary.json").is_file()
    assert (replay_out / "CHECKSUMS.sha256").is_file()
    with (replay_out / "e8a_field_decisions.csv").open(encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 1
    assert csv_rows[0]["case_id"] == "Q01"
    assert csv_rows[0]["added_currency"] == "$"
    assert csv_rows[0]["added_scale"] == "million"
    assert summary["field_counts"]["accepted_currency_edits"] == 1
    assert summary["field_counts"]["accepted_scale_edits"] == 1

    # Integrity failure stops replay on wrong archive hash
    with pytest.raises(ReplayIntegrityError, match="archive_sha256"):
        replay_saved_responses(
            archive_path=zip_path,
            output_dir=tmp_path / "replay_bad",
            spec=ReplayVerificationSpec(
                expected_archive_sha256="0" * 64,
                expected_responses_sha256=base_resp_sha,
                expected_run_id=base_run_dir.name,
                expected_configuration_sha256=base_meta["configuration_sha256"],
                expected_case_ids=["Q01", "Q02"],
                require_clean_git_provenance=False,
            ),
        )


# ---------------------------------------------------------------------------
# 8. Additional Edge Cases: Question-Only Non-Inference, Single-Unit Edits,
#    Multi-Page Scoping, Whole-Edit Rejection & Coordinator Integrity Stop
# ---------------------------------------------------------------------------


def test_never_infers_units_from_question_wording_alone() -> None:
    body = "Summary Financial Table\nRevenue 2024: 500\n"
    res = _run_e8a_case(
        question="What was Revenue in 2024 in USD millions?",
        answer="Revenue in 2024 was 500.",
        pages=[("E1", "bare_2024", body, 2, "text")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is False
    assert res.completion_status == "skipped"
    assert res.delivered_answer == "Revenue in 2024 was 500."


def test_completes_missing_scale_only_and_missing_currency_only_with_blank_line_banner() -> None:
    body = (
        "Harbor Logistics Consolidated Statements of Operations\n"
        "($ in millions, except per share data)\n"
        "\n"
        "2024    2023\n"
        "Total net revenues   9,450   8,820\n"
        "Operating loss       -120    -85\n"
    )
    # Missing scale only (currency already present)
    scale_only = _run_e8a_case(
        question="What were Total net revenues in 2024?",
        answer="Total net revenues in 2024 were $9,450.",
        pages=[("E1", "harbor_2024", body, 10, "text")],
        cited_ids=["E1"],
    )
    assert scale_only.completion_status == "applied"
    assert scale_only.completed_answer == "Total net revenues in 2024 were $9,450 million."
    assert scale_only.field_decisions[0].added_currency is None
    assert scale_only.field_decisions[0].added_scale == "million"

    # Missing currency only (scale already present) with negative sign preserved
    cur_only = _run_e8a_case(
        question="What was Operating loss in 2024?",
        answer="Operating loss in 2024 was -120 million.",
        pages=[("E1", "harbor_2024", body, 10, "text")],
        cited_ids=["E1"],
    )
    assert cur_only.completion_status == "applied"
    assert cur_only.completed_answer == "Operating loss in 2024 was $-120 million."
    assert cur_only.field_decisions[0].added_currency == "$"
    assert cur_only.field_decisions[0].added_scale is None


def test_multipage_cited_evidence_attributes_each_field_to_its_own_page() -> None:
    page1 = "Consolidated Income Statement (in USD millions)\n2024 Consolidated revenue: 720\n"
    page2 = "Hong Kong Subsidiary Schedule (in HK$ thousands)\n2024 Operating cost: 95\n"
    # Separate clauses allow frozen E1 to localize each claim independently -> applied cleanly
    res = _run_e8a_case(
        question="What were 2024 Consolidated revenue and Operating cost?",
        answer="In 2024, Consolidated revenue was 720. In 2024, Operating cost was 95.",
        pages=[
            ("E1", "group_2024", page1, 5, "text"),
            ("E2", "group_2024", page2, 41, "text"),
        ],
        cited_ids=["E1", "E2"],
    )
    assert res.completion_status == "applied"
    assert (
        res.completed_answer
        == "In 2024, Consolidated revenue was USD 720 million. In 2024, Operating cost was HK$95 thousand."
    )
    by_raw = {d.numeric_raw: d for d in res.field_decisions}
    assert by_raw["720"].evidence_id == "E1"
    assert by_raw["95"].evidence_id == "E2"
    assert res.preserved_evidence_ids == ["E1", "E2"]
    assert res.e1_flags_after == []

    # Balanced conjunction also attributes each field cleanly to its own page
    fused = _run_e8a_case(
        question="What were 2024 Consolidated revenue and Operating cost?",
        answer="In 2024, Consolidated revenue was 720 and Operating cost was 95.",
        pages=[
            ("E1", "group_2024", page1, 5, "text"),
            ("E2", "group_2024", page2, 41, "text"),
        ],
        cited_ids=["E1", "E2"],
    )
    assert fused.completion_status == "applied"
    assert (
        fused.completed_answer
        == "In 2024, Consolidated revenue was USD 720 million and Operating cost was HK$95 thousand."
    )

    # When frozen E1 cannot localize a multi-currency edit without emitting a new E1 error,
    # E8a safely rejects the entire proposed edit and preserves the original answer verbatim.
    page1_asym = "Consolidated Income Statement (in USD millions)\n2024 Revenue: 720\n"
    asym = _run_e8a_case(
        question="What were 2024 Revenue and Hong Kong Operating cost?",
        answer="In 2024, Revenue was 720 and Operating cost was 95.",
        pages=[
            ("E1", "group_2024", page1_asym, 5, "text"),
            ("E2", "group_2024", page2, 41, "text"),
        ],
        cited_ids=["E1", "E2"],
    )
    assert asym.completion_status == "rejected"
    assert asym.answer_changed is False
    assert asym.delivered_answer == "In 2024, Revenue was 720 and Operating cost was 95."


def test_rejects_entire_edit_when_numeric_preservation_invariant_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.finance.unit_completer as uc

    body = "Summit Corp. Income Statement (in USD millions)\nRevenue 2024: 410\n"
    monkeypatch.setattr(uc, "_format_inline_amount", lambda raw, **_: "USD 4100 million")
    res = _run_e8a_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 410.",
        pages=[("E1", "summit_2024", body, 3, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "rejected"
    assert res.answer_changed is False
    assert res.delivered_answer == "Revenue in 2024 was 410."
    assert res.numeric_invariant_passed is False
    assert "numeric_preservation_invariant_failed" in res.rejection_reasons
    assert res.field_decisions[0].decision == "rejected"


def test_coordinator_stops_on_e8a_prompt_integrity_failure(tmp_path: Path) -> None:
    input_dir = tmp_path / "pack_bad"
    (input_dir / "tessdata").mkdir(parents=True, exist_ok=True)
    ocr_bytes = b"synthetic-ocr-bad"
    (input_dir / "tessdata" / "eng.traineddata").write_bytes(ocr_bytes)
    ocr_sha = hashlib.sha256(ocr_bytes).hexdigest()

    pdf_sha = _make_pdf(
        input_dir / "pdfs" / "bad_2024.pdf",
        ["Bad Co Income Statement (in USD millions)\nRevenue 2024: 100\n"],
    )
    manifest = {
        "expected_total_pages": 1,
        "documents": [
            {"id": "bad_2024", "issuer": "Bad Co", "file": "pdfs/bad_2024.pdf", "sha256": pdf_sha}
        ],
        "questions": [{"id": "Q01", "question": "What was Bad Co Revenue in 2024?"}],
    }
    manifest_path = input_dir / "manifest.json"
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    def _bad_prompt_router(question: str, candidates: list[dict[str, Any]], documents: dict[str, Path], **_: Any) -> dict[str, Any]:
        # Intentionally malformed prompt lacking Evidence ID boundary
        ans = "Revenue in 2024 was 100."
        return {
            "model": "qwen3:4b",
            "prompt": f"Question: {question}\nCORRUPTED PROMPT WITHOUT EVIDENCE MARKERS",
            "raw_response": {"message": {"content": json.dumps({"answer": ans, "evidence_ids": ["E1"]})}},
            "status": "answered",
            "answer": ans,
            "evidence_ids": ["E1"],
            "citations": [{"source": candidates[0]["source"], "page": candidates[0]["page"]}],
            "routing_decision": {"final_route": "text", "reason": "readable_text_sufficient"},
            "request_seconds": 0.01,
        }

    outcome = run_experiment(
        config=_p3_config(e8a="deterministic_complete"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_bad",
        deps=CoordinatorDependencies(
            router=_bad_prompt_router,
            bge_m3_verifier=lambda: {"model": "bge-m3:latest", "model_id": "790764642607", "verified": True},
            bge_m3_embedder=lambda texts, **_: [[1.0, 0.0] for _ in texts],
            bge_m3_unloader=lambda: None,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    assert outcome["exit_code"] == 1
    assert outcome["blocked_case_id"] == "Q01"
    rows = [
        json.loads(line)
        for line in (Path(outcome["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    q1 = next(r for r in rows if r.get("case_id") == "Q01")
    assert q1["execution_status"] == "blocked"
    assert any("e8a_integrity_error" in err for err in q1["errors"])
