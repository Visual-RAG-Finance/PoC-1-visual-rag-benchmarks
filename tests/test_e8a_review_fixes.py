"""CPU-only TDD regression tests for Tin's PR #47 review findings (commit 51d8ad6).

Covers:
1. Existing VALUE_CONTEXT_MISMATCH handling (skip unlocalized/mismatched fields,
   reject if mismatch persists on edited field or newly introduced, allow partial
   completion when mismatch is isolated to an unrelated unedited field).
2. Explicit activation_sources tracking (e1_missing_currency, e1_missing_scale,
   local_currency_detector) and proof local_currency_detector cannot bypass
   ambiguity, OCR, or evidence requirements.
3. Field-level remaining omission tracking (remaining_currency_omission,
   remaining_scale_omission) independent of E1 overall verdict and accurate
   partial completion classification.
"""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from src.finance.unit_completer import complete_financial_answer
from src.finance.validator import ValidationFlag, ValidationReport, validate_financial_answer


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


def _run_case(
    *,
    question: str,
    answer: str,
    pages: list[tuple[str, str, str, int, str]],
    cited_ids: list[str],
    initial_e1_override: ValidationReport | dict[str, Any] | None = None,
) -> Any:
    prompt = _build_text_prompt(question, [(eid, body) for eid, _, body, _, _ in pages])
    prompt_sha = _sha256_text(prompt)
    ev_meta = [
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
            "extraction_limitation": None,
        }
        for eid, source, body, page_num, route in pages
    ]
    ev_refs = {
        eid: {"source": source, "page": page_num, "route": route, "body": body}
        for eid, source, body, page_num, route in pages
    }
    initial_e1 = (
        initial_e1_override
        if initial_e1_override is not None
        else validate_financial_answer(
            question=question,
            answer=answer,
            evidence=ev_refs,
            cited_ids=cited_ids,
            enabled=True,
        )
    )
    return complete_financial_answer(
        question=question,
        answer=answer,
        answer_status="answered",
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
        executed_route="text",
        reader_model="qwen3:4b",
        crops=[],
        final_answer_source="reader",
        calculation_status="disabled",
    )


# ---------------------------------------------------------------------------
# 1. Existing VALUE_CONTEXT_MISMATCH, New Mismatches & Unrelated Field Mismatches
# ---------------------------------------------------------------------------


def test_existing_value_context_mismatch_on_period_swapped_value_skips_conservatively() -> None:
    body = (
        "Boreal Energy Corp. Statement of Income (in USD millions)\n"
        "2024 Revenue: 100\n"
        "2023 Revenue: 200\n"
    )
    # Answer mistakenly quotes 2023 value (200) for 2024 -> frozen E1 flags VALUE_CONTEXT_MISMATCH
    res = _run_case(
        question="What was Revenue in 2024?",
        answer="2024 Revenue was 200.",
        pages=[("E1", "boreal_2024", body, 4, "text")],
        cited_ids=["E1"],
    )
    assert any(f["code"] == "VALUE_CONTEXT_MISMATCH" for f in res.e1_flags_before)
    assert res.answer_changed is False
    assert res.completion_status == "skipped"
    assert res.delivered_answer == "2024 Revenue was 200."


def test_existing_value_context_mismatch_persisting_after_revalidation_rejects_edit() -> None:
    # Two rows in 2024 where frozen E1 picks the other row by question label overlap and
    # flags VALUE_CONTEXT_MISMATCH on 420 both before and after unit completion.
    body = (
        "Vertex Marine Holdings Income Statement (in USD millions)\n"
        "2024 Operating revenue: 420\n"
        "2024 Consolidated operating revenue net: 950\n"
    )
    res = _run_case(
        question="What was Consolidated operating revenue net in 2024?",
        answer="In 2024, Operating revenue was 420.",
        pages=[("E1", "vertex_2024", body, 5, "text")],
        cited_ids=["E1"],
    )
    assert any(f["code"] == "VALUE_CONTEXT_MISMATCH" for f in res.e1_flags_before)
    # Must NOT accept an edit while VALUE_CONTEXT_MISMATCH persists on the edited field!
    assert res.answer_changed is False
    assert res.completion_status in ("skipped", "rejected")
    assert res.delivered_answer == "In 2024, Operating revenue was 420."


def test_newly_introduced_value_context_mismatch_is_rejected_even_when_prior_vcm_existed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.finance.unit_completer as uc

    body = (
        "Cascade Mining Ltd. Financial Summary (in USD millions)\n"
        "2024 Gross revenue: 320\n"
        "2023 Gross revenue: 180\n"
    )
    initial_e1 = {
        "enabled": True,
        "status": "flagged",
        "passed": False,
        "flags": [
            {
                "code": "MISSING_CURRENCY",
                "severity": "error",
                "field": "currency",
                "message": "Answer states numeric values without currency; matched evidence context indicates ['USD'].",
                "evidence_ids": ["E1"],
            },
            {
                "code": "MISSING_SCALE",
                "severity": "error",
                "field": "scale",
                "message": "Answer omits scale; matched evidence context indicates ['millions'].",
                "evidence_ids": ["E1"],
            },
            {
                "code": "VALUE_CONTEXT_MISMATCH",
                "severity": "error",
                "field": "value",
                "message": "Answer numeric value(s) ['999'] do not match the evidence context for period(s) ['2024'].",
                "evidence_ids": ["E1"],
            },
        ],
    }

    # Simulate revalidation emitting a brand-new VALUE_CONTEXT_MISMATCH for '320' alongside '999'
    def _fake_validate(*args: Any, **kwargs: Any) -> ValidationReport:
        return ValidationReport(
            enabled=True,
            status="flagged",
            passed=False,
            answer_unchanged=kwargs.get("answer", ""),
            resolved_citations=[{"evidence_id": "E1", "source": "cascade_2024", "page": 3}],
            detected_evidence_context={},
            detected_answer_fields={},
            flags=[
                ValidationFlag(
                    code="VALUE_CONTEXT_MISMATCH",
                    severity="error",
                    field="value",
                    message="Answer numeric value(s) ['999'] do not match the evidence context for period(s) ['2024'].",
                    evidence_ids=["E1"],
                ),
                ValidationFlag(
                    code="VALUE_CONTEXT_MISMATCH",
                    severity="error",
                    field="value",
                    message="Answer numeric value(s) ['320'] do not match the evidence context for period(s) ['2024'].",
                    evidence_ids=["E1"],
                ),
            ],
            missing_fields=[],
            mismatches=["value"],
        )

    monkeypatch.setattr(uc, "validate_financial_answer", _fake_validate)
    res = _run_case(
        question="What was Gross revenue in 2024?",
        answer="In 2024, Gross revenue was 320.",
        pages=[("E1", "cascade_2024", body, 3, "text")],
        cited_ids=["E1"],
        initial_e1_override=initial_e1,
    )
    assert res.completion_status == "rejected"
    assert res.answer_changed is False
    assert any("value_context_mismatch" in r.casefold() for r in res.rejection_reasons)


def test_unrelated_existing_value_context_mismatch_allows_partial_completion_on_clean_field() -> None:
    body = (
        "Delta Freight Group Consolidated Results (in USD millions)\n"
        "2024 Freight revenue: 320\n"
        "2023 Freight revenue: 290\n"
        "2024 Warehouse expense: 110\n"
        "2023 Warehouse expense: 95\n"
    )
    # Claim 1 (2024 Freight revenue: 320) is clean & directly aligned.
    # Claim 2 (2024 Warehouse expense: 95) has an existing VALUE_CONTEXT_MISMATCH (95 is 2023's value!).
    res = _run_case(
        question="What were Freight revenue and Warehouse expense in 2024?",
        answer="In 2024, Freight revenue was 320; in 2024, Warehouse expense was 95.",
        pages=[("E1", "delta_2024", body, 6, "text")],
        cited_ids=["E1"],
    )
    assert any(f["code"] == "VALUE_CONTEXT_MISMATCH" for f in res.e1_flags_before)
    assert res.completion_status == "partial"
    assert res.completed_answer == "In 2024, Freight revenue was USD 320 million; in 2024, Warehouse expense was 95."
    by_raw = {d.numeric_raw: d for d in res.field_decisions}
    assert by_raw["320"].decision == "applied"
    assert by_raw["320"].remaining_currency_omission is False
    assert by_raw["320"].remaining_scale_omission is False
    assert by_raw["95"].decision == "skipped"
    assert by_raw["95"].remaining_currency_omission is True
    assert by_raw["95"].remaining_scale_omission is True
    # Unrelated mismatch on 95 stays visible in e1_flags_after
    assert any(f["code"] == "VALUE_CONTEXT_MISMATCH" for f in res.e1_flags_after)


def test_unlocalizable_existing_value_context_mismatch_skips_conservatively() -> None:
    body = "Orion Logistics Income Statement (in USD millions)\n2024 Revenue: 500\n"
    malformed_vcm_e1 = {
        "enabled": True,
        "status": "flagged",
        "passed": False,
        "flags": [
            {
                "code": "MISSING_CURRENCY",
                "severity": "error",
                "field": "currency",
                "message": "Missing currency.",
                "evidence_ids": ["E1"],
            },
            {
                "code": "VALUE_CONTEXT_MISMATCH",
                "severity": "error",
                "field": "value",
                "message": "Unlocalized context mismatch without value list.",
                "evidence_ids": ["E1"],
            },
        ],
    }
    res = _run_case(
        question="What was Revenue in 2024?",
        answer="In 2024, Revenue was 500.",
        pages=[("E1", "orion_2024", body, 2, "text")],
        cited_ids=["E1"],
        initial_e1_override=malformed_vcm_e1,
    )
    assert res.answer_changed is False
    assert res.completion_status == "skipped"


# ---------------------------------------------------------------------------
# 2. Explicit Activation Source Recording & Local Detector Safety Enforcement
# ---------------------------------------------------------------------------


def test_records_explicit_activation_sources_for_e1_and_local_currency_detector() -> None:
    # A. Both e1_missing_currency and e1_missing_scale
    res_eur = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 800.",
        pages=[("E1", "euro_co", "Euro Co (in EUR millions)\n2024 Revenue: 800\n", 1, "text")],
        cited_ids=["E1"],
    )
    assert res_eur.activation_sources == ["e1_missing_currency", "e1_missing_scale"]

    # B. e1_missing_scale only (currency already present)
    res_scl = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was EUR 800.",
        pages=[("E1", "euro_co", "Euro Co (in EUR millions)\n2024 Revenue: 800\n", 1, "text")],
        cited_ids=["E1"],
    )
    assert res_scl.activation_sources == ["e1_missing_scale"]

    # C. e1_missing_currency only (scale already present)
    res_cur = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 800 million.",
        pages=[("E1", "euro_co", "Euro Co (in EUR millions)\n2024 Revenue: 800\n", 1, "text")],
        cited_ids=["E1"],
    )
    assert res_cur.activation_sources == ["e1_missing_currency"]

    # D. e1_missing_scale + local_currency_detector (CHF unsupported by frozen E1)
    res_chf_scaled = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 800.",
        pages=[("E1", "chf_co", "Swiss Co (in CHF millions)\n2024 Revenue: 800\n", 1, "text")],
        cited_ids=["E1"],
    )
    assert res_chf_scaled.activation_sources == ["e1_missing_scale", "local_currency_detector"]
    assert res_chf_scaled.completed_answer == "Revenue in 2024 was CHF 800 million."

    # E. local_currency_detector alone (unscaled CHF unsupported by frozen E1)
    res_chf_unscaled = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 800.",
        pages=[("E1", "chf_co", "Swiss Co\nAmounts in CHF\n2024 Revenue: 800\n", 1, "text")],
        cited_ids=["E1"],
    )
    assert res_chf_unscaled.activation_sources == ["local_currency_detector"]
    assert res_chf_unscaled.completed_answer == "Revenue in 2024 was CHF 800."


def test_local_currency_detector_cannot_bypass_ambiguity_ocr_or_evidence_requirements() -> None:
    # 1. Conflicting non-E1 currencies -> must skip!
    res_conflict = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 500.",
        pages=[("E1", "c1", "Report\nAmounts in CHF and CAD\n2024 Revenue: 500\n", 1, "text")],
        cited_ids=["E1"],
    )
    assert res_conflict.answer_changed is False
    assert res_conflict.completion_status == "skipped"

    # 2. Nearby non-governing CHF mention -> cannot establish scope!
    res_nearby = _run_case(
        question="What was Total grant cost in 2024?",
        answer="Total grant cost in 2024 was 500.",
        pages=[
            (
                "E1",
                "c2",
                "Footnote: Travel stipend is CHF 50 per day.\n\nSchedule\n2024 Total grant cost: 500\n",
                1,
                "text",
            )
        ],
        cited_ids=["E1"],
    )
    assert res_nearby.answer_changed is False

    # 3. Noisy OCR header with CHF -> must skip!
    res_noisy = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 500.",
        pages=[("E1", "c3", "Am0unts !n CHF/CAD??? @##\n2024 Revenue: 500\n", 1, "image")],
        cited_ids=["E1"],
    )
    assert res_noisy.answer_changed is False

    # 4. Repeated value with conflicting non-E1 units -> must skip!
    res_rep = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 500.",
        pages=[
            (
                "E1",
                "c4",
                "Table A (in CHF)\n2024 Revenue: 500\n\nTable B (in CAD)\n2024 Revenue: 500\n",
                1,
                "text",
            )
        ],
        cited_ids=["E1"],
    )
    assert res_rep.answer_changed is False
    assert res_rep.completion_status == "skipped"

    # 5. Value not present in cited CHF page -> must skip!
    res_missing_val = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 999.",
        pages=[("E1", "c5", "Swiss Co\nAmounts in CHF\n2024 Revenue: 500\n", 1, "text")],
        cited_ids=["E1"],
    )
    assert res_missing_val.answer_changed is False
    assert res_missing_val.completion_status == "skipped"


# ---------------------------------------------------------------------------
# 3. Field-Level Remaining Omissions & Accurate Partial Classification
# ---------------------------------------------------------------------------


def test_field_level_remaining_omissions_and_partial_classification_independent_of_e1_verdict() -> None:
    # Case A: Single field missing BOTH currency and scale; evidence only governs scale (in millions),
    # NO currency in evidence. E8a resolves scale only -> remaining_currency_omission=True -> PARTIAL!
    body_scale_only = "Helios Systems Income Statement\n(in millions)\n2024 Revenue: 1,250\n"
    res_single_partial = _run_case(
        question="What was Revenue in 2024 in USD?",
        answer="In 2024, Revenue was 1,250.",
        pages=[("E1", "helios_2024", body_scale_only, 2, "text")],
        cited_ids=["E1"],
    )
    assert res_single_partial.completion_status == "partial"
    assert res_single_partial.completed_answer == "In 2024, Revenue was 1,250 million."
    fd = res_single_partial.field_decisions[0]
    assert fd.added_scale == "million"
    assert fd.added_currency is None
    assert fd.remaining_currency_omission is True
    assert fd.remaining_scale_omission is False
    assert res_single_partial.remaining_currency_omission_count == 1
    assert res_single_partial.remaining_scale_omission_count == 0

    # Case B: Two monetary fields; Field 1 fully resolved, Field 2 skipped for both -> PARTIAL!
    body_two = (
        "Table A (in EUR millions)\n"
        "2024 Core revenue: 620\n"
        "\n"
        "Table B (in EUR and CHF thousands)\n"
        "2024 Licensing income: 85\n"
    )
    res_two_partial = _run_case(
        question="What were Core revenue and Licensing income in 2024?",
        answer="In 2024, Core revenue was 620 and Licensing income was 85.",
        pages=[("E1", "dual_tbl", body_two, 4, "text")],
        cited_ids=["E1"],
    )
    assert res_two_partial.completion_status == "partial"
    by_raw = {d.numeric_raw: d for d in res_two_partial.field_decisions}
    assert by_raw["620"].remaining_currency_omission is False
    assert by_raw["620"].remaining_scale_omission is False
    assert by_raw["85"].remaining_currency_omission is True
    assert by_raw["85"].remaining_scale_omission is True
    assert res_two_partial.remaining_currency_omission_count == 1
    assert res_two_partial.remaining_scale_omission_count == 1

    # Case C: Fully resolved answer -> zero remaining omissions -> APPLIED!
    body_full = "Table A (in EUR millions)\n2024 Core revenue: 620\n"
    res_full = _run_case(
        question="What was Core revenue in 2024?",
        answer="In 2024, Core revenue was 620.",
        pages=[("E1", "full_tbl", body_full, 4, "text")],
        cited_ids=["E1"],
    )
    assert res_full.completion_status == "applied"
    assert res_full.remaining_currency_omission_count == 0
    assert res_full.remaining_scale_omission_count == 0
    assert res_full.field_decisions[0].remaining_currency_omission is False
    assert res_full.field_decisions[0].remaining_scale_omission is False
