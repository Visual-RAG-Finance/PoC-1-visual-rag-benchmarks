"""CPU-only unit tests for E1 financial field validation."""

from __future__ import annotations

import copy
import json

from src.finance.validator import audit_response_record, validate_financial_answer


def _sample_evidence() -> dict[str, dict]:
    return {
        "E1": {
            "source": "sample-report",
            "page": 6,
            "route": "text",
            "body": (
                "Consolidated Statements of Operations\n"
                "Year Ended December 31, 2024 (in US$'000)\n"
                "Product revenue, net: 3,784,400\n"
                "Collaboration revenue: 35,600\n"
                "Total revenues: 3,820,000\n"
                "Net loss: (565)\n"
            ),
        },
        "E2": {
            "source": "sample-report",
            "page": 7,
            "route": "text",
            "body": "Balance Sheet as at December 31, 2023 (in US$'000)\nCash: 1,200,000\n",
        },
    }


def test_valid_complete_financial_answer_passes_without_mutation() -> None:
    answer = "In 2024, Total revenues were US$3,820,000 thousand (US$'000)."
    report = validate_financial_answer(
        question="From the 2024 Consolidated Statements of Operations (in US$'000), what were Total revenues?",
        answer=answer,
        evidence=_sample_evidence(),
        cited_ids=["E1"],
        requested_fields=["Total revenues"],
    )
    assert report.enabled is True
    assert report.passed is True
    assert report.status == "passed"
    assert report.answer_unchanged == answer
    assert report.flags == []
    assert report.resolved_citations == [
        {"evidence_id": "E1", "source": "sample-report", "page": 6}
    ]


def test_flags_missing_currency_and_scale_without_guessing_or_rewriting() -> None:
    raw_answer = "Product revenue was 3,784,400 and Total revenues were 3,820,000 in 2024."
    report = validate_financial_answer(
        question="What were Product revenue and Total revenues in 2024 (in US$'000)?",
        answer=raw_answer,
        evidence=_sample_evidence(),
        cited_ids=["E1"],
        requested_fields=["Product revenue", "Total revenues"],
    )
    codes = {flag.code for flag in report.flags}
    assert report.passed is False
    assert report.status == "flagged"
    assert report.answer_unchanged == raw_answer
    assert "MISSING_CURRENCY" in codes
    assert "MISSING_SCALE" in codes
    assert "currency" in report.missing_fields
    assert "scale" in report.missing_fields


def test_flags_currency_and_scale_mismatch() -> None:
    report = validate_financial_answer(
        question="What were Total revenues in 2024?",
        answer="Total revenues were EUR 3,820,000 million in 2024.",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    codes = {flag.code for flag in report.flags}
    assert report.passed is False
    assert "CURRENCY_MISMATCH" in codes
    assert "SCALE_MISMATCH" in codes


def test_flags_accounting_parenthesis_sign_mismatch_and_allows_explicit_negative_prose() -> None:
    positive_wrong = validate_financial_answer(
        question="What was Net loss in 2024 (in US$'000)?",
        answer="In 2024, the amount was US$565 thousand.",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    assert "SIGN_MISMATCH" in {flag.code for flag in positive_wrong.flags}

    negative_parenthesis = validate_financial_answer(
        question="What was Net loss in 2024 (in US$'000)?",
        answer="In 2024, Net loss was US$(565) thousand.",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    assert negative_parenthesis.passed is True

    negative_prose = validate_financial_answer(
        question="What was Net loss in 2024 (in US$'000)?",
        answer="In 2024, the company recorded a net loss of US$565 thousand.",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    assert negative_prose.passed is True


def test_flags_period_trap_period_mismatch_and_missing_period() -> None:
    absent_year = validate_financial_answer(
        question="What were Total revenues for the year ended December 31, 2025?",
        answer="Total revenues were US$3,820,000 thousand in 2024.",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    assert "EVIDENCE_MISSING_REQUESTED_PERIOD" in {flag.code for flag in absent_year.flags}

    wrong_answer_year = validate_financial_answer(
        question="What were Total revenues in 2024?",
        answer="Total revenues were US$3,820,000 thousand in 2025.",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    assert "PERIOD_MISMATCH" in {flag.code for flag in wrong_answer_year.flags}

    missing_year = validate_financial_answer(
        question="In which fiscal year were Total revenues US$3,820,000 thousand?",
        answer="Total revenues were US$3,820,000 thousand.",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    assert "MISSING_PERIOD" in {flag.code for flag in missing_year.flags}


def test_flags_missing_requested_fields_and_dual_unit_omissions() -> None:
    report = validate_financial_answer(
        question="Calculate the increase in Rupees and % from 2023 to 2024.",
        answer="The increase was Rupees 15,000.",
        evidence={
            "E1": {
                "source": "mdf",
                "page": 4,
                "body": "Statement of Financial Activities 2023 2024 Rupees 15,000",
            }
        },
        cited_ids=["E1"],
        requested_fields=["Funds Utilized", "Operating Costs share"],
    )
    missing_fields = [f.field for f in report.flags if f.code == "MISSING_REQUESTED_FIELD"]
    assert "Funds Utilized" in missing_fields
    assert "Operating Costs share" in missing_fields
    assert "dual_units" in missing_fields


def test_refusal_protocol_and_citation_validation() -> None:
    valid_refusal = validate_financial_answer(
        question="What was NVIDIA revenue in FY2025?",
        answer="NOT_COVERED",
        evidence=_sample_evidence(),
        cited_ids=[],
    )
    assert valid_refusal.passed is True
    assert valid_refusal.status == "refusal_valid"

    refusal_with_id = validate_financial_answer(
        question="What was NVIDIA revenue in FY2025?",
        answer="NOT_COVERED",
        evidence=_sample_evidence(),
        cited_ids=["E1"],
    )
    assert refusal_with_id.passed is False
    assert "REFUSAL_WITH_CITATIONS" in {f.code for f in refusal_with_id.flags}

    semantic_refusal = validate_financial_answer(
        question="What will stock price be in FY2026?",
        answer="Not covered by the supplied documents.",
        evidence=_sample_evidence(),
        cited_ids=[],
    )
    assert semantic_refusal.passed is False
    assert "INVALID_REFUSAL_PROTOCOL" in {f.code for f in semantic_refusal.flags}

    bad_citation = validate_financial_answer(
        question="What were Total revenues?",
        answer="US$3,820,000 thousand in 2024.",
        evidence=_sample_evidence(),
        cited_ids=["E9"],
    )
    assert "UNKNOWN_EVIDENCE_ID" in {f.code for f in bad_citation.flags}


def test_non_monetary_stock_code_answer_not_falsely_flagged_for_currency() -> None:
    report = validate_financial_answer(
        question="Under which accounting standard were results prepared and what is the stock code?",
        answer="Prepared under U.S. GAAP; stock code 06160.",
        evidence={
            "E1": {
                "source": "2025032701037",
                "page": 1,
                "body": "Stock Code: 06160\nPrepared under U.S. GAAP.\nTotal revenues US$3.8 billion.",
            }
        },
        cited_ids=["E1"],
    )
    assert report.passed is True


def test_audit_response_record_parses_prompt_and_preserves_input() -> None:
    record = {
        "type": "query",
        "case_id": "SYNTH-01",
        "selected_evidence": [
            {"id": "E1", "source": "mdf", "page": 4, "route": "image"},
        ],
        "prompt": (
            "Answer only using the supplied pages.\n\n"
            "Question: What were Total Assets as at 30 June 2024 (in Rupees)?\n\n"
            "Evidence ID: E1\n"
            "Source page text:\n"
            "Statement of Financial Position as at 30 June 2024\n"
            "Rupees\nTotal Assets 125,400,000\n"
        ),
        "status": "answered",
        "answer": "Total Assets were 125,400,000.",
        "citations": [{"source": "mdf", "page": 4}],
        "raw_response": {"message": {"content": json.dumps({"answer": "Total Assets were 125,400,000.", "evidence_ids": ["E1"]})}},
    }
    snapshot = copy.deepcopy(record)
    report = audit_response_record(record)
    assert record == snapshot
    assert report.passed is False
    assert "MISSING_CURRENCY" in {flag.code for flag in report.flags}
    assert report.resolved_citations == [{"evidence_id": "E1", "source": "mdf", "page": 4}]


def test_validation_feature_toggle_disabled() -> None:
    report = validate_financial_answer(
        question="What were revenues?",
        answer="100",
        evidence=_sample_evidence(),
        cited_ids=[],
        enabled=False,
    )
    assert report.enabled is False
    assert report.status == "disabled"
    assert report.passed is None
    assert report.flags == []
    assert report.answer_unchanged == "100"
