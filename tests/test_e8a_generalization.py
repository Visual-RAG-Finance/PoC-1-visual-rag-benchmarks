"""CPU-only generalization, ISO 4217, counterfactual, and traceability TDD tests for E8a.

Verifies Tin's mandatory anti-overfitting & generalization requirements (Issue #46):
- Zero hardcoded benchmark question IDs, document names, company names, or expected answers.
- Dynamic extraction using general ISO 4217 codes, symbols, and aliases (including EUR, GBP,
  JPY, KHR, CHF, CAD, AUD, KRW, THB, ZAR, etc.).
- Strict non-inference on ambiguous symbols ($, ¥, £, Rs., kr).
- All six counterfactual transformations (currency swap, company swap, period/value swap,
  currency removal, conflicting currency injection, mixed currency/scale tables).
- Hard verbatim traceability of every added currency and scale to its verified evidence span.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from src.finance.unit_completer import (
    AMBIGUOUS_SYMBOL_POLICY,
    ISO_4217_ACTIVE_CODES,
    complete_financial_answer,
)
from src.finance.validator import validate_financial_answer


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
) -> tuple[Any, dict[str, str]]:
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
    initial_e1 = validate_financial_answer(
        question=question,
        answer=answer,
        evidence=ev_refs,
        cited_ids=cited_ids,
        enabled=True,
    )
    result = complete_financial_answer(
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
    return result, {eid: body for eid, _, body, _, _ in pages}


def _assert_traceable_spans(result: Any, bodies: dict[str, str]) -> None:
    """Assert every applied currency and scale has an exact verbatim slice in cited body."""
    for fd in result.field_decisions:
        if fd.decision != "applied":
            continue
        assert fd.evidence_id in bodies
        body = bodies[fd.evidence_id]
        assert fd.evidence_offsets is not None
        es, ee = fd.evidence_offsets
        assert 0 <= es < ee <= len(body)
        if fd.added_currency is not None:
            assert fd.currency_source_span, f"Missing currency_source_span on {fd}"
            assert fd.currency_source_offsets is not None
            cs, ce = fd.currency_source_offsets
            assert 0 <= cs < ce <= len(body)
            assert body[cs:ce] == fd.currency_source_span
        if fd.added_scale is not None:
            assert fd.scale_source_span, f"Missing scale_source_span on {fd}"
            assert fd.scale_source_offsets is not None
            ss, se = fd.scale_source_offsets
            assert 0 <= ss < se <= len(body)
            assert body[ss:se] == fd.scale_source_span


# ---------------------------------------------------------------------------
# 1. ISO 4217 Reference Coverage & Non-development-v1 Currencies
# ---------------------------------------------------------------------------


def test_iso4217_reference_covers_standard_global_currencies_and_policy_metadata() -> None:
    for code in ("EUR", "GBP", "JPY", "KHR", "CHF", "CAD", "AUD", "KRW", "THB", "MYR", "ZAR", "BRL", "AED", "SEK", "SGD", "USD"):
        assert code in ISO_4217_ACTIVE_CODES
    assert len(ISO_4217_ACTIVE_CODES) >= 140
    for amb in ("$", "¥", "£", "Rs.", "kr"):
        assert amb in AMBIGUOUS_SYMBOL_POLICY


@pytest.mark.parametrize(
    ("header_unit", "expected_cur", "expected_scale", "expected_text"),
    [
        ("(in EUR millions)", "EUR", "million", "In 2024, Operating revenue was EUR 3,450 million."),
        ("(in GBP thousands)", "GBP", "thousand", "In 2024, Operating revenue was GBP 3,450 thousand."),
        ("(in JPY billions)", "JPY", "billion", "In 2024, Operating revenue was JPY 3,450 billion."),
        ("(in KHR millions)", "KHR", "million", "In 2024, Operating revenue was KHR 3,450 million."),
        ("(in CHF millions)", "CHF", "million", "In 2024, Operating revenue was CHF 3,450 million."),
        ("(in CAD thousands)", "CAD", "thousand", "In 2024, Operating revenue was CAD 3,450 thousand."),
        ("(in THB millions)", "THB", "million", "In 2024, Operating revenue was THB 3,450 million."),
        ("(in KRW billions)", "KRW", "billion", "In 2024, Operating revenue was KRW 3,450 billion."),
        ("(in € millions)", "€", "million", "In 2024, Operating revenue was €3,450 million."),
    ],
)
def test_non_dev_currencies_resolve_dynamically_with_traceable_spans(
    header_unit: str,
    expected_cur: str,
    expected_scale: str,
    expected_text: str,
) -> None:
    body = (
        f"Meridian Dynamics AG Consolidated Statement of Income\n"
        f"{header_unit}\n"
        f"| Line Item | 2024 | 2023 |\n"
        f"| --- | ---: | ---: |\n"
        f"| Operating revenue | 3,450 | 3,120 |\n"
    )
    res, bodies = _run_case(
        question="What was Operating revenue in 2024?",
        answer="In 2024, Operating revenue was 3,450.",
        pages=[("E1", "meridian_2024", body, 4, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == expected_text
    assert res.field_decisions[0].added_currency == expected_cur
    assert res.field_decisions[0].added_scale == expected_scale
    _assert_traceable_spans(res, bodies)


def test_unscaled_non_e1_iso_currency_chf_resolves_via_local_helper_and_logs_limitation() -> None:
    body = (
        "Helvetia Precision AG Annual Statement\n"
        "Amounts in CHF\n"
        "Operating profit 2024: 940,250\n"
    )
    res, bodies = _run_case(
        question="What was Operating profit in 2024?",
        answer="Operating profit in 2024 was 940,250.",
        pages=[("E1", "helvetia_2024", body, 7, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == "Operating profit in 2024 was CHF 940,250."
    assert res.field_decisions[0].added_currency == "CHF"
    assert res.field_decisions[0].added_scale is None
    assert "frozen_e1_unrecognized_currency:CHF" in res.shared_validator_limitations
    _assert_traceable_spans(res, bodies)


def test_contextual_iso_codes_do_not_false_trigger_on_allcaps_english_headings() -> None:
    body = (
        "ALL REGIONS TOP PERFORMANCE SUMMARY\n"
        "TRY NEW MARKETS AND PENETRATION REVIEW\n"
        "Revenue 2024: 500\n"
    )
    res, _ = _run_case(
        question="What was Revenue in 2024 in dollars?",
        answer="Revenue in 2024 was 500.",
        pages=[("E1", "caps_2024", body, 2, "text")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is False
    assert res.completion_status == "skipped"

    # Explicit unit banner with TRY DOES work dynamically
    body_try = (
        "Anatolia Industrial AS Income Statement\n"
        "Amounts in TRY millions\n"
        "Revenue 2024: 500\n"
    )
    res_try, bodies_try = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 500.",
        pages=[("E1", "anatolia_2024", body_try, 2, "text")],
        cited_ids=["E1"],
    )
    assert res_try.completion_status == "applied"
    assert res_try.completed_answer == "Revenue in 2024 was TRY 500 million."
    _assert_traceable_spans(res_try, bodies_try)


# ---------------------------------------------------------------------------
# 2. Ambiguous Symbol Non-Inference ($, ¥, £, Rs., kr)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("symbol", "forbidden_codes"),
    [
        ("$", ("USD", "SGD", "HKD", "CAD", "AUD")),
        ("¥", ("JPY", "CNY")),
        ("£", ("GBP", "EGP")),
        ("Rs.", ("PKR", "INR", "LKR")),
    ],
)
def test_ambiguous_symbols_preserved_literally_without_inferring_iso_code(
    symbol: str,
    forbidden_codes: tuple[str, ...],
) -> None:
    body = (
        f"Global Unfamiliar Issuer Corp. Statement of Operations\n"
        f"({symbol} in millions)\n"
        f"Revenue 2024: 615\n"
    )
    res, bodies = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 615.",
        pages=[("E1", "unfamiliar_2024", body, 3, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.field_decisions[0].added_currency == symbol
    for code in forbidden_codes:
        assert code not in (res.completed_answer or "")
    _assert_traceable_spans(res, bodies)


# ---------------------------------------------------------------------------
# 3. Six Mandatory Counterfactual Regression Tests (Requirement 7)
# ---------------------------------------------------------------------------


def test_counterfactual_1_change_currency_preserving_company_and_values() -> None:
    outputs: dict[str, str] = {}
    for code in ("EUR", "GBP", "JPY", "KHR", "CHF"):
        body = (
            f"Vanguard Synthetic Holdings Statement of Income\n"
            f"(in {code} millions)\n"
            f"Net revenue 2024: 7,820\n"
        )
        res, bodies = _run_case(
            question="What was Net revenue in 2024?",
            answer="Net revenue in 2024 was 7,820.",
            pages=[("E1", "vanguard_syn", body, 6, "text")],
            cited_ids=["E1"],
        )
        assert res.completion_status == "applied"
        outputs[code] = res.completed_answer
        _assert_traceable_spans(res, bodies)

    assert outputs == {
        "EUR": "Net revenue in 2024 was EUR 7,820 million.",
        "GBP": "Net revenue in 2024 was GBP 7,820 million.",
        "JPY": "Net revenue in 2024 was JPY 7,820 million.",
        "KHR": "Net revenue in 2024 was KHR 7,820 million.",
        "CHF": "Net revenue in 2024 was CHF 7,820 million.",
    }


def test_counterfactual_2_change_company_preserving_currency_and_values() -> None:
    issuers = (
        "Zurich Alpine Manufacturing AG",
        "Singapore Maritime Logistics Pte Ltd",
        "American Pacific Retail Inc.",
        "Phnom Penh Agri Ventures Co.",
    )
    results_dollar = []
    results_chf = []
    for issuer in issuers:
        body_dollar = f"{issuer} Income Statement\n($ in millions)\nRevenue 2024: 1,950\n"
        res_d, b_d = _run_case(
            question=f"What was {issuer} Revenue in 2024?",
            answer="Revenue in 2024 was 1,950.",
            pages=[("E1", "doc_d", body_dollar, 1, "text")],
            cited_ids=["E1"],
        )
        assert res_d.completion_status == "applied"
        results_dollar.append(res_d.completed_answer)
        _assert_traceable_spans(res_d, b_d)

        body_chf = f"{issuer} Income Statement\n(in CHF thousands)\nRevenue 2024: 1,950\n"
        res_c, b_c = _run_case(
            question=f"What was {issuer} Revenue in 2024?",
            answer="Revenue in 2024 was 1,950.",
            pages=[("E1", "doc_c", body_chf, 1, "text")],
            cited_ids=["E1"],
        )
        assert res_c.completion_status == "applied"
        results_chf.append(res_c.completed_answer)
        _assert_traceable_spans(res_c, b_c)

    # Identical output regardless of company nationality or name!
    assert results_dollar == ["Revenue in 2024 was $1,950 million."] * len(issuers)
    assert results_chf == ["Revenue in 2024 was CHF 1,950 thousand."] * len(issuers)


def test_counterfactual_3_change_reporting_period_and_numerical_values() -> None:
    variants = [
        ("FY2021", "1,234.56", "EUR", "millions", "EUR 1,234.56 million"),
        ("Q3 2026", "98,765.40", "CHF", "thousands", "CHF 98,765.40 thousand"),
        ("2028", "(9,088)", "GBP", "billions", "GBP (9,088) billion"),
    ]
    for period, value, cur, scale_hdr, expected_tok in variants:
        body = (
            f"Orbit Energy Corp. Financial Schedule\n"
            f"(in {cur} {scale_hdr})\n"
            f"| Line Item | {period} |\n"
            f"| --- | ---: |\n"
            f"| Operating cash flow | {value} |\n"
        )
        res, bodies = _run_case(
            question=f"What was Operating cash flow in {period}?",
            answer=f"In {period}, Operating cash flow was {value}.",
            pages=[("E1", "orbit_var", body, 5, "text")],
            cited_ids=["E1"],
        )
        assert res.completion_status == "applied"
        assert res.completed_answer == f"In {period}, Operating cash flow was {expected_tok}."
        _assert_traceable_spans(res, bodies)


def test_counterfactual_4_remove_currency_evidence_entirely() -> None:
    # Scale banner remains, currency completely removed -> add scale only, NEVER invent currency!
    body_scale_only = (
        "Geneva Robotics AG Income Statement\n"
        "(in millions)\n"
        "Revenue 2024: 4,100\n"
    )
    res_s, bodies_s = _run_case(
        question="What was Geneva Robotics AG Revenue in 2024 in CHF?",
        answer="Revenue in 2024 was 4,100.",
        pages=[("E1", "geneva_no_cur", body_scale_only, 3, "text")],
        cited_ids=["E1"],
    )
    assert res_s.completion_status == "applied"
    assert res_s.completed_answer == "Revenue in 2024 was 4,100 million."
    assert res_s.field_decisions[0].added_currency is None
    assert res_s.field_decisions[0].added_scale == "million"
    _assert_traceable_spans(res_s, bodies_s)

    # Both currency and scale removed -> skip completely
    body_none = "Geneva Robotics AG Income Statement\nRevenue 2024: 4,100\n"
    res_n, _ = _run_case(
        question="What was Geneva Robotics AG Revenue in 2024 in USD millions?",
        answer="Revenue in 2024 was 4,100.",
        pages=[("E1", "geneva_none", body_none, 3, "text")],
        cited_ids=["E1"],
    )
    assert res_n.answer_changed is False
    assert res_n.completion_status == "skipped"


def test_counterfactual_5_introduce_conflicting_currency_evidence() -> None:
    body_conflict = (
        "Cross-Border Consolidated Summary\n"
        "(Amounts in EUR and CHF millions)\n"
        "Revenue 2024: 2,200\n"
    )
    res, _ = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 2,200.",
        pages=[("E1", "cross_conflict", body_conflict, 9, "text")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is False
    assert res.completion_status == "skipped"
    assert res.delivered_answer == "Revenue in 2024 was 2,200."


def test_counterfactual_6_mixed_currency_and_scale_tables() -> None:
    body_mixed = (
        "| Segment Metric | 2024 (JPY billions) | 2023 (KHR millions) |\n"
        "| --- | ---: | ---: |\n"
        "| Operating revenue | 412 | 95,400 |\n"
    )
    res, bodies = _run_case(
        question="What was Operating revenue in 2024 and 2023?",
        answer="Operating revenue was 412 in 2024 and 95,400 in 2023.",
        pages=[("E1", "apac_mixed", body_mixed, 12, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert (
        res.completed_answer
        == "Operating revenue was JPY 412 billion in 2024 and KHR 95,400 million in 2023."
    )
    _assert_traceable_spans(res, bodies)


# ---------------------------------------------------------------------------
# 4. Traceability Rejection Invariant & Static Anti-Overfitting Audit
# ---------------------------------------------------------------------------


def test_rejects_edit_if_unit_traceability_invariant_is_violated(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.finance.unit_completer as uc

    orig_extract = uc._extract_evidence_entries

    def _bad_offsets(page: Any) -> list[Any]:
        entries = orig_extract(page)
        # Corrupt currency_source_offsets so body slice no longer matches span
        return [
            uc._EvidenceEntry(
                **{
                    **e.__dict__,
                    "currency_source_offsets": (0, 2),
                    "currency_source_span": "FABRICATED_SPAN",
                }
            )
            for e in entries
        ]

    monkeypatch.setattr(uc, "_extract_evidence_entries", _bad_offsets)
    body = "Nordic Grid Corp. Income Statement\n(in EUR millions)\nRevenue 2024: 610\n"
    res, _ = _run_case(
        question="What was Revenue in 2024?",
        answer="Revenue in 2024 was 610.",
        pages=[("E1", "nordic_bad_trace", body, 2, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "rejected"
    assert res.answer_changed is False
    assert any("traceability" in r for r in res.rejection_reasons)


def test_anti_overfitting_no_hardcoded_benchmark_ids_or_issuers_in_e8a_source() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    e8a_files = [
        repo_root / "src" / "finance" / "unit_completer.py",
        repo_root / "src" / "finance" / "table_reconstructor.py",
        repo_root / "src" / "finance" / "contextual_inheritance.py",
        repo_root / "src" / "evaluation" / "e8a_replay.py",
    ]
    forbidden_tokens = (
        "Starbucks",
        "Coca-Cola",
        "Grainger",
        "Singapore_Heart_Foundation",
        "Sindh_Social_Protection",
        "CLP_2024",
        "Apple",
        "BeOne",
        "unseen-v1",
        "development-v1",
    )
    for path in e8a_files:
        text = path.read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok.casefold() not in text.casefold(), f"Found benchmark token {tok!r} in {path.name}"
