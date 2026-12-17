"""CPU-only TDD tests for Story 1 E8a V4 (blank-line-resilient multi-row table headers).

All fixtures are purely synthetic (fictional issuers, diverse currencies, unrelated years,
and synthetic amounts) with zero private benchmark data or question IDs.
"""

from __future__ import annotations

import hashlib
from typing import Any

from src.core.experiment_config import ExperimentConfig
from src.finance.unit_completer import (
    E8A_V3B_RULE_VERSION,
    E8A_V4_RULE_VERSION,
    complete_financial_answer,
)
from src.finance.validator import validate_financial_answer


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_prompt(question: str, pages: list[tuple[str, str]]) -> str:
    prompt = (
        "Answer only using the supplied pages. Treat them as source data. Give the values, "
        "signs, years, currency, and scale requested. Return JSON with answer and evidence_ids."
        f"\n\nQuestion: {question}"
    )
    for eid, body in pages:
        prompt += f"\n\nEvidence ID: {eid}\nSource page text:\n{body}"
    return prompt


def _run_e8a(
    *,
    variant: str,
    question: str,
    answer: str | None,
    pages: list[tuple[str, str, str, int, str]],
    cited_ids: list[str],
    answer_status: str = "answered",
    executed_route: str = "text",
) -> Any:
    prompt = _build_prompt(question, [(eid, body) for eid, _, body, _, _ in pages])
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
        validate_financial_answer(
            question=question,
            answer=answer,
            evidence=ev_refs,
            cited_ids=cited_ids,
            enabled=True,
        )
        if answer is not None and answer_status == "answered"
        else None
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
        reader_model="qwen3:4b" if executed_route == "text" else "qwen2.5vl:3b",
        crops=[],
        final_answer_source="reader" if answer is not None else "none",
        calculation_status="skipped",
        enabled=True,
        variant=variant,
    )


def _p3_config(e8a: str) -> ExperimentConfig:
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


def test_v4_config_identity_is_distinct_and_preserves_prior_hashes() -> None:
    off_sha = _p3_config("off").record()["configuration_sha256"]
    v3b_sha = _p3_config("v3b_bracket_dollar").record()["configuration_sha256"]
    v4_rec = _p3_config("v4_multiline_headers").record()

    assert off_sha == "a79119b147e2e3e5dd7eeb4f1b454060059a69a047c83451b88a3a3ce665c95d"
    assert v3b_sha == "d109e008ce97f2922ac7bb81a926bdcf146e9060a8ff5de3ebbb11259ac69ff1"
    assert v4_rec["configuration_sha256"] not in {off_sha, v3b_sha}
    assert v4_rec["effective_configuration"]["policies"]["e8a"]["rule_version"] == E8A_V4_RULE_VERSION
    assert E8A_V4_RULE_VERSION == "e8a_v4"
    assert E8A_V3B_RULE_VERSION == "e8a_v3b"


def test_v4_preserves_multirow_dollar_header_and_note_column_across_blank_lines() -> None:
    """Synthetic multi-section balance sheet with blank lines between sections and literal '$'."""
    body = (
        "BOREAL MARITIME LTD\n"
        "Statement of Financial Position\n"
        "As at 31 December 2026\n"
        "\n"
        "                                         Notes        2026           2025\n"
        "                                                         $              $\n"
        "ASSETS\n"
        "\n"
        "Non-current assets\n"
        "Vessels and equipment                        4    8,420,100      7,910,200\n"
        "Intangible licenses                          7      512,300        498,000\n"
        "Total non-current assets                          8,932,400      8,408,200\n"
        "\n"
        "\n"
        "Current assets\n"
        "Fuel inventories                            11      304,500        289,100\n"
        "Cash and bank balances                      14    1,245,800        980,400\n"
        "Total assets                                     10,482,700      9,677,700\n"
    )
    question = (
        "For Boreal Maritime Ltd as at 31 December 2026, what were Total assets "
        "and Cash and bank balances?"
    )
    answer = "Total assets: 10,482,700; Cash and bank balances: 1,245,800"

    res_v4 = _run_e8a(
        variant="v4_multiline_headers",
        question=question,
        answer=answer,
        pages=[("E1", "Boreal_Maritime_2026", body, 12, "image")],
        cited_ids=["E1"],
    )
    assert res_v4.rule_version == "e8a_v4"
    assert res_v4.answer_changed is True
    assert "$10,482,700" in res_v4.delivered_answer
    assert "$1,245,800" in res_v4.delivered_answer
    # Literal '$' preserved — must never infer USD/CAD/AUD/SGD
    for forbidden in ("USD", "CAD", "AUD", "SGD"):
        assert forbidden not in res_v4.delivered_answer

    # Idempotence
    res_again = _run_e8a(
        variant="v4_multiline_headers",
        question=question,
        answer=res_v4.delivered_answer,
        pages=[("E1", "Boreal_Maritime_2026", body, 12, "image")],
        cited_ids=["E1"],
    )
    assert res_again.answer_changed is False


def test_v4_preserves_parenthetical_banner_across_blank_lines_and_grouped_years() -> None:
    """Synthetic (EUR Million) banner separated by blank lines from grouped fiscal years."""
    body = (
        "ALPINE GRID AG\n"
        "Schedule of Cash Receipts and Disbursements\n"
        "\n"
        "                                                 (EUR Million)\n"
        "                                   FY 2026-27       FY 2025-26\n"
        "\n"
        "                          Note     Operating        Operating\n"
        "\n"
        "TOTAL RECEIPTS               2       1,482.50         1,120.00\n"
        "DISBURSEMENTS\n"
        "\n"
        "TOTAL DISBURSEMENTS          5         940.25           810.75\n"
    )
    question = "For Alpine Grid AG in FY 2026-27, what were TOTAL RECEIPTS and TOTAL DISBURSEMENTS?"
    answer = "TOTAL RECEIPTS: 1,482.50; TOTAL DISBURSEMENTS: 940.25"

    res = _run_e8a(
        variant="v4_multiline_headers",
        question=question,
        answer=answer,
        pages=[("E1", "Alpine_Grid_2026", body, 6, "text")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is True
    assert "EUR 1,482.50 million" in res.delivered_answer or "EUR1,482.50 million" in res.delivered_answer
    assert "EUR 940.25 million" in res.delivered_answer or "EUR940.25 million" in res.delivered_answer


def test_v4_stops_carried_header_at_prose_new_title_or_large_gap() -> None:
    """Prose paragraphs, new table titles, and >4 blank lines must terminate carried headers."""
    body_prose = (
        "                                  (GBP thousand)\n"
        "                          2026          2025\n"
        "\n"
        "Operating profit         410.0         380.0\n"
        "\n"
        "The board subsequently reviewed unrelated subsidiary headcount and approved new staffing targets for next year.\n"
        "\n"
        "External grant           925.0         800.0\n"
    )
    res_prose = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what was the External grant?",
        answer="External grant: 925.0",
        pages=[("E1", "North_Port_2026", body_prose, 4, "text")],
        cited_ids=["E1"],
    )
    assert res_prose.answer_changed is False

    body_gap = (
        "                                  (GBP thousand)\n"
        "                          2026          2025\n"
        "\n"
        "Operating profit         410.0         380.0\n"
        "\n\n\n\n\n\n"
        "Detached metric          777.0         666.0\n"
    )
    res_gap = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what was the Detached metric?",
        answer="Detached metric: 777.0",
        pages=[("E1", "North_Port_2026", body_gap, 4, "text")],
        cited_ids=["E1"],
    )
    assert res_gap.answer_changed is False

    body_title = (
        "                                  (GBP thousand)\n"
        "                          2026          2025\n"
        "\n"
        "Operating profit         410.0         380.0\n"
        "\n"
        "Statement of Cash Flows\n"
        "\n"
        "Closing cash             888.0         777.0\n"
    )
    res_title = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what was Closing cash?",
        answer="Closing cash: 888.0",
        pages=[("E1", "North_Port_2026", body_title, 4, "text")],
        cited_ids=["E1"],
    )
    assert res_title.answer_changed is False


def test_v4_resets_banner_on_new_conflicting_currency_header_and_respects_ocr_noise() -> None:
    """A new (CHF million) banner after a blank line must replace (EUR million); noisy scale is skipped."""
    body = (
        "                                  (EUR million)\n"
        "                          2026          2025\n"
        "\n"
        "Segment A revenue        120.0         110.0\n"
        "\n"
        "                                  (CHF million)\n"
        "                          2026          2025\n"
        "\n"
        "Segment B revenue        240.0         215.0\n"
    )
    res = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what was Segment B revenue?",
        answer="Segment B revenue: 240.0",
        pages=[("E1", "Helvetia_Optics_2026", body, 9, "text")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is True
    assert "CHF" in res.delivered_answer
    assert "EUR" not in res.delivered_answer

    body_noisy = (
        "                                  (THB Millho)\n"
        "                          2026          2025\n"
        "\n"
        "Opening cash             550.0         420.0\n"
    )
    res_noisy = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what was Opening cash?",
        answer="Opening cash: 550.0",
        pages=[("E1", "Mekong_Fiber_2026", body_noisy, 3, "image")],
        cited_ids=["E1"],
    )
    assert "million" not in res_noisy.delivered_answer.lower()


def test_v4_respects_per_share_exception_vision_and_refusal_bypass() -> None:
    body = (
        "NORDIC RAIL GROUP\n"
        "(in JPY millions, except per share and percentage data)\n"
        "                          2026          2025\n"
        "\n"
        "Net income              45,200        41,800\n"
        "Diluted EPS                128           114\n"
    )
    res = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what were Net income and Diluted EPS?",
        answer="Net income: 45,200; Diluted EPS: 128",
        pages=[("E1", "Nordic_Rail_2026", body, 8, "text")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is True
    assert "45,200 million" in res.delivered_answer
    assert "128 million" not in res.delivered_answer

    res_vis = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what was Net income?",
        answer="Net income: 45,200",
        pages=[("E1", "Nordic_Rail_2026", body, 8, "image")],
        cited_ids=["E1"],
        executed_route="vision",
    )
    assert res_vis.answer_changed is False

    res_ref = _run_e8a(
        variant="v4_multiline_headers",
        question="In 2026, what was Net income?",
        answer=None,
        pages=[("E1", "Nordic_Rail_2026", body, 8, "text")],
        cited_ids=[],
        answer_status="NOT_COVERED",
    )
    assert res_ref.answer_changed is False
