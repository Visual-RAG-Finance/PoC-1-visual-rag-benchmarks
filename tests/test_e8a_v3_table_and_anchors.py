"""CPU-only TDD tests for Story 1 E8a V3-A (table reconstruction) and V3-B (bracketed $ inheritance).

All fixtures are purely synthetic with zero benchmark names, question IDs, or private data.
Covers positive and negative cases for:
- Distinct versioned config & audit identities (V3-A vs V3-B vs disabled)
- Split multi-line unit banners and multi-line date/year headers
- Reversed years, subcolumns, note reference columns, blanks, and dash placeholders
- Adjacent side-by-side panels and vertical table boundaries
- OCR spacing-shift ordinal matching (positive repeated rows vs negative competing interpretations)
- V3-B bracketed literal '$' anchor inheritance (positive + all 7 negative/unsafe cases)
- Confirming V3-A NEVER inherits '$' from anchors
- Exact verbatim span verification (label, amount, period, units, and both anchors)
- Accounting signs, EPS exceptions, unfamiliar currencies/issuers, and idempotence
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from src.core.experiment_config import ExperimentConfig
from src.evaluation.e8a_replay import ReplayVerificationSpec, replay_saved_responses
from src.finance.unit_completer import (
    E8A_V3A_RULE_VERSION,
    E8A_V3B_RULE_VERSION,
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


def _run_v3(
    *,
    variant: str,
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
    res = complete_financial_answer(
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
        variant=variant,
    )
    return res, {eid: body for eid, _, body, _, _ in pages}


def _assert_all_recorded_spans_verbatim(res: Any, bodies: dict[str, str]) -> None:
    """Verify label, amount, period, units, and anchor spans slice verbatim from page.body."""
    for fd in res.field_decisions:
        if fd.decision != "applied":
            continue
        assert fd.evidence_id in bodies
        body = bodies[fd.evidence_id]
        for span_attr, off_attr in (
            ("label_span", "label_offsets"),
            ("amount_span", "amount_offsets"),
            ("period_span", "period_offsets"),
            ("currency_source_span", "currency_source_offsets"),
            ("scale_source_span", "scale_source_offsets"),
            ("anchor_above_span", "anchor_above_offsets"),
            ("anchor_below_span", "anchor_below_offsets"),
        ):
            span = getattr(fd, span_attr)
            off = getattr(fd, off_attr)
            if span is not None:
                assert off is not None and len(off) == 2, f"{span_attr} missing offsets"
                assert body[off[0] : off[1]] == span, (
                    f"{span_attr} mismatch: {body[off[0]:off[1]]!r} != {span!r}"
                )


def _p3_cfg(e8a: str) -> ExperimentConfig:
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
# 1. Distinct Versioned Identities (V3-A vs V3-B vs Disabled)
# ---------------------------------------------------------------------------


def test_v3a_and_v3b_have_distinct_config_identities_while_disabled_hashes_stay_frozen() -> None:
    off = _p3_cfg("off").record()
    v3a = _p3_cfg("v3a_explicit").record()
    v3b = _p3_cfg("v3b_bracket_dollar").record()

    assert off["configuration_sha256"] == "a79119b147e2e3e5dd7eeb4f1b454060059a69a047c83451b88a3a3ce665c95d"
    assert v3a["configuration_sha256"] != off["configuration_sha256"]
    assert v3b["configuration_sha256"] != off["configuration_sha256"]
    assert v3a["configuration_sha256"] != v3b["configuration_sha256"]

    assert v3a["effective_configuration"]["policies"]["e8a"]["rule_version"] == E8A_V3A_RULE_VERSION
    assert v3a["effective_configuration"]["policies"]["e8a"]["dollar_anchor_inheritance"] is False
    assert v3b["effective_configuration"]["policies"]["e8a"]["rule_version"] == E8A_V3B_RULE_VERSION
    assert v3b["effective_configuration"]["policies"]["e8a"]["dollar_anchor_inheritance"] is True

    # Non-P3 settings still rejected for both V3-A and V3-B
    for variant in ("v3a_explicit", "v3b_bracket_dollar"):
        with pytest.raises(ValueError):
            ExperimentConfig(execution_path="coordinator", reader="text", e8a=variant)


# ---------------------------------------------------------------------------
# 2. Split Multi-Line Headers, Reversed Years, Notes, Blanks & Dash Placeholders
# ---------------------------------------------------------------------------


def test_split_multiline_unit_banner_and_multiline_date_headers_resolve_in_v3a() -> None:
    body = (
        "Polaris Manufacturing Group\n"
        "Consolidated Statements of Earnings\n"
        "(EUR in\n"
        "millions, except per share data)\n"
        "Fiscal Year Ended\n"
        "September 29,     October 1,\n"
        "2024              2023\n"
        "Total net revenue    14,620     13,410\n"
        "Diluted EPS          4.25       3.80\n"
    )
    res, bodies = _run_v3(
        variant="v3a_explicit",
        question="What were Total net revenue and Diluted EPS in 2024?",
        answer="In 2024, Total net revenue was 14,620 and Diluted EPS was 4.25.",
        pages=[("E1", "polaris_2024", body, 12, "text")],
        cited_ids=["E1"],
    )
    assert res.rule_version == E8A_V3A_RULE_VERSION
    assert res.completion_status == "applied"
    assert res.completed_answer == "In 2024, Total net revenue was EUR 14,620 million and Diluted EPS was EUR 4.25."
    assert "4.25 million" not in res.completed_answer
    _assert_all_recorded_spans_verbatim(res, bodies)


def test_reversed_years_note_column_and_dash_placeholders_preserve_column_alignment() -> None:
    body = (
        "Caspian Maritime Ltd. Statement of Financial Position\n"
        "(Amounts in GBP thousands)\n"
        "Line Item                Note     2023        2024\n"
        "Vessel charter revenue   5        8,120       9,540\n"
        "Impairment reversal      12       —           640\n"
        "Other income                      210         330\n"
    )
    # 2023 is LEFT column, 2024 is RIGHT column; dash placeholder in 2023 keeps 640 in 2024!
    res, bodies = _run_v3(
        variant="v3a_explicit",
        question="What was Vessel charter revenue in 2024?",
        answer="In 2024, Vessel charter revenue was 9,540.",
        pages=[("E1", "caspian_2024", body, 7, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == "In 2024, Vessel charter revenue was GBP 9,540 thousand."
    assert res.field_decisions[0].period_span == "2024"
    _assert_all_recorded_spans_verbatim(res, bodies)

    # Verify dash placeholder keeps 640 in 2024 (NOT shifted into 2023!)
    res_dash, bodies_dash = _run_v3(
        variant="v3a_explicit",
        question="What was Impairment reversal in 2024?",
        answer="In 2024, Impairment reversal was 640.",
        pages=[("E1", "caspian_2024", body, 7, "text")],
        cited_ids=["E1"],
    )
    assert res_dash.completion_status == "applied"
    assert res_dash.completed_answer == "In 2024, Impairment reversal was GBP 640 thousand."
    _assert_all_recorded_spans_verbatim(res_dash, bodies_dash)

    # Asking for 2023 Impairment reversal = 640 must NOT match 2024's cell!
    res_wrong_yr, _ = _run_v3(
        variant="v3a_explicit",
        question="What was Impairment reversal in 2023?",
        answer="In 2023, Impairment reversal was 640.",
        pages=[("E1", "caspian_2024", body, 7, "text")],
        cited_ids=["E1"],
    )
    assert res_wrong_yr.answer_changed is False


def test_ocr_spacing_shift_ordinal_matching_requires_repeated_rows_and_skips_competing() -> None:
    # Repeated rows with shifted OCR spacing and agreed header -> succeeds
    ocr_aligned = (
        "Statement of Activities (in CHF thousands)\n"
        "2024 2023\n"
        "Program grants 12,400 11,100\n"
        "Operating cost 4,200 3,900\n"
        "Net surplus 8,200 7,200\n"
    )
    res_ok, bodies_ok = _run_v3(
        variant="v3a_explicit",
        question="What was Net surplus in 2024?",
        answer="In 2024, Net surplus was 8,200.",
        pages=[("E1", "ocr_chf", ocr_aligned, 3, "image")],
        cited_ids=["E1"],
    )
    assert res_ok.completion_status == "applied"
    assert res_ok.completed_answer == "In 2024, Net surplus was CHF 8,200 thousand."
    _assert_all_recorded_spans_verbatim(res_ok, bodies_ok)

    # Competing interpretation: 2 columns in header, only 1 value on target row without placeholder -> skip!
    ocr_ambig = (
        "Statement of Activities (in CHF thousands)\n"
        "2024 2023\n"
        "Program grants 12,400 11,100\n"
        "Net surplus 8,200\n"
    )
    res_skip, _ = _run_v3(
        variant="v3a_explicit",
        question="What was Net surplus in 2024?",
        answer="In 2024, Net surplus was 8,200.",
        pages=[("E1", "ocr_chf_ambig", ocr_ambig, 3, "image")],
        cited_ids=["E1"],
    )
    assert res_skip.answer_changed is False


# ---------------------------------------------------------------------------
# 3. Adjacent Panels & Subcolumns
# ---------------------------------------------------------------------------


def test_adjacent_side_by_side_panels_do_not_bleed_units_across_panels() -> None:
    body = (
        "Panel A (in EUR millions)                Panel B (in JPY billions)\n"
        "Metric              2024                 Metric              2024\n"
        "Europe revenue      540                  Japan revenue       780\n"
    )
    res_eu, bodies_eu = _run_v3(
        variant="v3b_bracket_dollar",
        question="What was Europe revenue in 2024?",
        answer="In 2024, Europe revenue was 540.",
        pages=[("E1", "dual_panel", body, 5, "text")],
        cited_ids=["E1"],
    )
    assert res_eu.completion_status == "applied"
    assert res_eu.completed_answer == "In 2024, Europe revenue was EUR 540 million."
    _assert_all_recorded_spans_verbatim(res_eu, bodies_eu)

    res_jp, bodies_jp = _run_v3(
        variant="v3b_bracket_dollar",
        question="What was Japan revenue in 2024?",
        answer="In 2024, Japan revenue was 780.",
        pages=[("E1", "dual_panel", body, 5, "text")],
        cited_ids=["E1"],
    )
    assert res_jp.completion_status == "applied"
    assert res_jp.completed_answer == "In 2024, Japan revenue was JPY 780 billion."
    _assert_all_recorded_spans_verbatim(res_jp, bodies_jp)


def test_subcolumns_disambiguate_when_named_and_skip_when_competing() -> None:
    body = (
        "Meridian Co. Budget Performance (in KHR millions)\n"
        "                    2024               2024\n"
        "Line Item           Actual             Budget\n"
        "Total expenditure   15,000             15,000\n"
        "Capital outlay      4,800              5,200\n"
    )
    # Named subcolumn ("Actual") resolves uniquely
    res_act, bodies_act = _run_v3(
        variant="v3a_explicit",
        question="What was Actual Capital outlay in 2024?",
        answer="In 2024, Actual Capital outlay was 4,800.",
        pages=[("E1", "subcol_doc", body, 4, "text")],
        cited_ids=["E1"],
    )
    assert res_act.completion_status == "applied"
    assert res_act.completed_answer == "In 2024, Actual Capital outlay was KHR 4,800 million."
    _assert_all_recorded_spans_verbatim(res_act, bodies_act)

    # Competing subcolumns (15,000 under both Actual and Budget, neither named) -> must skip!
    res_comp, _ = _run_v3(
        variant="v3a_explicit",
        question="What was Total expenditure in 2024?",
        answer="In 2024, Total expenditure was 15,000.",
        pages=[("E1", "subcol_doc", body, 4, "text")],
        cited_ids=["E1"],
    )
    assert res_comp.answer_changed is False
    assert any(fd.reason == "ambiguous_competing_subcolumns" for fd in res_comp.field_decisions)


def test_mixed_column_currencies_resolve_per_column_without_bleed() -> None:
    body = (
        "Cross-Border Holding Statement\n"
        "Line Item           2024        2023\n"
        "                    EUR         CHF\n"
        "Net sales           4,200       3,850\n"
        "Operating profit    910         820\n"
    )
    res, bodies = _run_v3(
        variant="v3a_explicit",
        question="What were Net sales in 2024 and 2023?",
        answer="Net sales were 4,200 in 2024 and 3,850 in 2023.",
        pages=[("E1", "mixed_cols", body, 6, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == "Net sales were EUR 4,200 in 2024 and CHF 3,850 in 2023."
    _assert_all_recorded_spans_verbatim(res, bodies)


# ---------------------------------------------------------------------------
# 4. V3-A vs V3-B Bracketed Literal '$' Anchor Inheritance (Positive + All Negative Cases)
# ---------------------------------------------------------------------------


def _gaap_bracketed_table() -> str:
    return (
        "Harborview Consumer Corp.\n"
        "Consolidated Statements of Earnings\n"
        "(in millions, except per share data)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Company-operated sales       $ 29,766.9    $ 29,462.3\n"
        "Licensed store revenue          4,512.7       4,512.8\n"
        "Total net revenues             36,176.2      35,975.6\n"
        "Operating loss                     (565)         (410)\n"
        "Operating income             $  5,408.8    $  5,870.8\n"
        "Diluted EPS                  $     3.31    $     3.58\n"
    )


def test_v3b_inherits_literal_dollar_from_same_column_bracket_anchors_while_v3a_cannot() -> None:
    body = _gaap_bracketed_table()

    # V3-A MUST NOT inherit '$' -> adds scale only, leaves remaining_currency_omission=True
    res_a, bodies_a = _run_v3(
        variant="v3a_explicit",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "harborview_2024", body, 52, "text")],
        cited_ids=["E1"],
    )
    assert res_a.rule_version == E8A_V3A_RULE_VERSION
    assert res_a.completion_status == "partial"
    assert res_a.completed_answer == "In 2024, Total net revenues were 36,176.2 million."
    assert "$" not in res_a.completed_answer
    assert res_a.field_decisions[0].added_currency is None
    assert res_a.field_decisions[0].remaining_currency_omission is True
    assert res_a.field_decisions[0].anchor_above_span is None
    assert res_a.field_decisions[0].anchor_below_span is None
    _assert_all_recorded_spans_verbatim(res_a, bodies_a)

    # V3-B inherits literal '$' (NEVER USD!) using distinct rows above & below in same col/year/table/scale
    res_b, bodies_b = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "harborview_2024", body, 52, "text")],
        cited_ids=["E1"],
    )
    assert res_b.rule_version == E8A_V3B_RULE_VERSION
    assert res_b.completion_status == "applied"
    assert res_b.completed_answer == "In 2024, Total net revenues were $36,176.2 million."
    assert "USD" not in res_b.completed_answer
    fd_b = res_b.field_decisions[0]
    assert fd_b.added_currency == "$"
    assert fd_b.added_scale == "million"
    assert fd_b.currency_inheritance_mode == "bracket_dollar_anchors"
    assert fd_b.anchor_above_span is not None and "$" in fd_b.anchor_above_span
    assert fd_b.anchor_below_span is not None and "$" in fd_b.anchor_below_span
    assert fd_b.anchor_above_offsets != fd_b.anchor_below_offsets
    assert fd_b.remaining_currency_omission is False
    assert fd_b.remaining_scale_omission is False
    _assert_all_recorded_spans_verbatim(res_b, bodies_b)

    # Accounting negative parentheses also preserved cleanly under V3-B
    res_neg, bodies_neg = _run_v3(
        variant="v3b_bracket_dollar",
        question="What was Operating loss in 2024?",
        answer="In 2024, Operating loss was (565).",
        pages=[("E1", "harborview_2024", body, 52, "text")],
        cited_ids=["E1"],
    )
    assert res_neg.completion_status == "applied"
    assert res_neg.completed_answer == "In 2024, Operating loss was $(565) million."
    _assert_all_recorded_spans_verbatim(res_neg, bodies_neg)

    # Idempotence on V3-B output
    res_b2, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer=res_b.completed_answer,
        pages=[("E1", "harborview_2024", body, 52, "text")],
        cited_ids=["E1"],
    )
    assert res_b2.answer_changed is False


def test_v3b_rejects_every_unsafe_anchor_configuration() -> None:
    # 1. Remove upper anchor (one-sided lower anchor only) -> must NOT inherit '$'
    no_upper = (
        "Harborview Consumer Corp.\n"
        "(in millions)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Company-operated sales       29,766.9      29,462.3\n"
        "Total net revenues           36,176.2      35,975.6\n"
        "Operating income             $  5,408.8    $  5,870.8\n"
    )
    r1, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "n1", no_upper, 1, "text")],
        cited_ids=["E1"],
    )
    assert r1.field_decisions[0].added_currency is None
    assert r1.completed_answer == "In 2024, Total net revenues were 36,176.2 million."

    # 2. Remove lower anchor (one-sided upper anchor only) -> must NOT inherit '$'
    no_lower = (
        "Harborview Consumer Corp.\n"
        "(in millions)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Company-operated sales       $ 29,766.9    $ 29,462.3\n"
        "Total net revenues           36,176.2      35,975.6\n"
        "Operating income               5,408.8       5,870.8\n"
    )
    r2, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "n2", no_lower, 1, "text")],
        cited_ids=["E1"],
    )
    assert r2.field_decisions[0].added_currency is None

    # 3. Swap one anchor symbol ($ above, EUR or S$ below) -> must NOT inherit '$'
    swapped_sym = (
        "Harborview Consumer Corp.\n"
        "(in millions)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Company-operated sales       $ 29,766.9    $ 29,462.3\n"
        "Total net revenues           36,176.2      35,975.6\n"
        "Operating income             €  5,408.8    €  5,870.8\n"
    )
    r3, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "n3", swapped_sym, 1, "text")],
        cited_ids=["E1"],
    )
    assert r3.field_decisions[0].added_currency is None

    # 4. Move anchors to neighboring column (2023 has $, 2024 has bare numbers) -> must NOT inherit cross-year!
    neighbor_col = (
        "Harborview Consumer Corp.\n"
        "(in millions)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Company-operated sales       29,766.9      $ 29,462.3\n"
        "Total net revenues           36,176.2      35,975.6\n"
        "Operating income             5,408.8       $  5,870.8\n"
    )
    r4, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "n4", neighbor_col, 1, "text")],
        cited_ids=["E1"],
    )
    assert r4.field_decisions[0].added_currency is None

    # 5. Insert a table boundary between target and lower anchor -> must NOT cross table boundary!
    table_boundary = (
        "Harborview Consumer Corp.\n"
        "(in millions)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Company-operated sales       $ 29,766.9    $ 29,462.3\n"
        "Total net revenues           36,176.2      35,975.6\n"
        "\n"
        "Supplemental Segment Schedule\n"
        "Fiscal Year Ended            2024          2023\n"
        "Operating income             $  5,408.8    $  5,870.8\n"
    )
    r5, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "n5", table_boundary, 1, "text")],
        cited_ids=["E1"],
    )
    assert r5.field_decisions[0].added_currency is None

    # 6. Incompatible scale (EPS row under 'except per share data' between million-scaled $ anchors)
    eps_between = (
        "Harborview Consumer Corp.\n"
        "(in millions, except per share data)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Total net revenues           $ 36,176.2    $ 35,975.6\n"
        "Diluted EPS                        3.31          3.58\n"
        "Operating income             $  5,408.8    $  5,870.8\n"
    )
    r6, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What was Diluted EPS in 2024?",
        answer="In 2024, Diluted EPS was 3.31.",
        pages=[("E1", "n6", eps_between, 1, "text")],
        cited_ids=["E1"],
    )
    assert r6.field_decisions[0].added_currency is None
    assert r6.field_decisions[0].added_scale is None

    # 7. Cross-panel anchors (Panel A has $, Panel B has bare numbers) -> must NOT transfer across panels!
    cross_panel = (
        "Panel A (in millions)                     Panel B (in millions)\n"
        "Metric              2024                  Metric              2024\n"
        "Unit sales          $ 1,200               Service revenue     1,800\n"
        "Gross profit        $   900               Total revenue       2,400\n"
        "Net income          $   400               Operating income      600\n"
    )
    r7, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What was Total revenue in 2024?",
        answer="In 2024, Total revenue was 2,400.",
        pages=[("E1", "n7", cross_panel, 1, "text")],
        cited_ids=["E1"],
    )
    assert r7.field_decisions[0].added_currency is None
    assert r7.completed_answer == "In 2024, Total revenue was 2,400 million."

    # 8. Mixed currency in same column ($ above, US$ below) -> must NOT inherit '$' (competing/non-literal)
    mixed_cur = (
        "Harborview Consumer Corp.\n"
        "(in millions)\n"
        "Fiscal Year Ended            2024          2023\n"
        "Company-operated sales       $ 29,766.9    $ 29,462.3\n"
        "Total net revenues           36,176.2      35,975.6\n"
        "Operating income             US$ 5,408.8   US$ 5,870.8\n"
    )
    r8, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "n8", mixed_cur, 1, "text")],
        cited_ids=["E1"],
    )
    assert r8.field_decisions[0].added_currency is None


def test_v3_repeated_amounts_and_issuer_substitution_counterfactual() -> None:
    # Repeated amount 500 appears in two rows with different labels and different units ->
    # unique label match resolves cleanly; ambiguous label skips safely.
    repeated_body = (
        "Alder Holdings Financial Summary\n"
        "Table 1 (in EUR millions)\n"
        "Line Item              2024       2023\n"
        "Licensing revenue      500        420\n"
        "\n"
        "Table 2 (in CAD thousands)\n"
        "Line Item              2024       2023\n"
        "Storage expense        500        410\n"
    )
    res_lic, bodies_lic = _run_v3(
        variant="v3a_explicit",
        question="What was Licensing revenue in 2024?",
        answer="In 2024, Licensing revenue was 500.",
        pages=[("E1", "alder_rep", repeated_body, 2, "text")],
        cited_ids=["E1"],
    )
    assert res_lic.completion_status == "applied"
    assert res_lic.completed_answer == "In 2024, Licensing revenue was EUR 500 million."
    _assert_all_recorded_spans_verbatim(res_lic, bodies_lic)

    res_ambig, _ = _run_v3(
        variant="v3a_explicit",
        question="What was the 2024 amount?",
        answer="In 2024, the amount was 500.",
        pages=[("E1", "alder_rep", repeated_body, 2, "text")],
        cited_ids=["E1"],
    )
    assert res_ambig.answer_changed is False

    # Issuer substitution counterfactual on V3-B bracketed '$' table produces identical result
    alt_issuer_body = _gaap_bracketed_table().replace(
        "Harborview Consumer Corp.", "Solstice Retail Partners AG"
    )
    res_orig, _ = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "orig_co", _gaap_bracketed_table(), 52, "text")],
        cited_ids=["E1"],
    )
    res_alt, bodies_alt = _run_v3(
        variant="v3b_bracket_dollar",
        question="What were Total net revenues in 2024?",
        answer="In 2024, Total net revenues were 36,176.2.",
        pages=[("E1", "alt_co", alt_issuer_body, 52, "text")],
        cited_ids=["E1"],
    )
    assert res_alt.completed_answer == res_orig.completed_answer == (
        "In 2024, Total net revenues were $36,176.2 million."
    )
    _assert_all_recorded_spans_verbatim(res_alt, bodies_alt)


def test_v3_ocr_single_row_without_repeated_agreement_skips_ordinal_matching() -> None:
    # Header has 2 columns (2024 2023) but only ONE data row exists (< 2 repeated rows)
    # and spaces are collapsed -> ordinal matching MUST NOT guess!
    ocr_one_row = (
        "Statement of Activities (in CHF thousands)\n"
        "2024 2023\n"
        "Net surplus 8,200 7,200\n"
    )
    res, _ = _run_v3(
        variant="v3a_explicit",
        question="What was Net surplus in 2024?",
        answer="In 2024, Net surplus was 8,200.",
        pages=[("E1", "ocr_one", ocr_one_row, 1, "image")],
        cited_ids=["E1"],
    )
    assert res.answer_changed is False


def test_v3a_and_v3b_replay_produce_distinct_summary_identities(tmp_path: Path) -> None:
    body = _gaap_bracketed_table()
    q = "What were Total net revenues in 2024?"
    ans = "In 2024, Total net revenues were 36,176.2."
    prompt = _build_text_prompt(q, [("E1", body)])
    run_id = "20261217T000000Z-coord-formal-external-synv3"
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    index_rec = {"type": "index", "execution_path": "coordinator", "run_kind": "formal"}
    query_rec = {
        "type": "query",
        "case_id": "Q01",
        "question": q,
        "execution_status": "ok",
        "answer_status": "answered",
        "final_answer_source": "reader",
        "final_answer": ans,
        "final_citations": [{"source": "harborview_2024", "page": 52}],
        "calculation_result": {"calculation_status": "disabled"},
        "evidence_set": {
            "id_map": {"E1": "harborview_2024::p52"},
            "pages": [
                {
                    "evidence_id": "E1",
                    "canonical_page_id": "harborview_2024::p52",
                    "source": "harborview_2024",
                    "page": 52,
                    "route_hint": "text",
                    "body_sha256": _sha256_text(body),
                    "usable_text": True,
                }
            ],
        },
        "reader_result": {
            "execution_status": "ok",
            "answer_status": "answered",
            "answer": ans,
            "model": "qwen3:4b",
            "prompt": prompt,
            "prompt_sha256": _sha256_text(prompt),
            "evidence_ids": ["E1"],
            "citations": [{"source": "harborview_2024", "page": 52}],
            "routing_trace": {"final_route": "text"},
            "crops": [],
        },
        "observations": [],
    }
    resp_path = run_dir / "responses.jsonl"
    resp_path.write_text(
        json.dumps(index_rec) + "\n" + json.dumps(query_rec) + "\n", encoding="utf-8"
    )
    resp_sha = hashlib.sha256(resp_path.read_bytes()).hexdigest()
    run_meta = {
        "run_id": run_id,
        "commit": "1e8ee6839d33acb46fc0c95e74a788030b194831",
        "configuration_sha256": "a79119b147e2e3e5dd7eeb4f1b454060059a69a047c83451b88a3a3ce665c95d",
        "responses_sha256": resp_sha,
        "exit_code": 0,
        "blocked_case_id": None,
        "git_provenance": {"dirty": False},
    }
    (run_dir / "run.json").write_text(json.dumps(run_meta), encoding="utf-8")

    zpath = tmp_path / "syn.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(run_dir / "run.json", f"{run_id}/run.json")
        zf.write(resp_path, f"{run_id}/responses.jsonl")
    zsha = hashlib.sha256(zpath.read_bytes()).hexdigest()

    spec = ReplayVerificationSpec(
        expected_archive_sha256=zsha,
        expected_responses_sha256=resp_sha,
        expected_run_id=run_id,
        expected_configuration_sha256="a79119b147e2e3e5dd7eeb4f1b454060059a69a047c83451b88a3a3ce665c95d",
        expected_case_ids=["Q01"],
    )
    sum_a = replay_saved_responses(
        archive_path=zpath, output_dir=tmp_path / "out_a", spec=spec, variant="v3a_explicit"
    )
    sum_b = replay_saved_responses(
        archive_path=zpath, output_dir=tmp_path / "out_b", spec=spec, variant="v3b_bracket_dollar"
    )
    assert sum_a["rule_version"] == E8A_V3A_RULE_VERSION
    assert sum_b["rule_version"] == E8A_V3B_RULE_VERSION
    assert sum_a["e8a_configuration_sha256"] != sum_b["e8a_configuration_sha256"]
    assert sum_a["field_counts"]["accepted_currency_edits"] == 0
    assert sum_b["field_counts"]["accepted_currency_edits"] == 1

    # Verify live coordinator path uses the exact same V3-A / V3-B engine as offline replay
    import pymupdf

    from src.evaluation.coordinator import CoordinatorDependencies, run_experiment

    input_dir = tmp_path / "live_pack"
    (input_dir / "tessdata").mkdir(parents=True, exist_ok=True)
    ocr_bytes = b"synthetic-v3-ocr"
    (input_dir / "tessdata" / "eng.traineddata").write_bytes(ocr_bytes)
    ocr_sha = hashlib.sha256(ocr_bytes).hexdigest()

    pdf_path = input_dir / "pdfs" / "harborview_2024.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((36, 72), body, fontname="cour", fontsize=8)
    doc.save(pdf_path)
    doc.close()
    pdf_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()

    manifest_data = {
        "expected_total_pages": 1,
        "documents": [
            {
                "id": "harborview_2024",
                "issuer": "Harborview Consumer Corp.",
                "file": "pdfs/harborview_2024.pdf",
                "sha256": pdf_sha,
            }
        ],
        "questions": [{"id": "Q01", "question": q}],
    }
    manifest_path = input_dir / "manifest.json"
    manifest_bytes = json.dumps(manifest_data, indent=2).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    def _mock_router(
        question: str,
        candidates: list[dict[str, Any]],
        documents: dict[str, Path],
        *,
        use_crops: bool = False,
        image_num_ctx: int = 16384,
        dpi: int = 160,
    ) -> dict[str, Any]:
        live_prompt = _build_text_prompt(
            question, [(f"E{i}", c["body"]) for i, c in enumerate(candidates, start=1)]
        )
        raw = {"message": {"content": json.dumps({"answer": ans, "evidence_ids": ["E1"]})}}
        return {
            "model": "qwen3:4b",
            "prompt": live_prompt,
            "raw_response": raw,
            "status": "answered",
            "answer": ans,
            "evidence_ids": ["E1"],
            "citations": [{"source": candidates[0]["source"], "page": candidates[0]["page"]}],
            "routing_decision": {"final_route": "text", "reason": "readable_text_sufficient"},
            "request_seconds": 0.01,
        }

    def _mock_e6(question: str, reply: Any, evidence: Any, *, use_llm: bool = True) -> dict[str, Any]:
        return {
            "disposition": "supported",
            "citation_id_validity": {
                "status": "valid",
                "answer": reply.get("answer") if isinstance(reply, dict) else str(reply),
                "cited_evidence_ids": ["E1"],
                "invalid_evidence_ids": [],
                "citations": [{"evidence_id": "E1", "source": "harborview_2024", "page": 1}],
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

    deps = CoordinatorDependencies(
        router=_mock_router,
        e6_verifier_fn=_mock_e6,
        bge_m3_verifier=lambda: {"model": "bge-m3:latest", "model_id": "790764642607", "verified": True},
        bge_m3_embedder=lambda texts, *, unload_after=False: [[1.0, 0.0] for _ in texts],
        bge_m3_unloader=lambda: None,
        expected_ocr_sha256=ocr_sha,
        require_clean_git=False,
    )

    # First run baseline P3 (e8a='off'), then compare live V3-A / V3-B against offline replay of P3!
    p3_outcome = run_experiment(
        config=_p3_cfg("off"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "live_p3",
        deps=deps,
    )
    assert p3_outcome["exit_code"] == 0
    p3_run_dir = Path(p3_outcome["run_dir"])

    for variant in ("v3a_explicit", "v3b_bracket_dollar"):
        live_meta = run_experiment(
            config=_p3_cfg(variant),
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            output_root=tmp_path / f"live_{variant}",
            deps=deps,
        )
        assert live_meta["exit_code"] == 0
        lines = (Path(live_meta["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        qrec = json.loads(lines[1])
        replay_dir = tmp_path / f"replay_{variant}"
        replay_saved_responses(
            run_dir=p3_run_dir,
            output_dir=replay_dir,
            spec=ReplayVerificationSpec(require_clean_git_provenance=False),
            variant=variant,
        )
        audit_rec = json.loads((replay_dir / "e8a_replay_audit.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert qrec["final_answer"] == audit_rec["delivered_answer"]
        assert qrec["completion_result"]["rule_version"] == audit_rec["rule_version"]
