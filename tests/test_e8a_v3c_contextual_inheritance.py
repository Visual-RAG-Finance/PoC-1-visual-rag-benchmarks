"""CPU-only TDD tests for Story 1 E8a V3-C (contextual inheritance) and V3-BC (combined).

All fixtures are purely synthetic with unfamiliar currencies, companies, values, and periods.
Zero benchmark names, question IDs, expected answers, or private data.

Covers:
- Distinct versioned config & audit identities for V3-C and V3-BC while preserving exact
  frozen hashes for off, deterministic_complete, v3a_explicit, and v3b_bracket_dollar
- Captions (including decimal captions & blank-line separation)
- Immediately preceding governing statements ("all amounts below are expressed in ...")
- Linked vs unlinked table footnotes, and 1 blank line (allowed) vs 2 blank lines (rejected)
- Single-column unperioded table prose period alignment (matching only, never inserts date)
  vs multi-column comparative tables & multi-period intros (rejected)
- Currency & scale swaps, bare '$' literal preservation (never infers USD/CAD)
- Noisy OCR introductory text rejection
- Explicit exceptions (per-share, ratios, counts, row-marker overrides)
- Conflicting headers / cell currencies vs contextual declarations (rejected)
- Unrelated nearby monetary prose (never infers from proximity)
- Adjacent tables & side-by-side panels (scope termination & zero cross-panel bleed)
- Independent V3-B vs V3-C behavior and combined V3-BC separate source logging
- Exact verbatim span verification and live coordinator / offline replay parity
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
    E8A_V3BC_RULE_VERSION,
    E8A_V3C_RULE_VERSION,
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


def _run_variant(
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


def _assert_all_spans_verbatim(res: Any, bodies: dict[str, str]) -> None:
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
            ("context_source_span", "context_source_offsets"),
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
# 1. Distinct Config Identities & Unchanged Frozen Hashes
# ---------------------------------------------------------------------------


def test_v3c_and_v3bc_have_distinct_identities_while_prior_hashes_stay_frozen() -> None:
    off = _p3_cfg("off").record()
    v1 = _p3_cfg("deterministic_complete").record()
    v3a = _p3_cfg("v3a_explicit").record()
    v3b = _p3_cfg("v3b_bracket_dollar").record()
    v3c = _p3_cfg("v3c_contextual").record()
    v3bc = _p3_cfg("v3bc_bracket_and_contextual").record()

    assert off["configuration_sha256"] == "a79119b147e2e3e5dd7eeb4f1b454060059a69a047c83451b88a3a3ce665c95d"
    assert v1["configuration_sha256"] == "ae1b1bc710b4105e2534324d8e5aa3bab8180be7504a3d21b61c257eb0b219b5"
    assert v3a["configuration_sha256"] == "b6b8c703aba535ea70ce6276b6612ffe2e9281cddcb171d82897c0c458e3cb5f"
    assert v3b["configuration_sha256"] == "d109e008ce97f2922ac7bb81a926bdcf146e9060a8ff5de3ebbb11259ac69ff1"

    hashes = {
        off["configuration_sha256"],
        v1["configuration_sha256"],
        v3a["configuration_sha256"],
        v3b["configuration_sha256"],
        v3c["configuration_sha256"],
        v3bc["configuration_sha256"],
    }
    assert len(hashes) == 6

    p_c = v3c["effective_configuration"]["policies"]["e8a"]
    p_bc = v3bc["effective_configuration"]["policies"]["e8a"]
    assert p_c["rule_version"] == E8A_V3C_RULE_VERSION
    assert p_c["dollar_anchor_inheritance"] is False
    assert p_c["contextual_inheritance"] is True
    assert p_bc["rule_version"] == E8A_V3BC_RULE_VERSION
    assert p_bc["dollar_anchor_inheritance"] is True
    assert p_bc["contextual_inheritance"] is True


# ---------------------------------------------------------------------------
# 2. Captions, Immediately Preceding Statements, Currency/Scale Swaps & Bare '$'
# ---------------------------------------------------------------------------


def test_decimal_caption_and_preceding_governing_statement_with_currency_swaps() -> None:
    for cur, scale_word, expected_scale in (
        ("CHF", "millions", "million"),
        ("CAD", "thousands", "thousand"),
        ("JPY", "billions", "billion"),
    ):
        body = (
            "AlpenGrid AG Financial Review\n"
            f"Unless otherwise noted, all amounts in the table below are presented in {cur} "
            f"and stated in {scale_word}, except per share data.\n"
            "\n"
            "Operating Summary\n"
            "Line Item            2024        2023\n"
            "Grid revenue         4,820       4,510\n"
            "Diluted EPS          3.40        3.15\n"
        )
        # V3-A cannot use prose sentence separated by blank line; V3-C resolves cleanly
        res_a, _ = _run_variant(
            variant="v3a_explicit",
            question="What were Grid revenue and Diluted EPS in 2024?",
            answer="In 2024, Grid revenue was 4,820 and Diluted EPS was 3.40.",
            pages=[("E1", f"alpen_{cur}", body, 11, "text")],
            cited_ids=["E1"],
        )
        assert res_a.answer_changed is False

        res_c, bodies_c = _run_variant(
            variant="v3c_contextual",
            question="What were Grid revenue and Diluted EPS in 2024?",
            answer="In 2024, Grid revenue was 4,820 and Diluted EPS was 3.40.",
            pages=[("E1", f"alpen_{cur}", body, 11, "text")],
            cited_ids=["E1"],
        )
        assert res_c.rule_version == E8A_V3C_RULE_VERSION
        assert res_c.completion_status == "applied"
        assert res_c.completed_answer == (
            f"In 2024, Grid revenue was {cur} 4,820 {expected_scale} and Diluted EPS was {cur} 3.40."
        )
        assert f"3.40 {expected_scale}" not in res_c.completed_answer
        assert res_c.field_decisions[0].currency_inheritance_mode == "contextual_prose"
        assert res_c.field_decisions[0].scale_inheritance_mode == "contextual_prose"
        assert res_c.field_decisions[0].context_scope == "next_table_only"
        _assert_all_spans_verbatim(res_c, bodies_c)

    # Decimal table caption separated by blank line
    cap_body = (
        "Table 4.2 — Regional Disbursements (in KHR millions)\n"
        "\n"
        "Category             2024        2023\n"
        "Rural grants         9,300       8,700\n"
    )
    res_cap, bodies_cap = _run_variant(
        variant="v3c_contextual",
        question="What were Rural grants in 2024?",
        answer="In 2024, Rural grants were 9,300.",
        pages=[("E1", "mekong_cap", cap_body, 5, "text")],
        cited_ids=["E1"],
    )
    assert res_cap.completion_status == "applied"
    assert res_cap.completed_answer == "In 2024, Rural grants were KHR 9,300 million."
    assert res_cap.field_decisions[0].currency_inheritance_mode == "contextual_caption"
    _assert_all_spans_verbatim(res_cap, bodies_cap)


def test_bare_dollar_in_governing_prose_stays_literal_and_never_infers_iso() -> None:
    body = (
        "Boreal Forestry Corp.\n"
        "All amounts below are expressed in $ millions.\n"
        "\n"
        "Metric               2024        2023\n"
        "Timber sales         1,450       1,310\n"
    )
    res, bodies = _run_variant(
        variant="v3c_contextual",
        question="What were Timber sales in 2024?",
        answer="In 2024, Timber sales were 1,450.",
        pages=[("E1", "boreal_dlr", body, 4, "text")],
        cited_ids=["E1"],
    )
    assert res.completion_status == "applied"
    assert res.completed_answer == "In 2024, Timber sales were $1,450 million."
    assert "USD" not in res.completed_answer
    assert "CAD" not in res.completed_answer
    _assert_all_spans_verbatim(res, bodies)


# ---------------------------------------------------------------------------
# 3. Footnotes: Linked vs Unlinked, 1 Blank Line vs 2 Blank Lines, Exceptions
# ---------------------------------------------------------------------------


def test_linked_footnote_allows_one_blank_line_rejects_two_blank_lines_and_unlinked() -> None:
    # A. Linked by explicit table-referential wording with 1 blank line -> ALLOWED
    linked_one_blank = (
        "Fjordline Maritime ASA\n"
        "Line Item            2024        2023\n"
        "Port revenue         7,120       6,840\n"
        "Diluted EPS          2.10        1.95\n"
        "\n"
        "Note: All amounts in the table above are stated in GBP thousands, except per share data.\n"
    )
    res_ok, bodies_ok = _run_variant(
        variant="v3c_contextual",
        question="What were Port revenue and Diluted EPS in 2024?",
        answer="In 2024, Port revenue was 7,120 and Diluted EPS was 2.10.",
        pages=[("E1", "fn_ok", linked_one_blank, 8, "text")],
        cited_ids=["E1"],
    )
    assert res_ok.completion_status == "applied"
    assert res_ok.completed_answer == "In 2024, Port revenue was GBP 7,120 thousand and Diluted EPS was GBP 2.10."
    assert res_ok.field_decisions[0].currency_inheritance_mode == "contextual_footnote"
    _assert_all_spans_verbatim(res_ok, bodies_ok)

    # B. Linked by matching footnote marker '*' with 0 blank lines -> ALLOWED
    linked_marker = (
        "Fjordline Maritime ASA*\n"
        "Line Item            2024        2023\n"
        "Port revenue         7,120       6,840\n"
        "* Expressed in NOK millions.\n"
    )
    res_mk, bodies_mk = _run_variant(
        variant="v3c_contextual",
        question="What was Port revenue in 2024?",
        answer="In 2024, Port revenue was 7,120.",
        pages=[("E1", "fn_mk", linked_marker, 8, "text")],
        cited_ids=["E1"],
    )
    assert res_mk.completion_status == "applied"
    assert res_mk.completed_answer == "In 2024, Port revenue was NOK 7,120 million."
    assert res_mk.field_decisions[0].currency_inheritance_mode == "contextual_footnote"
    _assert_all_spans_verbatim(res_mk, bodies_mk)

    # C. TWO blank lines before footnote -> MUST REJECT!
    two_blanks = (
        "Fjordline Maritime ASA\n"
        "Line Item            2024        2023\n"
        "Port revenue         7,120       6,840\n"
        "\n"
        "\n"
        "Note: All amounts in the table above are stated in GBP thousands.\n"
    )
    res_2b, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Port revenue in 2024?",
        answer="In 2024, Port revenue was 7,120.",
        pages=[("E1", "fn_2b", two_blanks, 8, "text")],
        cited_ids=["E1"],
    )
    assert res_2b.answer_changed is False

    # D. Unlinked note (no table-referential wording and no matching marker on table) -> MUST REJECT!
    unlinked_note = (
        "Fjordline Maritime ASA\n"
        "Line Item            2024        2023\n"
        "Port revenue         7,120       6,840\n"
        "\n"
        "Note: Certain subsidiary budgets are denominated in GBP thousands.\n"
    )
    res_unl, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Port revenue in 2024?",
        answer="In 2024, Port revenue was 7,120.",
        pages=[("E1", "fn_unl", unlinked_note, 8, "text")],
        cited_ids=["E1"],
    )
    assert res_unl.answer_changed is False

    # E. Row-marker exception footnote blocks table-wide currency inheritance on marked row
    row_exc = (
        "Fjordline Maritime ASA\n"
        "All amounts below are expressed in GBP thousands.\n"
        "Line Item            2024        2023\n"
        "Domestic freight     7,120       6,840\n"
        "Charter lease (a)      950         890\n"
        "(a) Amounts marked (a) are denominated in EUR.\n"
    )
    res_exc, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Charter lease in 2024?",
        answer="In 2024, Charter lease was 950.",
        pages=[("E1", "fn_row_exc", row_exc, 8, "text")],
        cited_ids=["E1"],
    )
    assert res_exc.answer_changed is False or "GBP" not in (res_exc.completed_answer or "")


# ---------------------------------------------------------------------------
# 4. Prose Period Alignment: Single-Column Only (Matching Only, Never Inserts Date)
# ---------------------------------------------------------------------------


def test_prose_period_aligns_single_column_unperioded_table_and_rejects_multi_period() -> None:
    # Positive: 1 data column, no column period, single unambiguous period in governing intro
    single_col = (
        "The table below summarizes Kuroshio Logistics K.K. operating costs for fiscal year 2024 "
        "in JPY billions.\n"
        "\n"
        "Category             Amount\n"
        "Fuel expense         42.5\n"
        "Crew wages           18.2\n"
    )
    res_ok, bodies_ok = _run_variant(
        variant="v3c_contextual",
        question="What was Fuel expense in 2024?",
        answer="Fuel expense was 42.5.",
        pages=[("E1", "kuro_1col", single_col, 6, "text")],
        cited_ids=["E1"],
    )
    assert res_ok.completion_status == "applied"
    assert res_ok.completed_answer == "Fuel expense was JPY 42.5 billion."
    # Never insert a date into the answer!
    assert "2024" not in res_ok.completed_answer
    assert res_ok.field_decisions[0].period_inheritance_mode == "contextual_intro"
    _assert_all_spans_verbatim(res_ok, bodies_ok)

    # Wrong requested year (2023 vs intro 2024) must NOT match!
    res_wrong_yr, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Fuel expense in 2023?",
        answer="In 2023, Fuel expense was 42.5.",
        pages=[("E1", "kuro_1col", single_col, 6, "text")],
        cited_ids=["E1"],
    )
    assert res_wrong_yr.answer_changed is False

    # Negative: Multi-period intro ("2024 compared with 2023") on unperioded 2-col table -> MUST REJECT!
    multi_col = (
        "The table below presents Kuroshio Logistics K.K. costs for 2024 compared with 2023 "
        "in JPY billions.\n"
        "\n"
        "Category             ColA        ColB\n"
        "Fuel expense         42.5        39.1\n"
    )
    res_multi, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Fuel expense in 2024?",
        answer="In 2024, Fuel expense was 42.5.",
        pages=[("E1", "kuro_2col", multi_col, 6, "text")],
        cited_ids=["E1"],
    )
    assert res_multi.answer_changed is False


# ---------------------------------------------------------------------------
# 5. Safety Gates: Unrelated Prose, Adjacent Tables, Conflicts, Noisy OCR, Panels
# ---------------------------------------------------------------------------


def test_v3c_rejects_unrelated_prose_conflicts_noisy_ocr_adjacent_tables_and_panels() -> None:
    # 1. Unrelated narrative prose mentioning a concrete monetary transaction -> MUST REJECT!
    unrelated = (
        "During 2024, Fjordline Maritime ASA issued EUR 400 million in green bonds and paid a "
        "NOK 500 registration fee per vessel.\n"
        "\n"
        "Line Item            2024        2023\n"
        "Port revenue         7,120       6,840\n"
    )
    r_unrel, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Port revenue in 2024?",
        answer="In 2024, Port revenue was 7,120.",
        pages=[("E1", "unrel", unrelated, 1, "text")],
        cited_ids=["E1"],
    )
    assert r_unrel.answer_changed is False

    # 2. Adjacent tables: single-table "below" declaration applies to Table 1 ONLY, NOT Table 2!
    adj_tables = (
        "All amounts below are expressed in CAD millions.\n"
        "\n"
        "Line Item            2024        2023\n"
        "Timber sales         1,450       1,310\n"
        "\n"
        "Supplemental Operating Schedule\n"
        "Line Item            2024        2023\n"
        "Logistics cost       620         580\n"
    )
    r_t1, b_t1 = _run_variant(
        variant="v3c_contextual",
        question="What were Timber sales in 2024?",
        answer="In 2024, Timber sales were 1,450.",
        pages=[("E1", "adj_tbl", adj_tables, 2, "text")],
        cited_ids=["E1"],
    )
    assert r_t1.completed_answer == "In 2024, Timber sales were CAD 1,450 million."
    _assert_all_spans_verbatim(r_t1, b_t1)

    r_t2, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Logistics cost in 2024?",
        answer="In 2024, Logistics cost was 620.",
        pages=[("E1", "adj_tbl", adj_tables, 2, "text")],
        cited_ids=["E1"],
    )
    assert r_t2.answer_changed is False

    # 3. Conflicting header/cell vs contextual prose -> MUST REJECT!
    conflict_body = (
        "All amounts below are expressed in EUR millions.\n"
        "\n"
        "Line Item            2024        2023\n"
        "Opening balance      $ 1,200     $ 1,100\n"
        "Net revenue            2,400       2,200\n"
        "Closing balance      $   900     $   850\n"
    )
    for var in ("v3c_contextual", "v3bc_bracket_and_contextual"):
        r_conf, _ = _run_variant(
            variant=var,
            question="What was Net revenue in 2024?",
            answer="In 2024, Net revenue was 2,400.",
            pages=[("E1", "conf_cur", conflict_body, 3, "text")],
            cited_ids=["E1"],
        )
        assert all(fd.added_currency is None for fd in r_conf.field_decisions)

    # 4. Noisy OCR introductory text -> MUST REJECT!
    noisy_ocr = (
        "A11 am0unts be1ow are in CHF m1ll!ons.\n"
        "\n"
        "Line Item            2024        2023\n"
        "Grid revenue         4,820       4,510\n"
    )
    r_ocr, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Grid revenue in 2024?",
        answer="In 2024, Grid revenue was 4,820.",
        pages=[("E1", "ocr_bad", noisy_ocr, 4, "image")],
        cited_ids=["E1"],
    )
    assert r_ocr.answer_changed is False

    # 5. Side-by-side panels: Panel A prose must NOT bleed into Panel B!
    panels_body = (
        "All amounts below in EUR millions        Panel B Schedule\n"
        "Metric              2024                 Metric              2024\n"
        "Europe revenue      540                  Asia revenue        780\n"
    )
    r_pan, _ = _run_variant(
        variant="v3c_contextual",
        question="What was Asia revenue in 2024?",
        answer="In 2024, Asia revenue was 780.",
        pages=[("E1", "panel_iso", panels_body, 5, "text")],
        cited_ids=["E1"],
    )
    assert r_pan.answer_changed is False


# ---------------------------------------------------------------------------
# 6. Independent V3-B vs V3-C Behavior and Combined V3-BC Source Separation
# ---------------------------------------------------------------------------


def test_independent_b_and_c_behavior_and_combined_bc_separate_source_logging() -> None:
    # Table has NO explicit currency banner, scale ONLY in preceding prose, and '$' anchors above & below!
    body = (
        "Harborview Consumer Corp.\n"
        "All amounts below are expressed in millions.\n"
        "\n"
        "Line Item                    2024          2023\n"
        "Company-operated sales       $ 29,766.9    $ 29,462.3\n"
        "Total net revenues             36,176.2      35,975.6\n"
        "Operating income             $  5,408.8    $  5,870.8\n"
    )
    q = "What were Total net revenues in 2024?"
    ans = "In 2024, Total net revenues were 36,176.2."

    # V3-A: no banner attached -> unchanged
    res_a, _ = _run_variant(
        variant="v3a_explicit",
        question=q,
        answer=ans,
        pages=[("E1", "combo_doc", body, 10, "text")],
        cited_ids=["E1"],
    )
    assert res_a.answer_changed is False

    # V3-B: gets '$' from bracket anchors ONLY, does NOT read prose scale -> partial
    res_b, bodies_b = _run_variant(
        variant="v3b_bracket_dollar",
        question=q,
        answer=ans,
        pages=[("E1", "combo_doc", body, 10, "text")],
        cited_ids=["E1"],
    )
    assert res_b.completed_answer == "In 2024, Total net revenues were $36,176.2."
    assert res_b.field_decisions[0].added_currency == "$"
    assert res_b.field_decisions[0].added_scale is None
    _assert_all_spans_verbatim(res_b, bodies_b)

    # V3-C: gets 'million' from contextual prose ONLY, B's '$' anchor inference DISABLED -> partial
    res_c, bodies_c = _run_variant(
        variant="v3c_contextual",
        question=q,
        answer=ans,
        pages=[("E1", "combo_doc", body, 10, "text")],
        cited_ids=["E1"],
    )
    assert res_c.completion_status == "partial"
    assert res_c.completed_answer == "In 2024, Total net revenues were 36,176.2 million."
    assert res_c.field_decisions[0].added_currency is None
    assert res_c.field_decisions[0].added_scale == "million"
    assert res_c.field_decisions[0].scale_inheritance_mode == "contextual_prose"
    assert res_c.field_decisions[0].anchor_above_span is None
    _assert_all_spans_verbatim(res_c, bodies_c)

    # V3-BC: gets '$' from B anchors AND 'million' from C prose, recording BOTH sources separately!
    res_bc, bodies_bc = _run_variant(
        variant="v3bc_bracket_and_contextual",
        question=q,
        answer=ans,
        pages=[("E1", "combo_doc", body, 10, "text")],
        cited_ids=["E1"],
    )
    assert res_bc.rule_version == E8A_V3BC_RULE_VERSION
    assert res_bc.completion_status == "applied"
    assert res_bc.completed_answer == "In 2024, Total net revenues were $36,176.2 million."
    fd_bc = res_bc.field_decisions[0]
    assert fd_bc.added_currency == "$"
    assert fd_bc.added_scale == "million"
    assert fd_bc.currency_inheritance_mode == "bracket_dollar_anchors"
    assert fd_bc.scale_inheritance_mode == "contextual_prose"
    assert fd_bc.anchor_above_span is not None and "$" in fd_bc.anchor_above_span
    assert fd_bc.anchor_below_span is not None and "$" in fd_bc.anchor_below_span
    assert fd_bc.context_source_span is not None and "millions" in fd_bc.context_source_span
    _assert_all_spans_verbatim(res_bc, bodies_bc)


def test_v3c_and_v3bc_replay_distinct_summaries(tmp_path: Path) -> None:
    body = (
        "Harborview Consumer Corp.\n"
        "All amounts below are expressed in millions.\n"
        "\n"
        "Line Item                    2024          2023\n"
        "Company-operated sales       $ 29,766.9    $ 29,462.3\n"
        "Total net revenues             36,176.2      35,975.6\n"
        "Operating income             $  5,408.8    $  5,870.8\n"
    )
    q = "What were Total net revenues in 2024?"
    ans = "In 2024, Total net revenues were 36,176.2."
    prompt = _build_text_prompt(q, [("E1", body)])
    run_id = "20261217T000000Z-coord-formal-external-synv3c"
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
        "final_citations": [{"source": "harborview_2024", "page": 10}],
        "calculation_result": {"calculation_status": "disabled"},
        "evidence_set": {
            "id_map": {"E1": "harborview_2024::p10"},
            "pages": [
                {
                    "evidence_id": "E1",
                    "canonical_page_id": "harborview_2024::p10",
                    "source": "harborview_2024",
                    "page": 10,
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
            "citations": [{"source": "harborview_2024", "page": 10}],
            "routing_trace": {"final_route": "text"},
            "crops": [],
        },
        "observations": [],
    }
    resp_path = run_dir / "responses.jsonl"
    resp_path.write_text(json.dumps(index_rec) + "\n" + json.dumps(query_rec) + "\n", encoding="utf-8")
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
    sum_c = replay_saved_responses(
        archive_path=zpath, output_dir=tmp_path / "out_c", spec=spec, variant="v3c_contextual"
    )
    sum_bc = replay_saved_responses(
        archive_path=zpath, output_dir=tmp_path / "out_bc", spec=spec, variant="v3bc_bracket_and_contextual"
    )
    assert sum_c["rule_version"] == E8A_V3C_RULE_VERSION
    assert sum_bc["rule_version"] == E8A_V3BC_RULE_VERSION
    assert sum_c["e8a_configuration_sha256"] != sum_bc["e8a_configuration_sha256"]
    assert sum_c["field_counts"]["accepted_currency_edits"] == 0
    assert sum_c["field_counts"]["accepted_scale_edits"] == 1
    assert sum_bc["field_counts"]["accepted_currency_edits"] == 1
    assert sum_bc["field_counts"]["accepted_scale_edits"] == 1
