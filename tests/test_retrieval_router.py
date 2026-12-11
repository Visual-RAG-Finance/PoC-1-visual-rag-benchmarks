"""CPU-only unit tests for src.retrieval (FTS5 retriever, OOS gate, and routing)."""

from __future__ import annotations

import sqlite3
from typing import Any

import pytest

from src.indexing.ocr import compact_page_text, extract_heading_text
from src.retrieval.fts_retriever import (
    check_out_of_scope,
    match_question_documents,
    retrieve_top_k,
    select_context_pages,
)
from src.retrieval.router import (
    choose_route,
    is_calculation_question,
    is_extremum_question,
    needs_thinking,
)


def _make_fts_db(rows: list[tuple[Any, ...]]) -> sqlite3.Connection:
    database = sqlite3.connect(":memory:")
    database.execute(
        "CREATE TABLE documents (doc_id TEXT PRIMARY KEY, file TEXT NOT NULL, profile TEXT NOT NULL)"
    )
    database.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "doc_id UNINDEXED, page UNINDEXED, route UNINDEXED, body, doc_profile, heading, "
        "word_count UNINDEXED, image_count UNINDEXED, rotation UNINDEXED, "
        "ocr_quality UNINDEXED, img_area_ratio UNINDEXED, tokenize='porter unicode61')"
    )
    doc_profiles: dict[str, str] = {}
    for row in rows:
        if len(row) == 5:
            doc_id, page, route, body, profile = row
            compact = compact_page_text(body)
            heading = extract_heading_text(compact, max_lines=6)
            wc = len(compact.split())
            ic, rot, oq, ratio = (0, 0, 1.0, 0.0) if route == "text" else (1, 0, 0.9, 0.95)
        else:
            doc_id, page, route, body, profile, heading, wc, ic, rot, oq, ratio = row
            compact = compact_page_text(body)
        doc_profiles.setdefault(str(doc_id), str(profile))
        database.execute(
            "INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_id, page, route, compact, profile, heading, wc, ic, rot, oq, ratio),
        )
    for doc_id, profile in doc_profiles.items():
        database.execute(
            "INSERT INTO documents VALUES (?, ?, ?)",
            (doc_id, f"{doc_id}.pdf", profile),
        )
    return database


def test_match_question_documents_distinguishes_similar_acronyms_dynamically() -> None:
    with _make_fts_db(
        [
            ("acme_2024_presentation", 1, "text", "ACME Industrial Supply overview.", "ACME Industrial Supply Direct"),
            ("acmex_annual_report", 1, "text", "ACMEX Inc. Annual Report 2024.", "ACMEX Inc. Annual Report"),
            ("nordic_grid_report", 1, "text", "Nordic Grid AB audited statements.", "Nordic Grid AB"),
        ]
    ) as db:
        assert match_question_documents(db, "What was ACMEX Inc.'s FY2024 operating margin?") == [
            "acmex_annual_report"
        ]
        assert match_question_documents(db, "What was ACME Industrial Direct's free cash flow?") == [
            "acme_2024_presentation"
        ]
        assert match_question_documents(db, "What were Nordic Grid AB's total revenues?") == [
            "nordic_grid_report"
        ]
        assert match_question_documents(db, "What was Zephyr Robotics' revenue?") == []


def test_check_out_of_scope_handles_advice_unknown_entity_and_valid_queries() -> None:
    with _make_fts_db(
        [
            (
                "2024-Annual-Comprehensive-Financial-Report",
                14,
                "text",
                "City of El Paso Employees Retirement Trust 2024 financial statements.",
                "City of El Paso Employees Retirement Trust",
            ),
            (
                "MSCI 2024 Annual Report",
                3,
                "text",
                "MSCI Inc. Operating revenues in 2024.",
                "MSCI Inc.",
            ),
        ]
    ) as db:
        blocked, reason = check_out_of_scope(
            db,
            "What will MSCI Inc.'s stock price be in FY2026, and should investors buy MSCI shares?",
        )
        assert blocked and reason == "financial_advice_or_forecast"

        blocked_future_any_year, reason_future = check_out_of_scope(
            db,
            "What will Acme Holdings' share price reach in FY2031, and do you recommend buying?",
        )
        assert blocked_future_any_year and reason_future == "financial_advice_or_forecast"

        blocked_unknown, reason_unknown = check_out_of_scope(
            db, "What was Zephyr Robotics' Data Center revenue in FY2025?"
        )
        assert blocked_unknown and reason_unknown == "unknown_issuer_not_in_corpus"

        blocked_known_trap, reason_trap = check_out_of_scope(
            db,
            "What was the City of El Paso Employees Retirement Trust's net return for August 31, 2025?",
        )
        assert not blocked_known_trap and reason_trap is None


def test_retrieve_top_k_prioritizes_matching_issuer_and_limits_to_5() -> None:
    rows = [
        (
            "2025032701037",
            p,
            "text",
            f"BeiGene consolidated revenues page {p} research and development expenses",
            "BeiGene, Ltd.",
        )
        for p in range(1, 8)
    ] + [
        (
            "FY24_Q4_Consolidated_Financial_Statements",
            1,
            "text",
            "Apple consolidated statements of operations revenue research and development",
            "Apple Inc.",
        )
    ]
    with _make_fts_db(rows) as db:
        hits = retrieve_top_k(
            db, "From Apple Inc.'s statements, what were research and development expenses?", k=5
        )
        assert len(hits) <= 5
        assert hits[0]["page_id"] == "FY24_Q4_Consolidated_Financial_Statements::p1"

        beigene_hits = retrieve_top_k(
            db, "From BeiGene's consolidated revenues, what were research expenses?", k=5
        )
        assert len(beigene_hits) == 5
        assert all(hit["doc_id"] == "2025032701037" for hit in beigene_hits)


def test_retrieve_top_k_heading_boost_promotes_statement_title() -> None:
    rows = [
        (
            "2025032701037",
            38,
            "text",
            "Note 12 Research and Development\nProduct revenue net collaboration revenue total revenues and research expenses in 2024.",
            "BeiGene, Ltd.",
            "Note 12 Research and Development",
            14,
            0,
            0,
            1.0,
            0.0,
        ),
        (
            "2025032701037",
            4,
            "text",
            "CONSOLIDATED STATEMENTS OF OPERATIONS\nYear Ended December 31, 2024\nProduct revenue, net 3,779,546\nCollaboration revenue 30,695\nTotal revenues 3,810,241\nResearch and development expenses 1,953,295",
            "BeiGene, Ltd.",
            "CONSOLIDATED STATEMENTS OF OPERATIONS\nYear Ended December 31, 2024\nProduct revenue, net 3,779,546",
            26,
            0,
            0,
            1.0,
            0.0,
        ),
    ]
    with _make_fts_db(rows) as db:
        hits = retrieve_top_k(
            db,
            "From BeiGene, Ltd.'s Consolidated Statements of Operations for 2024, what were Product revenue and Total revenues?",
            k=5,
        )
        assert hits[0]["page_id"] == "2025032701037::p4"


def test_retrieve_top_k_promotes_explicit_slide_or_page_reference() -> None:
    rows = [
        (
            "MSC_General_Investor_Presentation_Fiscal_2024_Q4",
            17,
            "text",
            "Cash flow conversion was 199% for MSC Industrial Direct.",
            "MSC Industrial Direct",
            "CASH FLOW",
            10,
            0,
            90,
            1.0,
            0.0,
        ),
        (
            "MSC_General_Investor_Presentation_Fiscal_2024_Q4",
            28,
            "image",
            "Reconciliation of GAAP and Non-GAAP cash flow.",
            "MSC Industrial Direct",
            "Reconciliation",
            8,
            1,
            90,
            0.78,
            0.30,
        ),
    ]
    with _make_fts_db(rows) as db:
        hits = retrieve_top_k(
            db,
            "From MSC Industrial Direct's cash flow reconciliation table (slide 28), what was Free cash flow?",
            k=5,
        )
        assert hits[0]["page_id"] == "MSC_General_Investor_Presentation_Fiscal_2024_Q4::p28"


def test_retrieve_top_k_promotes_appendix_heading_and_ignores_toc() -> None:
    rows = [
        (
            "P1648071cc8a050af18c651fbf05a712e93",
            2,
            "text",
            "Table of Contents\nAppendix 2: Delays in bids evaluation process ..... 48",
            "Rwanda Public Finance Management Reform Project",
            "Table of Contents",
            11,
            0,
            0,
            1.0,
            0.0,
        ),
        (
            "P1648071cc8a050af18c651fbf05a712e93",
            40,
            "text",
            "Delays in bids evaluation process were noted in Rwanda PFM compliance audit report.",
            "Rwanda Public Finance Management Reform Project",
            "COMPLIANCE AUDIT REPORT",
            13,
            0,
            0,
            1.0,
            0.0,
        ),
        (
            "P1648071cc8a050af18c651fbf05a712e93",
            48,
            "image",
            "PUBLIC FINANCIAL MANAGEMENT REFORM PROJECT\nAppendix 2: Delays in bids evaluation process\n174 114 60 929,544,622",
            "Rwanda Public Finance Management Reform Project",
            "PUBLIC FINANCIAL MANAGEMENT REFORM PROJECT",
            17,
            1,
            90,
            0.41,
            1.0,
        ),
    ]
    with _make_fts_db(rows) as db:
        hits = retrieve_top_k(
            db,
            "In Appendix 2 (Delays in bids evaluation process) of the Rwanda PFM Reform Project, what was the delay?",
            k=5,
        )
        assert hits[0]["page_id"] == "P1648071cc8a050af18c651fbf05a712e93::p48"


@pytest.mark.parametrize(
    ("question", "candidate", "expected"),
    [
        ("What was Apple's GAAP Net Income?", {"route": "text"}, "text"),
        ("What does the Actual Asset Allocation pie chart show?", {"route": "text"}, "visual"),
        ("What were MSC's ADS YoY Trends bar chart percentages?", {"route": "text"}, "visual"),
        (
            "What were MDF's Cash and Bank Balance?",
            {"route": "image", "ocr_quality": 0.92, "word_count": 120, "image_count": 1, "img_area_ratio": 0.95},
            "text",
        ),
        (
            "What was the evaluation delay in days?",
            {"route": "image", "ocr_quality": 0.25, "word_count": 230, "image_count": 1, "img_area_ratio": 0.95},
            "visual",
        ),
        (
            "What were Free cash flow conversion percentages?",
            {"route": "image", "ocr_quality": 0.85, "word_count": 40, "image_count": 1, "img_area_ratio": 0.95},
            "visual",
        ),
        (
            "From MSC slide 28 table, what was Free cash flow?",
            {"route": "image", "ocr_quality": 0.84, "word_count": 110, "image_count": 1, "img_area_ratio": 0.30},
            "visual",
        ),
        ("Low-info minimal scan dict?", {"route": "image"}, "visual"),
    ],
)
def test_choose_route(question: str, candidate: dict[str, object], expected: str) -> None:
    assert choose_route(question, [candidate]) == expected


def test_choose_route_multi_page_clean_scan_cover_stays_text() -> None:
    cands = [
        {"doc_id": "mdf", "route": "image", "ocr_quality": 0.65, "word_count": 20, "image_count": 1, "img_area_ratio": 0.95},
        {"doc_id": "mdf", "route": "image", "ocr_quality": 0.90, "word_count": 320, "image_count": 1, "img_area_ratio": 0.95},
    ]
    assert choose_route("Who was the engagement partner for MDF?", cands) == "text"


def test_select_context_pages_filters_to_primary_doc() -> None:
    cands = [
        {"doc_id": "docA", "page": 10},
        {"doc_id": "docB", "page": 2},
        {"doc_id": "docA", "page": 11},
        {"doc_id": "docA", "page": 12},
        {"doc_id": "docA", "page": 13},
    ]
    selected3 = select_context_pages(cands, max_pages=3)
    assert [c["page"] for c in selected3] == [10, 11, 12]
    assert all(c["doc_id"] == "docA" for c in selected3)


def test_thinking_and_calculation_cues() -> None:
    assert needs_thinking("Which fiscal year had the highest Net Position?")
    assert not needs_thinking("What is BeiGene's Hong Kong Stock Exchange stock code?")
    assert not needs_thinking("What drove the 9.9% increase in Index revenues?")
    assert is_calculation_question("Calculate MSCI's FY2024 operating margin (%)")
    assert not is_calculation_question("Who are the independent external auditors?")
    assert is_extremum_question("Which fiscal year had the highest Net Position Available for Benefits?")
    assert not is_extremum_question("On the Five-Year Stock Graph, rank highest to lowest")
    assert not is_extremum_question("Calculate FY2024 operating margin (%)")
