"""CPU-only unit tests for src.evaluation.capstone_benchmark."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from src.evaluation import capstone_benchmark as cb


def _make_fts_db(rows: list[tuple[Any, ...]]) -> sqlite3.Connection:
    database = sqlite3.connect(":memory:")
    database.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "doc_id UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, heading, "
        "word_count UNINDEXED, image_count UNINDEXED, rotation UNINDEXED, "
        "ocr_quality UNINDEXED, img_area_ratio UNINDEXED, tokenize='porter unicode61')"
    )
    for row in rows:
        if len(row) == 5:
            doc_id, page, route, body, issuer = row
            compact = cb.compact_page_text(body)
            heading = cb.extract_heading_text(compact, max_lines=6)
            wc = len(compact.split())
            ic, rot, oq, ratio = (0, 0, 1.0, 0.0) if route == "text" else (1, 0, 0.9, 0.95)
        else:
            doc_id, page, route, body, issuer, heading, wc, ic, rot, oq, ratio = row
            compact = cb.compact_page_text(body)
        database.execute(
            "INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_id, page, route, compact, issuer, heading, wc, ic, rot, oq, ratio),
        )
    return database


def test_match_question_issuers_distinguishes_msc_and_msci() -> None:
    assert cb.match_question_issuers("What was MSCI Inc.'s FY2024 operating margin?") == [
        "MSCI 2024 Annual Report"
    ]
    assert cb.match_question_issuers("What was MSC Industrial Direct's free cash flow?") == [
        "MSC_General_Investor_Presentation_Fiscal_2024_Q4"
    ]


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
        blocked, reason = cb.check_out_of_scope(
            db,
            "What will MSCI Inc.'s stock price be in FY2026, and should investors buy MSCI shares?",
        )
        assert blocked and reason == "financial_advice_or_forecast"

        blocked_unknown, reason_unknown = cb.check_out_of_scope(
            db, "What was NVIDIA's Data Center revenue in FY2025?"
        )
        assert blocked_unknown and reason_unknown == "unknown_issuer_not_in_corpus"

        blocked_known_trap, reason_trap = cb.check_out_of_scope(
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
        hits = cb.retrieve_top_k(
            db, "From Apple Inc.'s statements, what were research and development expenses?", k=5
        )
        assert len(hits) <= 5
        assert hits[0]["page_id"] == "FY24_Q4_Consolidated_Financial_Statements::p1"

        beigene_hits = cb.retrieve_top_k(
            db, "From BeiGene's consolidated revenues, what were research expenses?", k=5
        )
        assert len(beigene_hits) == 5
        assert all(hit["doc_id"] == "2025032701037" for hit in beigene_hits)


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
    assert cb.choose_route(question, [candidate]) == expected


def test_choose_route_multi_page_clean_scan_cover_stays_text() -> None:
    cands = [
        {"doc_id": "mdf", "route": "image", "ocr_quality": 0.65, "word_count": 20, "image_count": 1, "img_area_ratio": 0.95},
        {"doc_id": "mdf", "route": "image", "ocr_quality": 0.90, "word_count": 320, "image_count": 1, "img_area_ratio": 0.95},
    ]
    assert cb.choose_route("Who was the engagement partner for MDF?", cands) == "text"


def test_select_context_pages_filters_to_primary_doc() -> None:
    cands = [
        {"doc_id": "docA", "page": 10},
        {"doc_id": "docB", "page": 2},
        {"doc_id": "docA", "page": 11},
        {"doc_id": "docA", "page": 12},
        {"doc_id": "docA", "page": 13},
    ]
    selected3 = cb.select_context_pages(cands, max_pages=3)
    assert [c["page"] for c in selected3] == [10, 11, 12]
    assert all(c["doc_id"] == "docA" for c in selected3)


def test_compute_retrieval_metrics_and_refusal() -> None:
    records = [
        {
            "id": "Q01",
            "category": "digital_prose",
            "expected_page_ids": ["docA::p1"],
            "candidates": [{"page_id": "docA::p1"}, {"page_id": "docA::p2"}],
        },
        {
            "id": "Q02",
            "category": "complex_table",
            "expected_page_ids": ["docB::p4", "docB::p5"],
            "candidates": [
                {"page_id": "docB::p1"},
                {"page_id": "docB::p4"},
                {"page_id": "docB::p5"},
            ],
        },
        {
            "id": "Q03",
            "category": "visual_chart",
            "expected_page_ids": ["docC::p9"],
            "candidates": [{"page_id": "docC::p1"}],
        },
        {
            "id": "Q21",
            "category": "out_of_scope",
            "expected_page_ids": [],
            "text_result": {"status": "NOT_COVERED"},
        },
    ]
    metrics = cb.compute_retrieval_metrics(records)
    overall = metrics["overall"]
    assert overall["count"] == 3
    assert overall["hit_at_1_count"] == 1
    assert overall["hit_at_5_count"] == 2
    assert overall["hit_at_1"] == pytest.approx(1 / 3, abs=1e-4)
    assert overall["hit_at_5"] == pytest.approx(2 / 3, abs=1e-4)
    assert overall["recall_at_5"] == pytest.approx(2 / 3, abs=1e-4)
    assert overall["mrr"] == pytest.approx((1.0 + 0.5 + 0.0) / 3, abs=1e-4)

    refusal = cb.compute_refusal_metrics(records, "text_result")
    assert refusal == {"count": 1, "refused": 1, "refusal_rate": 1.0}


def test_mocked_text_and_vlm_qa_validate_citations_and_not_covered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        cb,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 500_000_000,
            "message": {
                "content": json.dumps({"answer": "$93,736 million", "evidence_ids": ["E1"]})
            },
        },
    )
    text_res = cb.ask_text_model(
        "What was Net Income?",
        [
            {
                "page_id": "doc::p4",
                "doc_id": "doc",
                "source": "doc",
                "page": 4,
                "parser_used": "docling_tableformer",
                "evidence_text": "Net income $93,736",
            }
        ],
    )
    assert text_res["status"] == "answered"
    assert text_res["answer"] == "$93,736 million"
    assert text_res["citations"] == [{"source": "doc", "page": 4}]

    monkeypatch.setattr(
        cb,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 400_000_000,
            "message": {"content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": []})},
        },
    )
    vlm_res = cb.ask_vlm_model(
        "What was FY2025 return?",
        [
            {
                "page_id": "doc::p14",
                "doc_id": "doc",
                "source": "doc",
                "page": 14,
                "crop_size": [1000, 1200],
                "image_b64": "ZmFrZQ==",
            }
        ],
    )
    assert vlm_res["status"] == "NOT_COVERED"


def test_compact_page_text_and_extract_heading() -> None:
    raw = "  \n  CONSOLIDATED   STATEMENTS    OF   INCOME  \n\n\t\t2024\t\t\t2023  \n  Revenue    $2,856,128    $2,528,920 \n"
    compacted = cb.compact_page_text(raw)
    assert compacted == (
        "CONSOLIDATED  STATEMENTS  OF  INCOME\n"
        "2024  2023\n"
        "Revenue  $2,856,128  $2,528,920"
    )
    assert cb.extract_heading_text(compacted, max_lines=2) == (
        "CONSOLIDATED  STATEMENTS  OF  INCOME\n2024  2023"
    )


def test_score_ocr_readability_distinguishes_clean_and_garbled() -> None:
    clean_ocr = (
        "MANAGEMENT AND DEVELOPMENT FOUNDATION (MDF)\n"
        "STATEMENT OF FINANCIAL POSITION AS AT 30 JUNE 2024\n"
        "Total Assets 133,130,134 Cash and Bank Balance 36,996,605 Rupees"
    )
    garbled_ocr = "18>.S ls £s S | zs 1d igis T | | areS £8 le | | zs= leJ@ Ss wy is | ome | 3 | i 7"
    assert cb.score_ocr_readability(clean_ocr) > 0.75
    assert cb.score_ocr_readability(garbled_ocr) < 0.25
    assert cb.score_ocr_readability("") == 0.0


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
        hits = cb.retrieve_top_k(
            db,
            "From BeiGene, Ltd.'s Consolidated Statements of Operations for 2024, what were Product revenue and Total revenues?",
            k=5,
        )
        assert hits[0]["page_id"] == "2025032701037::p4"


def test_safe_eval_arithmetic_valid_and_blocked() -> None:
    vars_map = {"services_2024": 96169.0, "total_2024": 391035.0, "services_2023": 85200.0}
    share = cb.safe_eval_arithmetic("(services_2024 / total_2024) * 100", vars_map)
    growth = cb.safe_eval_arithmetic("((services_2024 - services_2023) / services_2023) * 100", vars_map)
    assert share == pytest.approx(24.59345, abs=1e-4)
    assert growth == pytest.approx(12.87441, abs=1e-4)
    assert cb.safe_eval_arithmetic("-services_2023 + 1000", vars_map) == pytest.approx(-84200.0)

    for bad_expr in (
        "__import__('os').system('echo hi')",
        "abs(-5)",
        "unknown_var + 1",
        "services_2024 / 0",
        "services_2024 ** 2",
        "",
    ):
        with pytest.raises(ValueError):
            cb.safe_eval_arithmetic(bad_expr, vars_map)


def test_parse_verified_response_handles_string_and_list_ids() -> None:
    evidence = {"E1": {"source": "doc", "page": 14}}
    assert cb.parse_verified_response('{"answer": "41%", "evidence_id": "E1"}', evidence) == {
        "status": "answered",
        "answer": "41%",
        "citations": [{"source": "doc", "page": 14}],
    }
    assert cb.parse_verified_response(
        '{"answer": "41%", "evidence_ids": ["E1", "E1"]}', evidence
    ) == {
        "status": "answered",
        "answer": "41%",
        "citations": [{"source": "doc", "page": 14}],
    }
    assert cb.parse_verified_response('{"answer": "41%", "evidence_id": "E2"}', evidence) == {
        "status": "invalid_citation"
    }
    assert cb.parse_verified_response('{"answer": "41%", "evidence_ids": []}', evidence) == {
        "status": "invalid_citation"
    }
    assert cb.parse_verified_response('{"answer": "NOT_COVERED", "evidence_id": ""}', evidence) == {
        "status": "NOT_COVERED"
    }


def test_run_calculation_qa_computes_exact_math_and_handles_not_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence_pages = [
        {
            "page_id": "apple::p1",
            "doc_id": "apple",
            "source": "apple",
            "page": 1,
            "parser_used": "pymupdf_tables",
            "evidence_text": "Services 96,169 (2024) 85,200 (2023); Total net sales 391,035 (2024)",
        }
    ]
    monkeypatch.setattr(
        cb,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 800_000_000,
            "message": {
                "content": json.dumps(
                    {
                        "not_covered": False,
                        "unit_note": "USD in millions",
                        "inputs": [
                            {"name": "services_2024", "value": 96169},
                            {"name": "services_2023", "value": 85200},
                            {"name": "total_2024", "value": 391035},
                        ],
                        "computations": [
                            {
                                "label": "Services share of total net sales",
                                "expr": "(services_2024 / total_2024) * 100",
                                "unit": "%",
                            },
                            {
                                "label": "YoY Services dollar growth",
                                "expr": "services_2024 - services_2023",
                                "unit": "million USD",
                            },
                            {
                                "label": "YoY Services percentage growth",
                                "expr": "((services_2024 - services_2023) / services_2023) * 100",
                                "unit": "%",
                            },
                        ],
                        "evidence_ids": ["E1"],
                    }
                )
            },
        },
    )
    res = cb.run_calculation_qa(
        "Calculate Services net sales percentage and YoY growth.", evidence_pages
    )
    assert res["status"] == "answered"
    assert res["used_calculator"] is True
    assert "24.59%" in res["answer"]
    assert "10,969 million USD" in res["answer"]
    assert "12.87%" in res["answer"]
    assert res["citations"] == [{"source": "apple", "page": 1}]

    monkeypatch.setattr(
        cb,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 200_000_000,
            "message": {
                "content": json.dumps(
                    {
                        "not_covered": True,
                        "unit_note": "",
                        "inputs": [],
                        "computations": [],
                        "evidence_ids": [],
                    }
                )
            },
        },
    )
    oos_res = cb.run_calculation_qa("Calculate FY2025 Services growth.", evidence_pages)
    assert oos_res["status"] == "NOT_COVERED"


def test_thinking_and_calculation_cues() -> None:
    assert cb.needs_thinking("Which fiscal year had the highest Net Position?")
    assert not cb.needs_thinking("What is BeiGene's Hong Kong Stock Exchange stock code?")
    assert not cb.needs_thinking("What drove the 9.9% increase in Index revenues?")
    assert cb.is_calculation_question("Calculate MSCI's FY2024 operating margin (%)")
    assert not cb.is_calculation_question("Who are the independent external auditors?")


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
        hits = cb.retrieve_top_k(
            db,
            "From MSC Industrial Direct's cash flow reconciliation table (slide 28), what was Free cash flow?",
            k=5,
        )
        assert hits[0]["page_id"] == "MSC_General_Investor_Presentation_Fiscal_2024_Q4::p28"


def test_clean_markdown_table_strips_empty_spacer_columns() -> None:
    raw_md = (
        "| Item | Col2 | 2024 | Col4 |\n"
        "| --- | --- | --- | --- |\n"
        "| Products | | $69,958 | |\n"
        "| Services | | 24,972 | |"
    )
    cleaned = cb.clean_markdown_table(raw_md)
    assert cleaned == (
        "| Item | 2024 |\n"
        "| --- | --- |\n"
        "| Products | $69,958 |\n"
        "| Services | 24,972 |"
    )


def test_trim_whitespace_pil_preserves_content_edges() -> None:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 50, 360, 240), fill=(10, 40, 120))
    trimmed = cb.trim_whitespace_pil(img, threshold=248, pad_px=10)
    assert trimmed.size == (341, 211)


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
        hits = cb.retrieve_top_k(
            db,
            "In Appendix 2 (Delays in bids evaluation process) of the Rwanda PFM Reform Project, what was the delay?",
            k=5,
        )
        assert hits[0]["page_id"] == "P1648071cc8a050af18c651fbf05a712e93::p48"


def test_extremum_comparator_selects_max_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert cb.is_extremum_question(
        "Which fiscal year had the highest Net Position Available for Benefits?"
    )
    assert not cb.is_extremum_question("On the Five-Year Stock Graph, rank highest to lowest")
    assert not cb.is_extremum_question("Calculate FY2024 operating margin (%)")

    evidence_pages = [
        {
            "page_id": "elpaso::p133",
            "doc_id": "elpaso",
            "source": "elpaso",
            "page": 133,
            "parser_used": "pymupdf_text",
            "evidence_text": "2024 990,935,503 | 2021 1,038,684,146 | 2020 877,989,396",
        }
    ]
    monkeypatch.setattr(
        cb,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 300_000_000,
            "message": {
                "content": json.dumps(
                    {
                        "not_covered": False,
                        "metric": "Net Position Available for Benefits",
                        "unit": "$",
                        "direction": "max",
                        "records": [
                            {"label": "2024", "value": 990935503},
                            {"label": "2021", "value": 1038684146},
                            {"label": "2020", "value": 877989396},
                        ],
                        "evidence_ids": ["E1"],
                    }
                )
            },
        },
    )
    res = cb.run_extremum_qa(
        "Which fiscal year had the highest Net Position Available for Benefits?",
        evidence_pages,
    )
    assert res["status"] == "answered"
    assert res["used_extremum_comparator"] is True
    assert "2021" in res["answer"]
    assert "$1,038,684,146" in res["answer"]
    assert res["citations"] == [{"source": "elpaso", "page": 133}]

    # Fallback when fewer than 2 records are extracted
    responses = iter(
        [
            {"eval_duration": 100_000_000, "message": {"content": json.dumps({"not_covered": False, "metric": "x", "unit": "$", "direction": "max", "records": [{"label": "2024", "value": 1}], "evidence_ids": ["E1"]})}},
            {"eval_duration": 100_000_000, "message": {"content": json.dumps({"answer": "fallback ok", "evidence_ids": ["E1"]})}},
        ]
    )
    monkeypatch.setattr(cb, "post_ollama_chat", lambda payload: next(responses))
    fb = cb.run_extremum_qa("Which year was highest?", evidence_pages)
    assert fb["status"] == "answered"
    assert fb["answer"] == "fallback ok"


def test_run_calculation_qa_normalizes_unscaled_percentage_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence_pages = [
        {
            "page_id": "mdf::p5",
            "doc_id": "mdf",
            "source": "mdf",
            "page": 5,
            "parser_used": "tesseract_ocr",
            "evidence_text": "Funds Utilized 268,388,264; Projects 263,364,834; Operating Costs 5,023,430",
        }
    ]
    monkeypatch.setattr(
        cb,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 200_000_000,
            "message": {
                "content": json.dumps(
                    {
                        "not_covered": False,
                        "unit_note": "Rupees",
                        "inputs": [
                            {"name": "projects", "value": 263364834},
                            {"name": "op_costs", "value": 5023430},
                        ],
                        "computations": [
                            {
                                "label": "Projects share",
                                "expr": "projects / (projects + op_costs)",
                                "unit": "%",
                            },
                            {
                                "label": "Operating Costs share",
                                "expr": "(op_costs / (projects + op_costs)) * 100",
                                "unit": "%",
                            },
                        ],
                        "evidence_ids": ["E1"],
                    }
                )
            },
        },
    )
    res = cb.run_calculation_qa("Calculate expense split.", evidence_pages)
    assert res["status"] == "answered"
    assert "98.13%" in res["answer"]
    assert "1.87%" in res["answer"]
