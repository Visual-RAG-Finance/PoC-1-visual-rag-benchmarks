"""CPU-only unit tests for src.qa (citations, AST calculator, text QA, visual QA)."""

from __future__ import annotations

import json

import pytest

from src.core import ollama
from src.qa.calculator import safe_eval_arithmetic
from src.qa.citations import parse_verified_response
from src.qa.text_qa import (
    answer_text_question,
    ask_text_model,
    run_calculation_qa,
    run_extremum_qa,
)
from src.qa.visual_qa import ask_vlm_model


def test_parse_verified_response_handles_string_and_list_ids() -> None:
    evidence = {"E1": {"source": "doc", "page": 14}}
    assert parse_verified_response('{"answer": "41%", "evidence_id": "E1"}', evidence) == {
        "status": "answered",
        "answer": "41%",
        "citations": [{"source": "doc", "page": 14}],
    }
    assert parse_verified_response(
        '{"answer": "41%", "evidence_ids": ["E1", "E1"]}', evidence
    ) == {
        "status": "answered",
        "answer": "41%",
        "citations": [{"source": "doc", "page": 14}],
    }
    assert parse_verified_response('{"answer": "41%", "evidence_id": "E2"}', evidence) == {
        "status": "invalid_citation"
    }
    assert parse_verified_response('{"answer": "41%", "evidence_ids": []}', evidence) == {
        "status": "invalid_citation"
    }
    assert parse_verified_response('{"answer": "NOT_COVERED", "evidence_id": ""}', evidence) == {
        "status": "NOT_COVERED"
    }


def test_parse_verified_response_preserves_requested_items_and_rejects_bad_item_id() -> None:
    evidence = {
        "E1": {"source": "docA", "page": 1},
        "E2": {"source": "docA", "page": 2},
    }
    reply = json.dumps(
        {
            "requested_items": [
                {"item": "Accounting standard", "value": "IFRS", "evidence_id": "E1"},
                {"item": "Ticker", "value": "ACME", "evidence_id": "E2"},
            ],
            "answer": "Prepared under IFRS.",
            "evidence_ids": ["E1"],
        }
    )
    res = parse_verified_response(reply, evidence)
    assert res["status"] == "answered"
    assert "IFRS" in res["answer"]
    assert "Ticker: ACME" in res["answer"]
    assert res["citations"] == [
        {"source": "docA", "page": 1},
        {"source": "docA", "page": 2},
    ]
    assert len(res["requested_items"]) == 2

    bad_item_reply = json.dumps(
        {
            "requested_items": [{"item": "Ticker", "value": "ACME", "evidence_id": "E9"}],
            "answer": "ACME",
            "evidence_ids": ["E1"],
        }
    )
    assert parse_verified_response(bad_item_reply, evidence) == {"status": "invalid_citation"}


def test_safe_eval_arithmetic_valid_and_blocked() -> None:
    vars_map = {"services_2024": 96169.0, "total_2024": 391035.0, "services_2023": 85200.0}
    share = safe_eval_arithmetic("(services_2024 / total_2024) * 100", vars_map)
    growth = safe_eval_arithmetic("((services_2024 - services_2023) / services_2023) * 100", vars_map)
    assert share == pytest.approx(24.59345, abs=1e-4)
    assert growth == pytest.approx(12.87441, abs=1e-4)
    assert safe_eval_arithmetic("-services_2023 + 1000", vars_map) == pytest.approx(-84200.0)

    for bad_expr in (
        "__import__('os').system('echo hi')",
        "abs(-5)",
        "unknown_var + 1",
        "services_2024 / 0",
        "services_2024 ** 2",
        "",
    ):
        with pytest.raises(ValueError):
            safe_eval_arithmetic(bad_expr, vars_map)


def test_mocked_text_and_vlm_qa_validate_citations_and_not_covered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ollama,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 500_000_000,
            "message": {
                "content": json.dumps({"answer": "$93,736 million", "evidence_ids": ["E1"]})
            },
        },
    )
    text_res = ask_text_model(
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
        ollama,
        "post_ollama_chat",
        lambda payload: {
            "eval_duration": 400_000_000,
            "message": {"content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": []})},
        },
    )
    vlm_res = ask_vlm_model(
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
        ollama,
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
    tag, res = answer_text_question(
        "Calculate Services net sales percentage and YoY growth.", evidence_pages
    )
    assert tag == "CALC"
    assert res["status"] == "answered"
    assert res["used_calculator"] is True
    assert "24.59%" in res["answer"]
    assert "10,969 million USD" in res["answer"]
    assert "12.87%" in res["answer"]
    assert res["citations"] == [{"source": "apple", "page": 1}]

    monkeypatch.setattr(
        ollama,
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
    oos_res = run_calculation_qa("Calculate FY2025 Services growth.", evidence_pages)
    assert oos_res["status"] == "NOT_COVERED"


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
        ollama,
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
    res = run_calculation_qa("Calculate expense split.", evidence_pages)
    assert res["status"] == "answered"
    assert "98.13%" in res["answer"]
    assert "1.87%" in res["answer"]


def test_extremum_comparator_selects_max_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        ollama,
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
    tag, res = answer_text_question(
        "Which fiscal year had the highest Net Position Available for Benefits?",
        evidence_pages,
    )
    assert tag == "EXTR"
    assert res["status"] == "answered"
    assert res["used_extremum_comparator"] is True
    assert "2021" in res["answer"]
    assert "$1,038,684,146" in res["answer"]
    assert res["citations"] == [{"source": "elpaso", "page": 133}]

    # Fallback when fewer than 2 records are extracted
    responses = iter(
        [
            {
                "eval_duration": 100_000_000,
                "message": {
                    "content": json.dumps(
                        {
                            "not_covered": False,
                            "metric": "x",
                            "unit": "$",
                            "direction": "max",
                            "records": [{"label": "2024", "value": 1}],
                            "evidence_ids": ["E1"],
                        }
                    )
                },
            },
            {
                "eval_duration": 100_000_000,
                "message": {"content": json.dumps({"answer": "fallback ok", "evidence_ids": ["E1"]})},
            },
        ]
    )
    monkeypatch.setattr(ollama, "post_ollama_chat", lambda payload: next(responses))
    fb = run_extremum_qa("Which year was highest?", evidence_pages)
    assert fb["status"] == "answered"
    assert fb["answer"] == "fallback ok"
