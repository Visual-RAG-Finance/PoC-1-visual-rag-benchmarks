"""CPU-only unit tests for src.evaluation.ingestion_fidelity."""

from __future__ import annotations

import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

from src.evaluation import ingestion_fidelity as infid


def test_check_fact_preserved_enforces_negative_signs() -> None:
    text = "Operating cash flow $410,696; Capex $(99,406); Margin 10.0%; YoY (7)%"
    assert infid.check_fact_preserved(
        text, {"label": "OCF", "value": "410,696", "kind": "number", "negative": False}
    )["preserved"]
    assert infid.check_fact_preserved(
        text, {"label": "Capex", "value": "99,406", "kind": "number", "negative": True}
    )["preserved"]
    assert infid.check_fact_preserved(
        text, {"label": "YoY", "value": "7", "kind": "number", "negative": True}
    )["preserved"]

    bare_text = "Capex 99,406 without parentheses"
    res = infid.check_fact_preserved(
        bare_text, {"label": "Capex", "value": "99,406", "kind": "number", "negative": True}
    )
    assert res["preserved"] is False
    assert res["sign_error"] is True


def test_evaluate_table_alignment_detects_note_column_trap_and_validates_markdown() -> None:
    flat = "CONSOLIDATED STATEMENTS\n2024  2023\nForeign currency translation  19  (47,565)  (25,464)"
    docling_md = (
        "| Line Item | Note | 2024 | 2023 |\n"
        "| --- | --- | --- | --- |\n"
        "| Foreign currency translation | 19 | (47,565) | (25,464) |"
    )
    cells = [
        {
            "row_contains": "Foreign currency translation",
            "col_header": "2024",
            "value": "(47,565)",
            "has_note_col_trap": True,
        }
    ]
    res = infid.evaluate_table_alignment(None, flat, cells, docling_md=docling_md)
    assert res["applicable"] is True
    assert res["flat_text_hits"] == 1
    assert res["note_traps_flagged"] == 1
    assert res["docling_hits"] == 1


def test_evaluate_page_classification_and_routing() -> None:
    clean_scan_row = {
        "route": "image",
        "rotation": 0,
        "ocr_quality": 0.92,
        "word_count": 120,
        "image_count": 1,
        "img_area_ratio": 0.95,
    }
    probe = {
        "question": "What were Total Assets on the Statement of Financial Position?",
        "expected_page_type": "image",
        "expected_rotation": 0,
        "expected_route": "text",
    }
    cls = infid.evaluate_page_classification_and_routing(clean_scan_row, probe)
    assert cls["page_type_match"] is True
    assert cls["rotation_match"] is True
    assert cls["route_match"] is True


def test_visual_crop_integrity_and_contact_sheet_generation(tmp_path: Path) -> None:
    crop_path = tmp_path / "chart_crop.png"
    img = Image.new("RGB", (800, 500), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((60, 60, 740, 440), fill=(20, 90, 180))
    img.save(crop_path, format="PNG")

    integrity = infid.evaluate_visual_crop_integrity(crop_path, "landscape")
    assert integrity["exists"] is True
    assert integrity["within_max_dim"] is True
    assert integrity["orientation_ok"] is True
    assert integrity["padding_intact"] is True
    assert integrity["passed"] is True

    sheet_path = infid.build_crop_contact_sheet(
        [{"probe_id": "P_SYNTH", "linked_question_id": "S01", "crop_path": str(crop_path), **integrity}],
        tmp_path / "contact_sheet.png",
    )
    assert sheet_path.is_file()


def test_build_attribution_matrix_separates_ingestion_vs_model_vs_retrieval(tmp_path: Path) -> None:
    responses = tmp_path / "responses.jsonl"
    records = [
        {"id": "S01", "candidates": [{"page_id": "docA::p1"}], "routed_result": {"status": "answered"}},
        {"id": "S02", "candidates": [{"page_id": "docA::p2"}], "routed_result": {"status": "NOT_COVERED"}},
        {"id": "S03", "candidates": [{"page_id": "docA::p9"}], "routed_result": {"status": "NOT_COVERED"}},
        {"id": "S04", "candidates": [{"page_id": "docA::p4"}], "routed_result": {"status": "NOT_COVERED"}},
    ]
    responses.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    probes = [
        {
            "probe_id": "P1", "linked_question_id": "S01", "doc_id": "docA", "page": 1,
            "facts_total": 2, "facts_preserved": 2, "sign_errors": 0,
            "table": {"applicable": False, "cell_count": 0, "pymupdf_tables_hits": 0},
            "classification": {"route_match": True},
        },
        {
            "probe_id": "P2", "linked_question_id": "S02", "doc_id": "docA", "page": 2,
            "facts_total": 2, "facts_preserved": 2, "sign_errors": 0,
            "table": {"applicable": False, "cell_count": 0, "pymupdf_tables_hits": 0},
            "classification": {"route_match": True},
        },
        {
            "probe_id": "P3", "linked_question_id": "S03", "doc_id": "docA", "page": 3,
            "facts_total": 2, "facts_preserved": 2, "sign_errors": 0,
            "table": {"applicable": False, "cell_count": 0, "pymupdf_tables_hits": 0},
            "classification": {"route_match": True},
        },
        {
            "probe_id": "P4", "linked_question_id": "S04", "doc_id": "docA", "page": 4,
            "facts_total": 2, "facts_preserved": 1, "sign_errors": 1,
            "table": {"applicable": False, "cell_count": 0, "pymupdf_tables_hits": 0},
            "classification": {"route_match": True},
        },
    ]
    attr = infid.build_attribution_matrix(probes, responses)
    assert attr["counts"] == {
        "end_to_end_answered": 1,
        "model_limit_4b_3b": 1,
        "retrieval_rank_gap": 1,
        "ingestion_table_or_ocr_gap": 1,
    }


def test_evaluate_acceptance_gates_pass_conditional_and_fail() -> None:
    base_summary = {
        "digital_facts": {"preservation_rate": 1.0, "sign_errors": 0},
        "scanned_ocr": {"preservation_rate": 0.90, "clean_scan_rate": 1.0},
        "table_alignment": {"pymupdf_tables_rate": 0.95, "flat_text_rate": 1.0},
        "classification": {
            "page_type_accuracy": 1.0,
            "rotation_accuracy": 1.0,
            "route_accuracy": 0.96,
            "pure_chart_visual_rate": 1.0,
        },
        "visual_crops": {"integrity_rate": 1.0},
        "index_meta": {"index_seconds": 65.0, "index_disk_bytes": 2_400_000},
    }
    assert infid.evaluate_acceptance_gates(base_summary)["overall_verdict"] == "PASS"

    cond_summary = json.loads(json.dumps(base_summary))
    cond_summary["table_alignment"]["pymupdf_tables_rate"] = 0.75
    assert infid.evaluate_acceptance_gates(cond_summary)["overall_verdict"] == "CONDITIONAL PASS"

    docling_pass = json.loads(json.dumps(base_summary))
    docling_pass["table_alignment"]["pymupdf_tables_rate"] = 0.368
    docling_pass["table_alignment"]["docling_rate"] = 0.947
    assert infid.evaluate_acceptance_gates(docling_pass)["overall_verdict"] == "PASS"

    fail_summary = json.loads(json.dumps(base_summary))
    fail_summary["digital_facts"]["sign_errors"] = 1
    assert infid.evaluate_acceptance_gates(fail_summary)["overall_verdict"] == "FAIL"


def test_no_benchmark_leakage_in_ingestion_fidelity_source() -> None:
    """Guardrail: ingestion_fidelity.py must have zero benchmark literals or LLM/Ollama imports."""
    source = Path(infid.__file__).resolve().read_text(encoding="utf-8")
    for forbidden in (
        "Apple", "BeiGene", "El Paso", "MSCI", "MSC Industrial", "Rwanda", "MDF",
        "src.qa", "ollama", "OLLAMA", "99,406", "96,169", "133,130,134",
    ):
        assert forbidden not in source, f"Forbidden token in ingestion_fidelity.py: {forbidden!r}"
    assert not re.search(r"\bQ(?:0[1-9]|1\d|2[0-4])\b", source)
