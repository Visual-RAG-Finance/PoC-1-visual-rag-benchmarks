"""CPU-only unit tests for E3 native Docling vs. current extraction comparator."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.finance import docling_compare as e3


def test_parse_markdown_tables_and_compare_page_texts() -> None:
    scrambled_pymupdf = (
        "Statement of Operations\n"
        "2024\n"
        "2023\n"
        "US$'000\n"
        "3,820,000\n"
        "(565)\n"
        "1,200,000\n"
    )
    clean_docling = (
        "# Consolidated Statements of Operations (in US$'000)\n\n"
        "| Line Item | 2024 | 2023 |\n"
        "| --- | ---: | ---: |\n"
        "| Total revenues | 3,820,000 | 2,450,000 |\n"
        "| Net loss | (565) | (880) |\n"
        "| Cash | 1,200,000 | 1,000,000 |\n"
    )
    tables = e3.parse_markdown_tables(clean_docling)
    assert len(tables) == 1
    assert tables[0]["headers"] == ["Line Item", "2024", "2023"]
    assert tables[0]["row_alignment_ratio"] == 1.0

    comparison = e3.compare_page_texts(
        source="beigene",
        page=6,
        current_text=scrambled_pymupdf,
        docling_markdown=clean_docling,
        current_seconds=0.01,
        docling_seconds=1.25,
        evidence_id="E1",
    )
    assert comparison["status"] == "compared"
    assert comparison["current_metrics"]["orphan_numeric_lines"] == 3
    assert comparison["docling_metrics"]["orphan_numeric_lines"] == 0
    assert comparison["docling_metrics"]["structured_numeric_rows"] == 3
    assert comparison["row_alignment_comparison"]["docling_mean_row_alignment_ratio"] == 1.0
    assert comparison["header_comparison"]["currencies_detected"]["shared"] == ["USD"]
    assert comparison["header_comparison"]["scales_detected"]["shared"] == ["thousands"]
    assert comparison["numeric_comparison"]["only_in_docling"] == ["-880", "1000000", "2450000"]


def test_extract_current_page_and_docling_page_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pymupdf

    pdf_path = tmp_path / "sample.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((36, 36), "2024 Annual Report in millions USD\nRevenue 100 200")
        pdf.save(pdf_path)

    cur = e3.extract_current_page(pdf_path, 1)
    assert cur["route"] == "text"
    assert "Revenue" in cur["text"]

    # Mock Docling converter and verify TableFormer ACCURATE, CPU, do_ocr=False, artifacts_path.
    monkeypatch.setattr(e3, "find_spec", lambda name: object())
    monkeypatch.setattr(e3, "version", lambda name: "2.156.0-test")
    captured_calls: list[tuple[Path, tuple[int, int]]] = []

    class FakeConverter:
        def __init__(self, *, format_options: dict) -> None:
            opts = format_options["pdf"].pipeline_options
            assert opts.do_table_structure is True
            assert opts.do_ocr is False
            assert opts.table_structure_options.mode == "accurate"
            assert opts.accelerator_options.device == "cpu"
            assert opts.artifacts_path == (tmp_path / "models").resolve()

        def convert(self, source: Path, *, page_range: tuple[int, int]) -> SimpleNamespace:
            captured_calls.append((source, page_range))
            return SimpleNamespace(
                status="success",
                document=SimpleNamespace(
                    export_to_markdown=lambda: "| Item | 2024 |\n| --- | ---: |\n| Revenue | 100 |"
                ),
            )

    docling_modules = {
        "accelerator_options": {
            "AcceleratorDevice": SimpleNamespace(CPU="cpu"),
            "AcceleratorOptions": lambda **kwargs: SimpleNamespace(**kwargs),
        },
        "base_models": {
            "ConversionStatus": SimpleNamespace(SUCCESS="success"),
            "InputFormat": SimpleNamespace(PDF="pdf"),
        },
        "pipeline_options": {
            "PdfPipelineOptions": lambda **kwargs: SimpleNamespace(
                table_structure_options=SimpleNamespace(), **kwargs
            ),
            "TableFormerMode": SimpleNamespace(ACCURATE="accurate"),
        },
    }
    for name, attrs in docling_modules.items():
        monkeypatch.setitem(sys.modules, f"docling.datamodel.{name}", SimpleNamespace(**attrs))
    monkeypatch.setitem(
        sys.modules,
        "docling.document_converter",
        SimpleNamespace(DocumentConverter=FakeConverter, PdfFormatOption=lambda **k: SimpleNamespace(**k)),
    )

    doc = e3.extract_docling_page(pdf_path, 1, artifacts_path=tmp_path / "models")
    assert captured_calls == [(pdf_path, (1, 1))]
    assert doc["tableformer_mode"] == "accurate"
    assert doc["device"] == "cpu"
    assert "| Revenue | 100 |" in doc["text"]


def test_missing_docling_reports_clear_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(e3, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="Docling is missing"):
        e3.build_docling_converter(artifacts_path=tmp_path)


def test_manifest_checksum_and_cli_outputs_with_disabled_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(b"fake pdf bytes")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {
                        "id": "doc-1",
                        "file": "doc.pdf",
                        "sha256": hashlib.sha256(b"different").hexdigest(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="checksum mismatch"):
        e3.compare_manifest_pages(manifest_path, tmp_path, [("doc-1", 1)], enabled=True)

    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "docling_compare",
            "--manifest",
            str(manifest_path),
            "--input-dir",
            str(tmp_path),
            "--pages",
            "doc-1:1",
            "--output-dir",
            str(out_dir),
            "--disabled",
        ],
    )
    e3.main()
    report = json.loads((out_dir / "comparison.json").read_text(encoding="utf-8"))
    md = (out_dir / "comparison.md").read_text(encoding="utf-8")
    assert report["enabled"] is False
    assert report["status"] == "disabled"
    assert "disabled" in md
