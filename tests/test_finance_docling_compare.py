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


def _make_scanned_pdf(pdf_path: Path) -> None:
    import pymupdf

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), 0)
    pix.clear_with(255)
    png_bytes = pix.tobytes("png")
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=200, height=200)
        page.insert_image(pymupdf.Rect(10, 10, 190, 190), stream=png_bytes)
        pdf.save(pdf_path)


def test_extract_current_page_ocr_parity_available_missing_and_invalid_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pymupdf

    scanned_pdf = tmp_path / "scanned.pdf"
    _make_scanned_pdf(scanned_pdf)

    # 1. Missing tessdata completely blocks OCR instead of silently returning empty text as route=image.
    with pytest.raises(RuntimeError, match="OCR blocked"):
        e3.extract_current_page(scanned_pdf, 1, tessdata=None)

    missing_dir = tmp_path / "missing_tessdata"
    with pytest.raises(RuntimeError, match="OCR blocked"):
        e3.extract_current_page(scanned_pdf, 1, tessdata=missing_dir)

    empty_dir = tmp_path / "empty_tessdata"
    empty_dir.mkdir()
    with pytest.raises(RuntimeError, match="OCR blocked"):
        e3.extract_current_page(scanned_pdf, 1, tessdata=empty_dir)

    # 2. Invalid/corrupted or checksum-mismatched tessdata blocks comparison.
    tess_dir = tmp_path / "tessdata"
    tess_dir.mkdir()
    _add_tsv_config(tess_dir)
    trained = tess_dir / "eng.traineddata"
    trained.write_bytes(b"")
    with pytest.raises(RuntimeError, match="OCR blocked"):
        e3.extract_current_page(scanned_pdf, 1, tessdata=tess_dir, expected_ocr_sha256=None)

    trained.write_bytes(b"valid-test-traineddata-bytes")
    trained_sha = hashlib.sha256(trained.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="checksum"):
        e3.extract_current_page(scanned_pdf, 1, tessdata=tess_dir)

    file_not_dir = tmp_path / "not_a_dir"
    file_not_dir.write_text("x", encoding="utf-8")
    with pytest.raises(RuntimeError, match="OCR blocked"):
        e3.extract_current_page(scanned_pdf, 1, tessdata=file_not_dir)

    # 3. Available valid OCR resource runs with exact baseline settings (eng, dpi=180, full=True).
    ocr_calls: list[dict[str, object]] = []
    real_open = pymupdf.open

    class FakePage:
        def __init__(self, real_page: object) -> None:
            self._real_page = real_page

        def get_images(self) -> list[object]:
            return self._real_page.get_images()

        def get_textpage_ocr(self, **kwargs: object) -> str:
            ocr_calls.append(dict(kwargs))
            return "fake-ocr-layer"

        def get_text(self, mode: str, *, textpage: object = None, sort: bool = False) -> str:
            if textpage == "fake-ocr-layer":
                return "2024 Revenue USD 10 million"
            return self._real_page.get_text(mode, sort=sort)

    class FakeDoc:
        def __init__(self, path: Path) -> None:
            self._doc = real_open(path)

        def __enter__(self) -> FakeDoc:
            return self

        def __exit__(self, *args: object) -> None:
            self._doc.close()

        def __getitem__(self, idx: int) -> FakePage:
            return FakePage(self._doc[idx])

    monkeypatch.setattr(pymupdf, "open", lambda path: FakeDoc(Path(path)))
    cur = e3.extract_current_page(
        scanned_pdf,
        1,
        input_dir=tmp_path,
        expected_ocr_sha256=trained_sha,
    )
    assert ocr_calls == [
        {
            "language": "eng",
            "dpi": 180,
            "full": True,
            "tessdata": str(tess_dir.resolve()),
        }
    ]
    assert cur["route"] == "image"
    assert cur["ocr_triggered"] is True
    assert cur["ocr_ran"] is True
    assert cur["ocr_traineddata_sha256"] == trained_sha
    assert "2024 Revenue USD 10 million" in cur["text"]

    # 4. Runtime OCR engine failure blocks comparison explicitly.
    class BrokenPage(FakePage):
        def get_textpage_ocr(self, **kwargs: object) -> str:
            raise RuntimeError("corrupt tessdata engine error")

    class BrokenDoc(FakeDoc):
        def __getitem__(self, idx: int) -> BrokenPage:
            return BrokenPage(self._doc[idx])

    monkeypatch.setattr(pymupdf, "open", lambda path: BrokenDoc(Path(path)))
    with pytest.raises(RuntimeError, match="OCR execution failed"):
        e3.extract_current_page(
            scanned_pdf,
            1,
            tessdata=tess_dir,
            expected_ocr_sha256=trained_sha,
        )


def test_digital_page_records_ocr_did_not_run(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "digital.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        words = " ".join(f"word{i}" for i in range(40))
        page.insert_text((36, 36), f"2024 Financial Statements USD millions\n{words}")
        pdf.save(pdf_path)

    cur = e3.extract_current_page(pdf_path, 1)
    assert cur["route"] == "text"
    assert cur["ocr_triggered"] is False
    assert cur["ocr_ran"] is False
    assert cur["ocr_traineddata_sha256"] is None


def test_compare_manifest_pages_blocks_missing_ocr_and_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdfs_dir = tmp_path / "pdfs"
    pdfs_dir.mkdir()
    scanned_pdf = pdfs_dir / "scan.pdf"
    _make_scanned_pdf(scanned_pdf)
    pdf_sha = hashlib.sha256(scanned_pdf.read_bytes()).hexdigest()

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {"id": "scan-doc", "file": "pdfs/scan.pdf", "sha256": pdf_sha},
                    {"id": "escape-doc", "file": "../outside.pdf", "sha256": pdf_sha},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="outside"):
        e3.compare_manifest_pages(manifest_path, tmp_path, [("escape-doc", 1)])

    monkeypatch.setattr(e3, "build_docling_converter", lambda artifacts_path=None: (object(), "2.156.0"))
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
            "scan-doc:1",
            "--output-dir",
            str(out_dir),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        e3.main()
    assert exc_info.value.code == 1


def test_financial_table_alignment_detects_swapped_values_and_displaced_columns() -> None:
    current_text = "Revenue 10\nCost 20"
    correct_md = "| Item | Amount |\n| --- | ---: |\n| Revenue | 10 |\n| Cost | 20 |"
    swapped_md = "| Item | Amount |\n| --- | ---: |\n| Revenue | 20 |\n| Cost | 10 |"

    aligned = e3.compare_page_texts("doc", 1, current_text, correct_md)
    assert aligned["semantic_table_alignment"]["status"] == "aligned"
    assert aligned["semantic_table_alignment"]["semantic_alignment_ratio"] == 1.0
    assert aligned["semantic_table_alignment"]["swapped_values"] == []
    assert aligned["semantic_table_alignment"]["displaced_columns"] == []

    swapped = e3.compare_page_texts("doc", 1, current_text, swapped_md)
    sem_swap = swapped["semantic_table_alignment"]
    assert sem_swap["status"] == "misaligned"
    assert sem_swap["semantic_alignment_ratio"] == 0.0
    assert len(sem_swap["swapped_values"]) >= 1
    # Plain text swapped check also caught
    swapped_plain = e3.compare_page_texts("doc", 1, "Revenue 10\nCost 20", "Revenue 20\nCost 10")
    assert swapped_plain["semantic_table_alignment"]["status"] == "misaligned"
    assert len(swapped_plain["semantic_table_alignment"]["swapped_values"]) >= 1

    # Displaced columns: Markdown table has perfect 1.0 structural pipe ratio, but values shifted right.
    multi_col_current = "Line Item   2024   2023\nRevenue   10   20\nCost   5   8"
    shifted_md = (
        "| Line Item | 2024 | 2023 | 2022 |\n"
        "| --- | ---: | ---: | ---: |\n"
        "| Revenue | | 10 | 20 |\n"
        "| Cost | | 5 | 8 |\n"
    )
    displaced = e3.compare_page_texts("doc", 2, multi_col_current, shifted_md)
    assert displaced["structural_consistency"]["docling_mean_row_alignment_ratio"] == 1.0
    sem_disp = displaced["semantic_table_alignment"]
    assert sem_disp["status"] == "misaligned"
    assert sem_disp["semantic_alignment_ratio"] == 0.0
    assert len(sem_disp["displaced_columns"]) >= 2


def test_financial_table_alignment_reports_unassessable_explicitly() -> None:
    scrambled_current = "Statement of Operations\n2024\n2023\n3,820,000\n(565)"
    clean_docling = (
        "| Line Item | 2024 | 2023 |\n"
        "| --- | ---: | ---: |\n"
        "| Total revenues | 3,820,000 | 2,450,000 |\n"
    )
    unassessable = e3.compare_page_texts("doc", 6, scrambled_current, clean_docling)
    sem = unassessable["semantic_table_alignment"]
    assert sem["status"] == "unassessable"
    assert sem["semantic_alignment_ratio"] is None
    assert sem["unassessable_reason"] == "current_lacks_row_value_relations"

    disjoint = e3.compare_page_texts(
        "doc",
        7,
        "Assets 100\nLiabilities 40",
        "| Line Item | Amount |\n| --- | ---: |\n| Revenue | 100 |\n| Cost | 40 |",
    )
    assert disjoint["semantic_table_alignment"]["status"] == "unassessable"
    assert disjoint["semantic_table_alignment"]["unassessable_reason"] == "no_shared_row_labels"

    duplicate_rows = e3.compare_page_texts(
        "doc",
        8,
        "Revenue 10\nRevenue 20",
        "| Line Item | Amount |\n| --- | ---: |\n| Revenue | 10 |\n| Revenue | 20 |",
    )
    assert duplicate_rows["semantic_table_alignment"]["status"] == "unassessable"
    assert duplicate_rows["semantic_table_alignment"]["unassessable_reason"] == "ambiguous_duplicate_row_labels"


def test_financial_table_alignment_identical_complete_tables() -> None:
    single_col = e3.compare_table_alignment(
        "Revenue 10\nCost 20",
        "| Item | USD |\n| --- | --- |\n| Revenue | 10 |\n| Cost | 20 |",
    )
    assert single_col["status"] == "aligned"
    assert single_col["semantic_alignment_ratio"] == 1.0
    assert single_col["row_coverage_ratio"] == 1.0
    assert single_col["column_coverage_ratio"] == 1.0
    assert single_col["rows_only_in_current"] == []
    assert single_col["rows_only_in_docling"] == []
    assert single_col["columns_only_in_current"] == []
    assert single_col["columns_only_in_docling"] == []
    assert single_col["values_only_in_current"] == []
    assert single_col["values_only_in_docling"] == []
    assert single_col["completeness"]["is_complete"] is True
    assert single_col["completeness"]["cell_coverage_ratio"] == 1.0
    assert single_col["completeness"]["end_to_end_exact_ratio"] == 1.0

    multi_col = e3.compare_table_alignment(
        "Line Item   2024   2023\nRevenue   10   20\nCost   5   8",
        "| Line Item | 2024 | 2023 |\n| --- | ---: | ---: |\n| Revenue | 10 | 20 |\n| Cost | 5 | 8 |",
    )
    assert multi_col["status"] == "aligned"
    assert multi_col["semantic_alignment_ratio"] == 1.0
    assert multi_col["row_coverage_ratio"] == 1.0
    assert multi_col["column_coverage_ratio"] == 1.0
    assert multi_col["completeness"]["is_complete"] is True
    assert multi_col["completeness"]["cell_coverage_ratio"] == 1.0
    assert multi_col["completeness"]["end_to_end_exact_ratio"] == 1.0


def test_financial_table_alignment_missing_and_additional_rows() -> None:
    # Exact reproduction: missing financial row ("cost") in Docling.
    missing_in_docling = e3.compare_table_alignment(
        "Revenue 10\nCost 20",
        "| Item | USD |\n| --- | --- |\n| Revenue | 10 |",
    )
    assert missing_in_docling["status"] == "partially_aligned"
    assert missing_in_docling["compared_rows"] == 1
    assert missing_in_docling["compared_cells"] == 1
    assert missing_in_docling["exact_cell_matches"] == 1
    assert missing_in_docling["semantic_alignment_ratio"] == 1.0
    assert missing_in_docling["shared_row_labels"] == ["revenue"]
    assert missing_in_docling["rows_only_in_current"] == ["cost"]
    assert missing_in_docling["rows_only_in_docling"] == []
    assert missing_in_docling["row_coverage_ratio"] == 0.5
    assert missing_in_docling["completeness"]["is_complete"] is False
    assert missing_in_docling["completeness"]["cell_coverage_ratio"] == 0.5
    assert missing_in_docling["completeness"]["end_to_end_exact_ratio"] == 0.5
    assert missing_in_docling["current_relation_count"] == 2
    assert missing_in_docling["docling_relation_count"] == 1

    # Symmetric case: additional financial row ("cost") in Docling.
    extra_in_docling = e3.compare_table_alignment(
        "Revenue 10",
        "| Item | USD |\n| --- | --- |\n| Revenue | 10 |\n| Cost | 20 |",
    )
    assert extra_in_docling["status"] == "partially_aligned"
    assert extra_in_docling["semantic_alignment_ratio"] == 1.0
    assert extra_in_docling["shared_row_labels"] == ["revenue"]
    assert extra_in_docling["rows_only_in_current"] == []
    assert extra_in_docling["rows_only_in_docling"] == ["cost"]
    assert extra_in_docling["row_coverage_ratio"] == 0.5
    assert extra_in_docling["completeness"]["is_complete"] is False
    assert extra_in_docling["completeness"]["cell_coverage_ratio"] == 0.5
    assert extra_in_docling["completeness"]["end_to_end_exact_ratio"] == 0.5


def test_financial_table_alignment_missing_values_and_missing_columns() -> None:
    # Missing value in Docling (empty cell for Cost / 2023).
    missing_val_doc = e3.compare_table_alignment(
        "Line Item   2024   2023\nRevenue   10   20\nCost   5   8",
        "| Line Item | 2024 | 2023 |\n| --- | ---: | ---: |\n| Revenue | 10 | 20 |\n| Cost | 5 | |",
    )
    assert missing_val_doc["status"] == "partially_aligned"
    assert missing_val_doc["compared_cells"] == 3
    assert missing_val_doc["exact_cell_matches"] == 3
    assert missing_val_doc["semantic_alignment_ratio"] == 1.0
    assert missing_val_doc["row_coverage_ratio"] == 1.0
    assert missing_val_doc["column_coverage_ratio"] == 1.0
    assert missing_val_doc["completeness"]["is_complete"] is False
    assert missing_val_doc["completeness"]["cell_coverage_ratio"] == 0.75
    assert missing_val_doc["values_only_in_docling"] == []
    assert any(
        item["row_label"] == "cost" and item["column"] == "2023" and item["value"] == "8"
        for item in missing_val_doc["values_only_in_current"]
    )

    # Reverse direction: missing value in Current (Markdown current missing Cost / 2023).
    missing_val_cur = e3.compare_table_alignment(
        "| Line Item | 2024 | 2023 |\n| --- | ---: | ---: |\n| Revenue | 10 | 20 |\n| Cost | 5 | |",
        "| Line Item | 2024 | 2023 |\n| --- | ---: | ---: |\n| Revenue | 10 | 20 |\n| Cost | 5 | 8 |",
    )
    assert missing_val_cur["status"] == "partially_aligned"
    assert missing_val_cur["semantic_alignment_ratio"] == 1.0
    assert missing_val_cur["values_only_in_current"] == []
    assert any(
        item["row_label"] == "cost" and item["column"] == "2023" and item["value"] == "8"
        for item in missing_val_cur["values_only_in_docling"]
    )

    # Missing column in Docling (2023 omitted).
    missing_col_doc = e3.compare_table_alignment(
        "Line Item   2024   2023\nRevenue   10   20\nCost   5   8",
        "| Line Item | 2024 |\n| --- | ---: |\n| Revenue | 10 |\n| Cost | 5 |",
    )
    assert missing_col_doc["status"] == "partially_aligned"
    assert missing_col_doc["semantic_alignment_ratio"] == 1.0
    assert missing_col_doc["compared_cells"] == 2
    assert missing_col_doc["shared_columns"] == ["2024"]
    assert missing_col_doc["columns_only_in_current"] == ["2023"]
    assert missing_col_doc["columns_only_in_docling"] == []
    assert missing_col_doc["column_coverage_ratio"] == 0.5
    assert missing_col_doc["completeness"]["is_complete"] is False
    assert missing_col_doc["completeness"]["cell_coverage_ratio"] == 0.5
    assert len(missing_col_doc["values_only_in_current"]) == 2

    # Additional column in Docling (2023 only in Docling).
    extra_col_doc = e3.compare_table_alignment(
        "Line Item   2024\nRevenue   10\nCost   5",
        "| Line Item | 2024 | 2023 |\n| --- | ---: | ---: |\n| Revenue | 10 | 20 |\n| Cost | 5 | 8 |",
    )
    assert extra_col_doc["status"] == "partially_aligned"
    assert extra_col_doc["semantic_alignment_ratio"] == 1.0
    assert extra_col_doc["shared_columns"] == ["2024"]
    assert extra_col_doc["columns_only_in_current"] == []
    assert extra_col_doc["columns_only_in_docling"] == ["2023"]
    assert extra_col_doc["column_coverage_ratio"] == 0.5
    assert len(extra_col_doc["values_only_in_docling"]) == 2


def test_financial_table_alignment_no_shared_rows_populates_coverage_and_markdown_report() -> None:
    disjoint = e3.compare_table_alignment(
        "Assets 100\nLiabilities 40",
        "| Line Item | Amount |\n| --- | ---: |\n| Revenue | 100 |\n| Cost | 40 |",
    )
    assert disjoint["status"] == "unassessable"
    assert disjoint["unassessable_reason"] == "no_shared_row_labels"
    assert disjoint["rows_only_in_current"] == ["assets", "liabilities"]
    assert disjoint["rows_only_in_docling"] == ["revenue", "cost"]
    assert disjoint["row_coverage_ratio"] == 0.0

    comp = e3.compare_page_texts(
        "doc",
        1,
        "Revenue 10\nCost 20",
        "| Item | USD |\n| --- | --- |\n| Revenue | 10 |",
        current_route="text",
        current_ocr_triggered=False,
        current_ocr_ran=False,
    )
    md = e3.render_comparison_markdown(
        {
            "enabled": True,
            "docling_version": "2.156.0",
            "tableformer_mode": "accurate",
            "device": "cpu",
            "do_ocr": False,
            "page_count": 1,
            "pages": [comp],
        }
    )
    assert "partially_aligned" in md
    assert "row_coverage=0.5" in md
    assert "['cost']" in md


def test_financial_table_alignment_repeated_values_missing_cell_and_neutral_displaced_keys() -> None:
    repeated_missing = e3.compare_table_alignment(
        "Line Item   2024   2023\nRevenue   10   10",
        "| Line Item | 2024 | 2023 |\n| --- | ---: | ---: |\n| Revenue | 10 | |",
    )
    assert repeated_missing["status"] == "partially_aligned"
    assert repeated_missing["semantic_alignment_ratio"] == 1.0
    assert repeated_missing["displaced_columns"] == []
    assert repeated_missing["values_only_in_docling"] == []
    assert repeated_missing["values_only_in_current"] == [
        {
            "row_label": "revenue",
            "column": "2023",
            "value": "10",
            "reason": "empty_in_docling",
        }
    ]

    displaced = e3.compare_table_alignment(
        "Line Item   2024   2023\nRevenue   10   20",
        "| Line Item | 2024 | 2023 | 2022 |\n| --- | ---: | ---: | ---: |\n| Revenue | | 10 | 20 |",
    )
    assert displaced["status"] == "misaligned"
    assert len(displaced["displaced_columns"]) == 2
    for entry in displaced["displaced_columns"]:
        assert "current_column" in entry
        assert "docling_column" in entry
        assert "expected_column" not in entry
        assert "actual_docling_column" not in entry


def _add_tsv_config(tess_dir: Path) -> None:
    cfg_dir = tess_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "tsv").write_text("tessedit_create_tsv 1\n", encoding="utf-8")


def test_resolve_tesseract_cli_fails_explicitly_on_missing_or_invalid_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tess_dir = tmp_path / "tessdata"
    tess_dir.mkdir()
    _add_tsv_config(tess_dir)
    trained = tess_dir / "eng.traineddata"
    trained.write_bytes(b"valid-test-traineddata-bytes")
    trained_sha = hashlib.sha256(trained.read_bytes()).hexdigest()

    # 1. Missing tesseract CLI binary.
    monkeypatch.setattr(e3.shutil, "which", lambda _cmd: None)
    with pytest.raises(RuntimeError, match="Tesseract CLI"):
        e3.resolve_tesseract_cli(tessdata=tess_dir, expected_ocr_sha256=trained_sha)

    # 2. --version failure.
    fake_bin = tmp_path / "tesseract.exe"
    fake_bin.write_bytes(b"fake")
    monkeypatch.setattr(
        e3.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="broken binary"),
    )
    with pytest.raises(RuntimeError, match="tesseract --version"):
        e3.resolve_tesseract_cli(
            tesseract_cmd=str(fake_bin),
            tessdata=tess_dir,
            expected_ocr_sha256=trained_sha,
        )

    # 3. Missing or checksum-mismatched eng.traineddata.
    monkeypatch.setattr(
        e3.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="tesseract 5.4.0\n" if "--version" in cmd else "List of available languages in \"...\" (1):\neng\n",
            stderr="",
        ),
    )
    with pytest.raises(RuntimeError, match="checksum"):
        e3.resolve_tesseract_cli(
            tesseract_cmd=str(fake_bin),
            tessdata=tess_dir,
            expected_ocr_sha256=e3.OCR_SHA256,
        )

    # 4. --list-langs missing 'eng'.
    monkeypatch.setattr(
        e3.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="tesseract 5.4.0\n" if "--version" in cmd else "List of available languages (1):\nfra\n",
            stderr="",
        ),
    )
    with pytest.raises(RuntimeError, match="eng"):
        e3.resolve_tesseract_cli(
            tesseract_cmd=str(fake_bin),
            tessdata=tess_dir,
            expected_ocr_sha256=trained_sha,
        )


def test_build_docling_tesseract_ocr_converter_configures_ocr_and_restores_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tess_dir = tmp_path / "tessdata"
    tess_dir.mkdir()
    _add_tsv_config(tess_dir)
    trained = tess_dir / "eng.traineddata"
    trained.write_bytes(b"valid-test-traineddata-bytes")
    trained_sha = hashlib.sha256(trained.read_bytes()).hexdigest()
    fake_bin = tmp_path / "tesseract.exe"
    fake_bin.write_bytes(b"fake")

    monkeypatch.setattr(
        e3.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="tesseract 5.4.0\n" if "--version" in cmd else "List of available languages (1):\neng\n",
            stderr="",
        ),
    )
    monkeypatch.setattr(e3, "find_spec", lambda name: object())
    monkeypatch.setattr(e3, "version", lambda name: "2.156.0-test")

    seen_env_during_init: list[str | None] = []
    captured_pipeline_opts: list[Any] = []

    class FakeConverter:
        def __init__(self, *, format_options: dict) -> None:
            opts = format_options["pdf"].pipeline_options
            captured_pipeline_opts.append(opts)

        def initialize_pipeline(self, fmt: Any) -> None:
            seen_env_during_init.append(e3.os.environ.get("TESSDATA_PREFIX"))
            assert fmt == "pdf"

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
            "OcrMode": SimpleNamespace(DEFAULT="default"),
            "PdfPipelineOptions": lambda **kwargs: SimpleNamespace(
                table_structure_options=SimpleNamespace(), **kwargs
            ),
            "TableFormerMode": SimpleNamespace(ACCURATE="accurate"),
            "TesseractCliOcrOptions": lambda **kwargs: SimpleNamespace(**kwargs),
        },
    }
    for name, attrs in docling_modules.items():
        monkeypatch.setitem(sys.modules, f"docling.datamodel.{name}", SimpleNamespace(**attrs))
    monkeypatch.setitem(
        sys.modules,
        "docling.document_converter",
        SimpleNamespace(
            DocumentConverter=FakeConverter, PdfFormatOption=lambda **k: SimpleNamespace(**k)
        ),
    )

    monkeypatch.setenv("TESSDATA_PREFIX", "ORIGINAL_PREFIX")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "model.safetensors").write_bytes(b"mock-docling-weights")
    expected_art_sha = e3.resolve_docling_artifacts_identity(models_dir)["sha256"]

    converter, doc_ver, ocr_info = e3.build_docling_tesseract_ocr_converter(
        artifacts_path=models_dir,
        tessdata=tess_dir,
        expected_ocr_sha256=trained_sha,
        tesseract_cmd=str(fake_bin),
    )
    assert converter is not None
    assert doc_ver == "2.156.0-test"
    assert seen_env_during_init == [str(tess_dir.resolve())]
    assert e3.os.environ.get("TESSDATA_PREFIX") == "ORIGINAL_PREFIX"

    opts = captured_pipeline_opts[0]
    assert opts.do_ocr is True
    assert opts.do_table_structure is True
    assert opts.table_structure_options.mode == "accurate"
    assert opts.accelerator_options.device == "cpu"
    assert opts.artifacts_path == models_dir.resolve()
    assert opts.ocr_options.lang == ["eng"]
    assert opts.ocr_options.tesseract_cmd == str(fake_bin.resolve())
    assert opts.ocr_options.path == str(tess_dir.resolve())
    assert opts.ocr_options.mode == "default"
    assert opts.ocr_options.scale == 3.0
    assert ocr_info["engine"] == "tesseract_cli"
    assert ocr_info["tesseract_version"] == "tesseract 5.4.0"
    assert ocr_info["traineddata_sha256"] == trained_sha
    assert ocr_info["docling_artifacts_sha256"] == expected_art_sha
    assert ocr_info["docling_artifacts"]["fingerprint_kind"] == "sha256_tree_content_v1"

    with pytest.raises(RuntimeError, match="Docling artifacts directory"):
        e3.build_docling_tesseract_ocr_converter(
            artifacts_path=tmp_path / "missing_models",
            tessdata=tess_dir,
            expected_ocr_sha256=trained_sha,
            tesseract_cmd=str(fake_bin),
        )

    # Ensure TESSDATA_PREFIX is still restored when initialize_pipeline raises.
    class FailingInitConverter(FakeConverter):
        def initialize_pipeline(self, fmt: Any) -> None:
            raise RuntimeError("tesseract init boom")

    monkeypatch.setitem(
        sys.modules,
        "docling.document_converter",
        SimpleNamespace(
            DocumentConverter=FailingInitConverter, PdfFormatOption=lambda **k: SimpleNamespace(**k)
        ),
    )
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)
    with pytest.raises(RuntimeError, match="tesseract init boom"):
        e3.build_docling_tesseract_ocr_converter(
            tessdata=tess_dir,
            expected_ocr_sha256=trained_sha,
            tesseract_cmd=str(fake_bin),
        )
    assert "TESSDATA_PREFIX" not in e3.os.environ


def test_build_docling_tesseract_ocr_converter_rejects_missing_docling_or_tesseract_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(e3, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="Docling is missing"):
        e3.build_docling_tesseract_ocr_converter(artifacts_path=tmp_path)

    tess_dir = tmp_path / "tessdata"
    tess_dir.mkdir()
    _add_tsv_config(tess_dir)
    trained = tess_dir / "eng.traineddata"
    trained.write_bytes(b"valid-test-traineddata-bytes")
    trained_sha = hashlib.sha256(trained.read_bytes()).hexdigest()
    fake_bin = tmp_path / "tesseract.exe"
    fake_bin.write_bytes(b"fake")
    monkeypatch.setattr(
        e3.subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(
            returncode=0,
            stdout="tesseract 5.4.0\n" if "--version" in cmd else "List of available languages (1):\neng\n",
            stderr="",
        ),
    )
    monkeypatch.setattr(e3, "find_spec", lambda name: object())
    monkeypatch.setitem(
        sys.modules,
        "docling.datamodel.accelerator_options",
        SimpleNamespace(AcceleratorDevice=SimpleNamespace(CPU="cpu"), AcceleratorOptions=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "docling.datamodel.base_models",
        SimpleNamespace(InputFormat=SimpleNamespace(PDF="pdf")),
    )
    monkeypatch.setitem(
        sys.modules,
        "docling.datamodel.pipeline_options",
        SimpleNamespace(OcrMode=object, PdfPipelineOptions=object, TableFormerMode=object),  # missing TesseractCliOcrOptions
    )
    monkeypatch.setitem(
        sys.modules,
        "docling.document_converter",
        SimpleNamespace(DocumentConverter=object, PdfFormatOption=object),
    )
    with pytest.raises(RuntimeError, match="TesseractCliOcrOptions"):
        e3.build_docling_tesseract_ocr_converter(
            tessdata=tess_dir,
            expected_ocr_sha256=trained_sha,
            tesseract_cmd=str(fake_bin),
        )


def test_extract_docling_tesseract_ocr_page_tracks_ocr_cells_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "docling.datamodel.base_models",
        SimpleNamespace(ConversionStatus=SimpleNamespace(SUCCESS="success", FAILURE="failure")),
    )
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")

    ocr_info = {
        "engine": "tesseract_cli",
        "tesseract_version": "tesseract 5.4.0",
        "lang": ["eng"],
        "mode": "default",
        "scale": 3.0,
        "dpi": 216,
        "traineddata_sha256": "a" * 64,
    }

    class FakeScannedConverter:
        def convert(self, source: Path, *, page_range: tuple[int, int]) -> SimpleNamespace:
            return SimpleNamespace(
                status="success",
                pages=[
                    SimpleNamespace(
                        cells=[
                            SimpleNamespace(from_ocr=True),
                            SimpleNamespace(from_ocr=True),
                            SimpleNamespace(from_ocr=False),
                        ]
                    )
                ],
                document=SimpleNamespace(
                    export_to_markdown=lambda: "| Item | 2024 |\n| --- | ---: |\n| Cash | 125.50 |"
                ),
            )

    scanned = e3.extract_docling_tesseract_ocr_page(
        pdf_path,
        1,
        converter=FakeScannedConverter(),
        docling_version="2.156.0",
        ocr_info=ocr_info,
    )
    assert scanned["extractor"] == "docling_tableformer_accurate_tesseract_ocr"
    assert scanned["do_ocr"] is True
    assert scanned["ocr_engine"] == "tesseract_cli"
    assert scanned["ocr_invoked"] is True
    assert scanned["ocr_cell_count"] == 2
    assert scanned["total_cell_count"] == 3
    assert scanned["numeric_token_count"] == 1

    class FakeDigitalConverter:
        def convert(self, source: Path, *, page_range: tuple[int, int]) -> SimpleNamespace:
            return SimpleNamespace(
                status="success",
                pages=[SimpleNamespace(cells=[SimpleNamespace(from_ocr=False)])],
                document=SimpleNamespace(export_to_markdown=lambda: "Revenue was 500 in 2024."),
            )

    digital = e3.extract_docling_tesseract_ocr_page(
        pdf_path,
        1,
        converter=FakeDigitalConverter(),
        docling_version="2.156.0",
        ocr_info=ocr_info,
    )
    assert digital["ocr_invoked"] is False
    assert digital["ocr_cell_count"] == 0
    assert digital["total_cell_count"] == 1
    assert digital["numeric_token_count"] == 1

    class FailingConverter:
        def convert(self, source: Path, *, page_range: tuple[int, int]) -> SimpleNamespace:
            return SimpleNamespace(status="failure", errors=["ocr_timeout"])

    with pytest.raises(RuntimeError, match="Docling Tesseract OCR conversion failed"):
        e3.extract_docling_tesseract_ocr_page(
            pdf_path,
            1,
            converter=FailingConverter(),
            docling_version="2.156.0",
            ocr_info=ocr_info,
        )

    # Docling 2.156.0 unloads page.cells after assembly; OCR cells live in page.assembled.elements
    # and OCR confidence lives in result.confidence.ocr_score.
    class UnloadedPageConverter:
        def convert(self, source: Path, *, page_range: tuple[int, int]) -> SimpleNamespace:
            return SimpleNamespace(
                status="success",
                confidence=SimpleNamespace(ocr_score=0.92),
                pages=[
                    SimpleNamespace(
                        cells=[],
                        assembled=SimpleNamespace(
                            elements=[
                                SimpleNamespace(
                                    cluster=SimpleNamespace(
                                        cells=[
                                            SimpleNamespace(from_ocr=True),
                                            SimpleNamespace(from_ocr=True),
                                        ]
                                    )
                                )
                            ]
                        ),
                    )
                ],
                document=SimpleNamespace(
                    export_to_markdown=lambda: "| Cash | 450 |"
                ),
            )

    unloaded = e3.extract_docling_tesseract_ocr_page(
        pdf_path,
        1,
        converter=UnloadedPageConverter(),
        docling_version="2.156.0",
        ocr_info=ocr_info,
    )
    assert unloaded["ocr_invoked"] is True
    assert unloaded["ocr_cell_count"] == 2
    assert unloaded["total_cell_count"] == 2
    assert unloaded["ocr_score"] == 0.92


def test_resolve_tesseract_cli_requires_or_stages_tsv_config_without_mutating_input_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_dir = tmp_path / "pack"
    in_tess = input_dir / "tessdata"
    in_tess.mkdir(parents=True)
    trained = in_tess / "eng.traineddata"
    trained.write_bytes(b"pinned-eng-bytes")
    trained_sha = hashlib.sha256(trained.read_bytes()).hexdigest()

    bin_dir = tmp_path / "tesseract_bin"
    bin_dir.mkdir()
    fake_bin = bin_dir / "tesseract.exe"
    fake_bin.write_bytes(b"fake")

    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        seen_cmds.append(list(cmd))
        return SimpleNamespace(
            returncode=0,
            stdout="tesseract 5.4.0\n" if "--version" in cmd else "List of available languages (1):\neng\n",
            stderr="",
        )

    monkeypatch.setattr(e3.subprocess, "run", fake_run)
    monkeypatch.delenv("TESSDATA_PREFIX", raising=False)

    # 1. Missing configs/tsv in both input_dir/tessdata and Tesseract installation fails at preflight.
    with pytest.raises(RuntimeError, match="configs/tsv"):
        e3.resolve_tesseract_cli(
            tesseract_cmd=str(fake_bin),
            input_dir=input_dir,
            expected_ocr_sha256=trained_sha,
            staging_root=tmp_path / "stage",
        )

    # 2. When Tesseract installation ships configs/tsv, stage a runtime dir with pinned eng.traineddata.
    _add_tsv_config(bin_dir / "tessdata")
    info = e3.resolve_tesseract_cli(
        tesseract_cmd=str(fake_bin),
        input_dir=input_dir,
        expected_ocr_sha256=trained_sha,
        staging_root=tmp_path / "stage",
    )
    assert info["tessdata_mode"] == "staged_with_cli_tsv_config"
    assert info["source_tessdata_dir"] == str(in_tess.resolve())
    staged_dir = Path(info["tessdata_dir"])
    assert staged_dir != in_tess.resolve()
    assert (staged_dir / "configs" / "tsv").is_file()
    assert hashlib.sha256((staged_dir / "eng.traineddata").read_bytes()).hexdigest() == trained_sha
    # Original input_dir/tessdata was never mutated.
    assert not (in_tess / "configs").exists()
    assert ["--tessdata-dir", str(staged_dir), "--list-langs"] in [c[-3:] for c in seen_cmds]


def test_resolve_docling_artifacts_identity_hashes_content_not_path_and_rejects_invalid(
    tmp_path: Path,
) -> None:
    unpinned = e3.resolve_docling_artifacts_identity(None)
    assert unpinned["fingerprint_kind"] == "unpinned_default_cache"
    assert unpinned["sha256"] == "unpinned_default_cache"
    assert unpinned["artifacts_path"] is None

    # Invalid / empty artifact paths fail explicitly.
    with pytest.raises(RuntimeError, match="Docling artifacts directory"):
        e3.resolve_docling_artifacts_identity(tmp_path / "does_not_exist")

    file_not_dir = tmp_path / "file.bin"
    file_not_dir.write_bytes(b"x")
    with pytest.raises(RuntimeError, match="Docling artifacts directory"):
        e3.resolve_docling_artifacts_identity(file_not_dir)

    empty_dir = tmp_path / "empty_models"
    (empty_dir / ".cache" / "huggingface").mkdir(parents=True)
    (empty_dir / ".cache" / "huggingface" / "lock.txt").write_text("ignored", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no model files"):
        e3.resolve_docling_artifacts_identity(empty_dir)

    # Identical content at two different paths yields the exact same content digest.
    dir_a = tmp_path / "models_a"
    dir_b = tmp_path / "models_b"
    for d in (dir_a, dir_b):
        (d / "tableformer").mkdir(parents=True)
        (d / "config.json").write_text('{"mode":"accurate"}', encoding="utf-8")
        (d / "tableformer" / "weights.safetensors").write_bytes(b"weights-v1")

    id_a = e3.resolve_docling_artifacts_identity(dir_a)
    id_b = e3.resolve_docling_artifacts_identity(dir_b)
    assert id_a["fingerprint_kind"] == "sha256_tree_content_v1"
    assert id_a["sha256"] == id_b["sha256"]
    assert id_a["file_count"] == 2

    # .cache metadata does not perturb the model content digest.
    (dir_a / ".cache" / "huggingface").mkdir(parents=True)
    (dir_a / ".cache" / "huggingface" / "download.lock").write_bytes(b"ephemeral")
    assert e3.resolve_docling_artifacts_identity(dir_a)["sha256"] == id_a["sha256"]

    # Mutating 1 byte of a model file at the exact same path changes the digest.
    (dir_a / "tableformer" / "weights.safetensors").write_bytes(b"weights-v2")
    id_a_changed = e3.resolve_docling_artifacts_identity(dir_a)
    assert id_a_changed["sha256"] != id_a["sha256"]
