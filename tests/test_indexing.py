"""CPU-only unit tests for src.indexing (OCR, PDF discovery, profiling, and image trimming)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from src.indexing.extractors import DoclingPageExtractor, trim_whitespace_pil
from src.indexing.ocr import (
    compact_markdown_text,
    compact_page_text,
    extract_heading_text,
    preprocess_scan_for_ocr,
    score_ocr_readability,
)
from src.indexing.pdf_index import build_document_profile, discover_pdfs


def test_discover_pdfs_and_build_document_profile_ignores_scanner_noise(tmp_path: Path) -> None:
    (tmp_path / "beta_report.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "alpha_filing.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    found = discover_pdfs(tmp_path)
    assert [p.name for p in found] == ["alpha_filing.pdf", "beta_report.pdf"]

    full_prof, short_prof = build_document_profile(
        "P99887766aabbccddeeff11223344",
        {"title": "CamScanner 03-17-2025", "author": "CamScanner", "subject": ""},
        ["GLOBEX BIO HOLDINGS LTD\nAnnual Audited Report 2024\nTotal Assets 500,000"],
    )
    assert "CamScanner" not in full_prof
    assert "P99887766aabbccddeeff11223344" not in full_prof
    assert "GLOBEX BIO HOLDINGS LTD" in full_prof
    assert "GLOBEX BIO HOLDINGS LTD" in short_prof


def test_compact_page_text_and_extract_heading() -> None:
    raw = "  \n  CONSOLIDATED   STATEMENTS    OF   INCOME  \n\n\t\t2024\t\t\t2023  \n  Revenue    $2,856,128    $2,528,920 \n"
    compacted = compact_page_text(raw)
    assert compacted == (
        "CONSOLIDATED  STATEMENTS  OF  INCOME\n"
        "2024  2023\n"
        "Revenue  $2,856,128  $2,528,920"
    )
    assert extract_heading_text(compacted, max_lines=2) == (
        "CONSOLIDATED  STATEMENTS  OF  INCOME\n2024  2023"
    )
    padded_md = (
        "| Item               |   2024   |   2023   |\n"
        "|--------------------|----------|----------|\n"
        "| Services           | $ 96,169 | $ 85,200 |\n"
    )
    assert compact_markdown_text(padded_md) == (
        "|Item|2024|2023|\n|---|---|---|\n|Services|$ 96,169|$ 85,200|"
    )


def test_score_ocr_readability_distinguishes_clean_and_garbled() -> None:
    clean_ocr = (
        "MANAGEMENT AND DEVELOPMENT FOUNDATION (MDF)\n"
        "STATEMENT OF FINANCIAL POSITION AS AT 30 JUNE 2024\n"
        "Total Assets 133,130,134 Cash and Bank Balance 36,996,605 Rupees"
    )
    garbled_ocr = "18>.S ls £s S | zs 1d igis T | | areS £8 le | | zs= leJ@ Ss wy is | ome | 3 | i 7"
    assert score_ocr_readability(clean_ocr) > 0.75
    assert score_ocr_readability(garbled_ocr) < 0.25
    assert score_ocr_readability("") == 0.0


def test_trim_whitespace_pil_preserves_content_edges() -> None:
    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 50, 360, 240), fill=(10, 40, 120))
    trimmed = trim_whitespace_pil(img, threshold=248, pad_px=10)
    assert trimmed.size == (341, 211)


def test_preprocess_scan_for_ocr_enhances_low_contrast_image() -> None:
    img = Image.new("RGB", (200, 100), color=(180, 180, 180))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 20, 160, 80), fill=(120, 120, 120))
    enhanced = preprocess_scan_for_ocr(img)
    assert enhanced.size == (200, 100)
    assert enhanced.mode == "RGB"
    lo, hi = enhanced.convert("L").getextrema()
    assert (hi - lo) > (180 - 120)


def test_docling_extractor_stores_artifacts_path_and_respects_disabled(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "docling_models"
    artifacts_dir.mkdir()
    extractor = DoclingPageExtractor(
        cache_dir=tmp_path / "cache",
        enabled=False,
        artifacts_path=artifacts_dir,
    )
    assert extractor.artifacts_path == artifacts_dir
    assert extractor.extract_page(tmp_path / "dummy.pdf", "doc", 1) == (None, 0.0)
