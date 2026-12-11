"""Text compaction, OCR readability scoring, and unclipped Tesseract OCR."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps

OCR_ROTATE_THRESHOLD = 0.28
OCR_ENHANCE_MIN = 0.20
OCR_ENHANCE_MAX = 0.38

COMMON_FIN_ENGLISH_WORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "are",
    "was",
    "were",
    "total",
    "date",
    "statement",
    "statements",
    "audit",
    "report",
    "year",
    "ended",
    "fiscal",
    "period",
    "cash",
    "net",
    "assets",
    "liabilities",
    "equity",
    "revenue",
    "revenues",
    "sales",
    "expenses",
    "costs",
    "profit",
    "loss",
    "financial",
    "position",
    "funds",
    "balance",
    "operating",
    "income",
    "notes",
    "amount",
    "percent",
    "share",
    "shares",
    "capital",
    "table",
    "page",
    "summary",
    "management",
    "consolidated",
    "activities",
    "flows",
}
OCR_NOISE_CHARS = set("|£><~§`^\\")


def compact_page_text(text: str) -> str:
    """Collapse horizontal layout padding and drop blank lines while keeping line order."""
    compacted: list[str] = []
    for raw_line in text.splitlines():
        cleaned = re.sub(r"[ \t]{3,}", "  ", raw_line).strip()
        if cleaned:
            compacted.append(cleaned)
    return "\n".join(compacted)


def compact_markdown_text(md_text: str) -> str:
    """Strip visual pipe-padding whitespace and long separator dashes from Docling Markdown."""
    compacted: list[str] = []
    for raw_line in md_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if "|" in stripped:
            cleaned = re.sub(r"\s*\|\s*", "|", stripped)
            cleaned = re.sub(r"-{3,}", "---", cleaned)
            cleaned = re.sub(r" {2,}", " ", cleaned)
        else:
            cleaned = re.sub(r"[ \t]{2,}", " ", stripped)
        compacted.append(cleaned)
    return "\n".join(compacted)


def extract_heading_text(compact_text: str, max_lines: int = 6) -> str:
    """Return the top non-empty lines of compacted page text for heading indexing."""
    lines = [line.strip() for line in compact_text.splitlines() if line.strip()]
    return "\n".join(lines[:max_lines])


def score_ocr_readability(text: str) -> float:
    """Score OCR output readability in [0, 1] using clean tokens, common words, and noise."""
    tokens = text.split()
    if not tokens:
        return 0.0
    clean = 0
    common = 0
    for token in tokens:
        stripped = token.strip(".,;:()[]$%+-'\"/")
        if not stripped:
            continue
        if re.fullmatch(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?%?", stripped):
            clean += 1
        elif re.fullmatch(r"[A-Za-z][A-Za-z'-]{2,}", stripped) and re.search(
            r"[aeiouyAEIOUY]", stripped
        ):
            clean += 1
            if stripped.casefold() in COMMON_FIN_ENGLISH_WORDS:
                common += 1
    non_space = [ch for ch in text if not ch.isspace()]
    noise_ratio = sum(1 for ch in non_space if ch in OCR_NOISE_CHARS) / max(1, len(non_space))
    clean_ratio = clean / len(tokens)
    common_bonus = min(0.10, (common / len(tokens)) * 1.0)
    return round(max(0.0, min(1.0, clean_ratio + common_bonus - noise_ratio * 3.0)), 4)


def max_image_area_ratio(page: Any) -> float:
    """Return the largest embedded image bounding-box fraction of page area."""
    page_area = max(1.0, float(page.rect.width * page.rect.height))
    max_area = 0.0
    for img in page.get_images(full=True):
        try:
            bbox = page.get_image_bbox(img)
        except ValueError:
            continue
        if not bbox.is_empty:
            max_area = max(max_area, float(bbox.width * bbox.height))
    return round(max(0.0, min(1.0, max_area / page_area)), 4)


def run_ocr_on_page(page: Any, tessdata_dir: Path, dpi: int = 180) -> str:
    """Run Tesseract OCR on a page without clipping when page.rotation is non-zero."""
    import pymupdf

    if int(page.rotation) % 360 == 0:
        layer = page.get_textpage_ocr(
            language="eng",
            dpi=dpi,
            full=True,
            tessdata=str(tessdata_dir),
        )
        return str(page.get_text("text", textpage=layer, sort=True))

    pix = page.get_pixmap(dpi=dpi, alpha=False)
    ocr_pdf_bytes = pix.pdfocr_tobytes(language="eng", tessdata=str(tessdata_dir))
    with pymupdf.open("pdf", ocr_pdf_bytes) as ocr_doc:
        return str(ocr_doc[0].get_text("text", sort=True))


def preprocess_scan_for_ocr(pil_img: Image.Image) -> Image.Image:
    """Enhance faint scans on CPU via grayscale, autocontrast, sharpen, and RGB output for MuPDF OCR."""
    gray = ImageOps.grayscale(pil_img)
    contrasted = ImageOps.autocontrast(gray, cutoff=2)
    return contrasted.filter(ImageFilter.SHARPEN).convert("RGB")


def run_enhanced_ocr_on_page(page: Any, tessdata_dir: Path, dpi: int = 240) -> str:
    """Render page upright at high DPI, apply contrast/sharpen preprocessing, and run Tesseract OCR."""
    import pymupdf

    pix = page.get_pixmap(dpi=dpi, alpha=False)
    with Image.open(io.BytesIO(pix.tobytes("png"))) as raw_img:
        enhanced = preprocess_scan_for_ocr(raw_img)
        buf = io.BytesIO()
        enhanced.save(buf, format="PNG")
    enhanced_pix = pymupdf.Pixmap(buf.getvalue())
    ocr_pdf_bytes = enhanced_pix.pdfocr_tobytes(language="eng", tessdata=str(tessdata_dir))
    with pymupdf.open("pdf", ocr_pdf_bytes) as ocr_doc:
        return str(ocr_doc[0].get_text("text", sort=True))
