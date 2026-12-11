"""Prepare text/Docling evidence and visual PNG crops for retrieved candidates."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from src.indexing.extractors import (
    MAX_CROP_DIM,
    DoclingPageExtractor,
    render_page_crop,
)
from src.indexing.ocr import compact_markdown_text, compact_page_text
from src.retrieval.fts_retriever import select_context_pages

_NUM_TOKEN_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d+%?\b")


def has_tabular_numeric_lines(text: str, min_rows: int = 3) -> bool:
    """Return True when compacted text has multiple multi-number rows typical of financial tables."""
    tabular_rows = sum(1 for line in text.splitlines() if len(_NUM_TOKEN_RE.findall(line)) >= 2)
    return tabular_rows >= min_rows


def prepare_text_evidence(
    candidates: list[dict[str, Any]],
    pdfs_dir: Path,
    docling: DoclingPageExtractor | None,
) -> tuple[list[dict[str, Any]], float]:
    """Prepare compact PyMuPDF text (or selective Docling Markdown on table pages) and OCR on scans."""
    selected = select_context_pages(candidates, max_pages=3)
    prepared: list[dict[str, Any]] = []
    docling_seconds = 0.0

    for item in selected:
        text = compact_page_text(item["body"])
        parser_used = "tesseract_ocr" if item["route"] == "image" else "pymupdf_text"
        if item["route"] == "text" and docling is not None and has_tabular_numeric_lines(text):
            pdf_path = pdfs_dir / str(item.get("file") or f"{item['doc_id']}.pdf")
            md, elapsed = docling.extract_page(pdf_path, item["doc_id"], item["page"])
            docling_seconds += elapsed
            if md:
                text = compact_markdown_text(md)
                parser_used = "docling_tableformer"
        prepared.append({**item, "evidence_text": text, "parser_used": parser_used})

    return prepared, round(docling_seconds, 3)


def prepare_visual_crops(
    candidates: list[dict[str, Any]],
    pdfs_dir: Path,
    crops_dir: Path,
    question_id: str,
    max_pages: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Render upright, pixel-trimmed PNG crops for top candidate pages."""
    selected = select_context_pages(candidates, max_pages=max_pages)
    max_dim = 1280 if len(selected) > 1 else MAX_CROP_DIM
    crops_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[dict[str, Any]] = []
    total_bytes = 0

    for idx, item in enumerate(selected, start=1):
        pdf_path = pdfs_dir / str(item.get("file") or f"{item['doc_id']}.pdf")
        out_path = crops_dir / f"{question_id}_E{idx}_{item['doc_id']}_p{item['page']}.png"
        png_bytes, final_size = render_page_crop(
            pdf_path,
            item["page"],
            route=item.get("route"),
            rotation=item.get("rotation"),
            max_dim=max_dim,
            out_path=out_path,
        )
        total_bytes += len(png_bytes)
        prepared.append(
            {
                **item,
                "crop_path": str(out_path),
                "crop_size": final_size,
                "crop_bytes": len(png_bytes),
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
            }
        )
    return prepared, total_bytes
