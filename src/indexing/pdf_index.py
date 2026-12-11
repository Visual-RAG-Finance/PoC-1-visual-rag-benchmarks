"""Dynamic PDF discovery, cover-page profiling, and SQLite FTS5 indexing."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.config import sha256
from src.indexing.ocr import (
    OCR_ENHANCE_MAX,
    OCR_ENHANCE_MIN,
    OCR_ROTATE_THRESHOLD,
    compact_page_text,
    extract_heading_text,
    max_image_area_ratio,
    run_enhanced_ocr_on_page,
    run_ocr_on_page,
    score_ocr_readability,
)

PDF_METADATA_NOISE_PATTERN = re.compile(
    r"\b(?:camscanner|untitled|microsoft\s+word|powerpoint|adobe|acrobat|scanner)\b",
    re.IGNORECASE,
)


def discover_pdfs(pdfs_dir: Path) -> list[Path]:
    """Dynamically discover all PDF files in pdfs_dir in deterministic sorted order."""
    if not pdfs_dir.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {pdfs_dir}")
    pdf_paths = sorted(p for p in pdfs_dir.iterdir() if p.is_file() and p.suffix.casefold() == ".pdf")
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in: {pdfs_dir}")
    return pdf_paths


def extract_filename_profile(doc_id: str) -> str:
    """Extract human-readable tokens from a filename stem, skipping opaque hash/numeric IDs."""
    tokens = re.findall(r"[A-Za-z0-9]+", doc_id)
    readable: list[str] = []
    for tok in tokens:
        if tok.isdigit() and len(tok) >= 6:
            continue
        if len(tok) >= 12 and any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok):
            continue
        readable.append(tok)
    return " ".join(readable)


def build_document_profile(
    doc_id: str,
    metadata: dict[str, Any] | None,
    intro_pages: list[str],
    max_chars: int = 3000,
) -> tuple[str, str]:
    """Build (full_profile, short_profile) dynamically from filename, metadata, and cover pages."""
    meta_parts: list[str] = []
    fname_part = extract_filename_profile(doc_id)
    if fname_part:
        meta_parts.append(fname_part)
    if metadata:
        for key in ("title", "author", "subject"):
            val = str(metadata.get(key) or "").strip()
            if val and not PDF_METADATA_NOISE_PATTERN.search(val):
                meta_parts.append(val)

    intro_lines: list[str] = []
    seen_lines: set[str] = set()
    for page_text in intro_pages[:3]:
        for raw_line in page_text.splitlines()[:25]:
            line = raw_line.strip()
            key = line.casefold()
            if line and key not in seen_lines:
                seen_lines.add(key)
                intro_lines.append(line)

    full_parts = meta_parts + intro_lines
    full_profile = "\n".join(full_parts)[:max_chars].strip()
    short_parts = meta_parts + intro_lines[:12]
    short_profile = "\n".join(short_parts)[:800].strip()
    return full_profile, short_profile


def build_index(
    pdfs_dir: Path,
    tessdata_dir: Path,
    index_path: Path,
) -> dict[str, Any]:
    """Dynamically discover and index all PDFs in pdfs_dir into SQLite FTS5 with OCR auto-rotation."""
    import pymupdf

    eng_path = tessdata_dir / "eng.traineddata"
    if not eng_path.is_file():
        raise FileNotFoundError(f"Missing Tesseract data file: {eng_path}")
    tessdata_sha = sha256(eng_path)
    pdf_paths = discover_pdfs(pdfs_dir)

    if index_path.exists():
        index_path.unlink()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    start_total = perf_counter()
    ocr_seconds = 0.0
    total_pages = 0
    doc_stats: list[dict[str, Any]] = []
    auto_rotated_pages: list[str] = []
    enhanced_ocr_pages: list[str] = []

    with sqlite3.connect(index_path) as database:
        database.execute(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        database.execute(
            "CREATE TABLE documents (doc_id TEXT PRIMARY KEY, file TEXT NOT NULL, profile TEXT NOT NULL)"
        )
        database.execute(
            "CREATE VIRTUAL TABLE pages USING fts5("
            "doc_id UNINDEXED, page UNINDEXED, route UNINDEXED, body, doc_profile, heading, "
            "word_count UNINDEXED, image_count UNINDEXED, rotation UNINDEXED, "
            "ocr_quality UNINDEXED, img_area_ratio UNINDEXED, tokenize='porter unicode61')"
        )

        for pdf_path in pdf_paths:
            doc_id = pdf_path.stem
            doc_start = perf_counter()
            counts = {"text": 0, "image": 0, "blank": 0}
            staged_pages: list[tuple[int, str, str, str, int, int, int, float, float]] = []
            intro_texts: list[str] = []

            with pymupdf.open(pdf_path) as pdf:
                pdf_meta = dict(pdf.metadata or {})
                total_pages += len(pdf)
                for page_num, page in enumerate(pdf, start=1):
                    orig_rot = int(page.rotation)
                    text = page.get_text("text", sort=(orig_rot == 0))
                    native_wc = len(text.split())
                    image_count = len(page.get_images())
                    img_ratio = max_image_area_ratio(page) if image_count > 0 else 0.0
                    route = "text"
                    best_rot = orig_rot
                    ocr_quality = 1.0

                    if native_wc < 30 and image_count > 0:
                        ocr_start = perf_counter()
                        best_text = run_ocr_on_page(page, tessdata_dir, dpi=180)
                        best_score = score_ocr_readability(best_text)

                        if best_score < OCR_ROTATE_THRESHOLD:
                            for cand_rot in ((orig_rot + 90) % 360, (orig_rot + 270) % 360):
                                page.set_rotation(cand_rot)
                                cand_text = run_ocr_on_page(page, tessdata_dir, dpi=180)
                                cand_score = score_ocr_readability(cand_text)
                                if cand_score > best_score:
                                    best_score = cand_score
                                    best_text = cand_text
                                    best_rot = cand_rot
                            if best_rot != orig_rot:
                                auto_rotated_pages.append(
                                    f"{doc_id}::p{page_num} ({orig_rot}->{best_rot}, q={best_score})"
                                )
                        if OCR_ENHANCE_MIN <= best_score < OCR_ENHANCE_MAX:
                            page.set_rotation(best_rot)
                            enh_text = run_enhanced_ocr_on_page(page, tessdata_dir, dpi=240)
                            enh_score = score_ocr_readability(enh_text)
                            if enh_score > best_score:
                                enhanced_ocr_pages.append(
                                    f"{doc_id}::p{page_num} (q={best_score}->{enh_score})"
                                )
                                best_score = enh_score
                                best_text = enh_text
                        ocr_seconds += perf_counter() - ocr_start
                        text = best_text
                        ocr_quality = best_score
                        route = "image"

                    compact = compact_page_text(text)
                    if not compact:
                        counts["blank"] += 1
                        continue
                    if len(intro_texts) < 3:
                        intro_texts.append(compact)
                    heading = extract_heading_text(compact, max_lines=6)
                    word_count = len(compact.split())
                    staged_pages.append(
                        (
                            page_num,
                            route,
                            compact,
                            heading,
                            word_count,
                            image_count,
                            best_rot,
                            ocr_quality,
                            img_ratio,
                        )
                    )
                    counts[route] += 1

            full_profile, short_profile = build_document_profile(doc_id, pdf_meta, intro_texts)
            database.execute(
                "INSERT INTO documents VALUES (?, ?, ?)",
                (doc_id, pdf_path.name, full_profile),
            )
            for (
                page_num,
                route,
                compact,
                heading,
                word_count,
                image_count,
                best_rot,
                ocr_quality,
                img_ratio,
            ) in staged_pages:
                database.execute(
                    "INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        page_num,
                        route,
                        compact,
                        short_profile,
                        heading,
                        word_count,
                        image_count,
                        best_rot,
                        ocr_quality,
                        img_ratio,
                    ),
                )

            doc_stats.append(
                {
                    "doc_id": doc_id,
                    "file": pdf_path.name,
                    "profile_preview": short_profile[:160],
                    "pages": counts,
                    "index_seconds": round(perf_counter() - doc_start, 3),
                }
            )

        index_seconds = round(perf_counter() - start_total, 3)
        meta = {
            "index_seconds": index_seconds,
            "ocr_seconds": round(ocr_seconds, 3),
            "total_pages": total_pages,
            "document_count": len(pdf_paths),
            "tessdata_sha256": tessdata_sha,
            "auto_rotated_pages": auto_rotated_pages,
            "enhanced_ocr_pages": enhanced_ocr_pages,
            "doc_stats": doc_stats,
        }
        database.execute(
            "INSERT INTO meta VALUES (?, ?)",
            ("build_info", json.dumps(meta)),
        )
        database.commit()

    meta["index_disk_bytes"] = index_path.stat().st_size
    return meta


def load_index_meta(index_path: Path) -> dict[str, Any]:
    """Read build metadata from an existing SQLite index."""
    with sqlite3.connect(index_path) as database:
        row = database.execute("SELECT value FROM meta WHERE key = 'build_info'").fetchone()
    meta = json.loads(row[0]) if row else {}
    meta["index_disk_bytes"] = index_path.stat().st_size
    return meta
