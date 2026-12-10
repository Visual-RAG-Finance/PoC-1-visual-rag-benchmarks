"""Run the 7-PDF (450-page) / 24-question Story 1 Capstone Cross-Story benchmark."""

from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import importlib.util
import io
import json
import os
import re
import sqlite3
import subprocess
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

import psutil
from PIL import Image

from src.core.config import PDFS_DIR, QUESTIONS_PATH, RESULTS_DIR, TESSDATA_DIR, sha256
from src.retrieval.page_retrieval import match_query

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
MAX_CROP_DIM = 1536
CROP_DPI = 180
CROP_PADDING_PT = 12.0
OCR_ROTATE_THRESHOLD = 0.28
OCR_VISUAL_ROUTE_THRESHOLD = 0.38

COMMON_FIN_ENGLISH_WORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "total",
    "date",
    "statement",
    "statements",
    "audit",
    "report",
    "year",
    "ended",
    "june",
    "august",
    "december",
    "cash",
    "net",
    "assets",
    "revenue",
    "revenues",
    "expenses",
    "days",
    "contract",
    "financial",
    "position",
    "funds",
    "balance",
    "operating",
    "income",
    "notes",
    "rupees",
    "frw",
    "amount",
    "evaluation",
    "delay",
    "project",
    "management",
}
OCR_NOISE_CHARS = set("|£><~§`^\\")

VISUAL_CUE_PATTERN = re.compile(
    r"\b(?:chart|graph|pie|donut|bar|line\s+chart|pyramid|visual|slice|slices|trend|trends)\b",
    re.IGNORECASE,
)
THINKING_CUE_PATTERN = re.compile(
    r"\b(?:highest|lowest|rank|multi-year)\b",
    re.IGNORECASE,
)
CALCULATION_CUE_PATTERN = re.compile(
    r"\b(?:calculate|compute|operating\s+margin|year-over-year|yoy\s+(?:growth|increase|decrease)|"
    r"percentage\s+(?:growth|increase|decrease)|expense\s+split)\b",
    re.IGNORECASE,
)
EXTREMUM_CUE_PATTERN = re.compile(
    r"\b(?:which|what)\b.{0,65}\b(?:highest|lowest|largest|smallest|maximum|minimum)\b",
    re.IGNORECASE,
)
ADVICE_OR_FORECAST_PATTERN = re.compile(
    r"\b(?:should\s+(?:investors|one|we|i)\s+(?:buy|sell|invest)|recommend\s+buying|"
    r"will\b.{0,45}\b(?:stock\s+price|operating\s+revenue|revenue|earnings)\b|"
    r"be\s+in\s+(?:fy\s*)?202[6-9]\b)",
    re.IGNORECASE,
)
NON_ENTITY_PROPER_WORDS = {
    "A",
    "An",
    "And",
    "Annual",
    "Are",
    "As",
    "At",
    "Audit",
    "August",
    "Balance",
    "Based",
    "Between",
    "By",
    "Cash",
    "Center",
    "Changes",
    "Consolidated",
    "Costs",
    "Count",
    "Customer",
    "Data",
    "December",
    "Did",
    "Do",
    "Does",
    "During",
    "End",
    "Ended",
    "Expenses",
    "Financial",
    "Fiscal",
    "Flow",
    "Flows",
    "For",
    "Free",
    "From",
    "Funds",
    "Give",
    "How",
    "In",
    "Include",
    "Income",
    "Index",
    "Into",
    "Is",
    "June",
    "Large",
    "Many",
    "Market",
    "Month",
    "Months",
    "Net",
    "Non",
    "Of",
    "On",
    "Operating",
    "Operations",
    "Or",
    "Per",
    "Period",
    "Position",
    "Potential",
    "Product",
    "Project",
    "Projects",
    "Report",
    "Results",
    "Revenue",
    "Revenues",
    "Rupees",
    "September",
    "Share",
    "Show",
    "Small",
    "Statement",
    "Statements",
    "Stock",
    "Total",
    "Under",
    "Using",
    "Very",
    "Was",
    "Were",
    "What",
    "When",
    "Which",
    "Who",
    "With",
    "Year",
    "YoY",
}


@dataclass(frozen=True)
class CapstoneDocument:
    """Metadata for one document in the shared 7-PDF capstone corpus."""

    doc_id: str
    file: str
    issuer: str
    aliases: tuple[str, ...]


CAPSTONE_DOCUMENTS: tuple[CapstoneDocument, ...] = (
    CapstoneDocument(
        doc_id="2024-Annual-Comprehensive-Financial-Report",
        file="2024-Annual-Comprehensive-Financial-Report.pdf",
        issuer="City of El Paso Employees Retirement Trust",
        aliases=("el paso", "city of el paso", "el paso employees retirement trust"),
    ),
    CapstoneDocument(
        doc_id="2025032701037",
        file="2025032701037.pdf",
        issuer="BeiGene, Ltd.",
        aliases=("beigene", "beigene, ltd"),
    ),
    CapstoneDocument(
        doc_id="Annual-Audit-Report-2023-2024",
        file="Annual-Audit-Report-2023-2024.pdf",
        issuer="Management and Development Foundation (MDF)",
        aliases=("management and development foundation", "mdf"),
    ),
    CapstoneDocument(
        doc_id="FY24_Q4_Consolidated_Financial_Statements",
        file="FY24_Q4_Consolidated_Financial_Statements.pdf",
        issuer="Apple Inc.",
        aliases=("apple", "apple inc"),
    ),
    CapstoneDocument(
        doc_id="MSC_General_Investor_Presentation_Fiscal_2024_Q4",
        file="MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf",
        issuer="MSC Industrial Direct",
        aliases=(
            "msc industrial direct",
            "msc industrial supply",
            "msc industrial",
            "msc",
        ),
    ),
    CapstoneDocument(
        doc_id="MSCI 2024 Annual Report",
        file="MSCI 2024 Annual Report.pdf",
        issuer="MSCI Inc.",
        aliases=("msci inc", "msci"),
    ),
    CapstoneDocument(
        doc_id="P1648071cc8a050af18c651fbf05a712e93",
        file="P1648071cc8a050af18c651fbf05a712e93.pdf",
        issuer="Rwanda Public Finance Management Reform Project",
        aliases=("rwanda public finance management", "rwanda pfm", "rwanda"),
    ),
)


def match_question_issuers(question: str) -> list[str]:
    """Return matching doc_ids whose issuer aliases appear as whole words in the question."""
    q_lower = question.casefold()
    matched: list[str] = []
    for doc in CAPSTONE_DOCUMENTS:
        for alias in doc.aliases:
            if re.search(rf"\b{re.escape(alias)}\b", q_lower):
                matched.append(doc.doc_id)
                break
    return matched


def extract_entity_candidates(question: str) -> list[str]:
    """Extract capitalized proper-noun entity tokens from a question."""
    tokens = re.findall(r"\b[A-Z][A-Za-z0-9&.-]{1,}\b", question)
    entities: list[str] = []
    for token in tokens:
        cleaned = token.strip(".,'\"")
        if not cleaned or cleaned in NON_ENTITY_PROPER_WORDS:
            continue
        if re.fullmatch(r"(?:FY|Q\d+|Q\d+'?\d*|US\$|FRW|PKR|KHR|\d+.*)", cleaned, re.IGNORECASE):
            continue
        entities.append(cleaned)
    return list(dict.fromkeys(entities))


def check_out_of_scope(database: sqlite3.Connection, question: str) -> tuple[bool, str | None]:
    """Detect out-of-scope investment advice, forecasts, or unknown-entity queries."""
    if ADVICE_OR_FORECAST_PATTERN.search(question):
        return True, "financial_advice_or_forecast"
    if match_question_issuers(question):
        return False, None
    entities = extract_entity_candidates(question)
    if entities:
        any_present = False
        for entity in entities:
            hit = database.execute(
                "SELECT 1 FROM pages WHERE pages MATCH ? LIMIT 1",
                (f'"{entity.casefold()}"',),
            ).fetchone()
            if hit is not None:
                any_present = True
                break
        if not any_present:
            return True, "unknown_issuer_not_in_corpus"
    return False, None


def compact_page_text(text: str) -> str:
    """Collapse horizontal layout padding and drop blank lines while keeping line order."""
    compacted: list[str] = []
    for raw_line in text.splitlines():
        cleaned = re.sub(r"[ \t]{3,}", "  ", raw_line).strip()
        if cleaned:
            compacted.append(cleaned)
    return "\n".join(compacted)


def extract_heading_text(compact_text: str, max_lines: int = 6) -> str:
    """Return the top non-empty lines of compacted page text for heading indexing."""
    lines = [line.strip() for line in compact_text.splitlines() if line.strip()]
    return "\n".join(lines[:max_lines])


def clean_markdown_table(md: str) -> str:
    """Strip empty spacer columns (empty or ColN header with blank data cells) from Markdown tables."""
    lines = [line for line in md.strip().splitlines() if line.strip()]
    if len(lines) < 3 or not all("|" in line for line in lines):
        return md.strip()
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    num_cols = max(len(r) for r in rows)
    if num_cols <= 1:
        return md.strip()
    padded = [r + [""] * (num_cols - len(r)) for r in rows]
    headers = padded[0]
    data_rows = padded[2:]
    keep_cols: list[int] = []
    for col_idx in range(num_cols):
        hdr = headers[col_idx]
        is_placeholder = not hdr or bool(re.fullmatch(r"Col\d+", hdr))
        has_data = any(bool(row[col_idx].strip()) for row in data_rows)
        if not (is_placeholder and not has_data):
            keep_cols.append(col_idx)
    if not keep_cols or len(keep_cols) == num_cols:
        return md.strip()
    cleaned_lines = [
        "| " + " | ".join(row[idx] for idx in keep_cols) + " |" for row in padded
    ]
    return "\n".join(cleaned_lines)


def extract_page_markdown(page: Any, fallback_text: str) -> tuple[str, str]:
    """Compact digital page text and append cleaned PyMuPDF Markdown tables when concise."""
    compact = compact_page_text(fallback_text)
    md_tables: list[str] = []
    try:
        tables = page.find_tables()
        for table in getattr(tables, "tables", []):
            md = clean_markdown_table(table.to_markdown())
            if md:
                md_tables.append(md)
    except Exception:
        md_tables = []

    if md_tables:
        joined_md = "\n\n[Extracted Tables]\n" + "\n\n".join(md_tables)
        if len(compact) + len(joined_md) <= 4500:
            return f"{compact}{joined_md}", "pymupdf_tables"
    return compact, "pymupdf_text"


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


def build_index(
    pdfs_dir: Path,
    tessdata_dir: Path,
    index_path: Path,
) -> dict[str, Any]:
    """Index all 7 PDFs into SQLite FTS5 with OCR fallback and landscape auto-rotation."""
    import pymupdf

    eng_path = tessdata_dir / "eng.traineddata"
    if not eng_path.is_file():
        raise FileNotFoundError(f"Missing Tesseract data file: {eng_path}")
    tessdata_sha = sha256(eng_path)

    if index_path.exists():
        index_path.unlink()
    index_path.parent.mkdir(parents=True, exist_ok=True)

    start_total = perf_counter()
    ocr_seconds = 0.0
    total_pages = 0
    doc_stats: list[dict[str, Any]] = []
    auto_rotated_pages: list[str] = []

    with sqlite3.connect(index_path) as database:
        database.execute(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        database.execute(
            "CREATE VIRTUAL TABLE pages USING fts5("
            "doc_id UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, heading, "
            "word_count UNINDEXED, image_count UNINDEXED, rotation UNINDEXED, "
            "ocr_quality UNINDEXED, img_area_ratio UNINDEXED, tokenize='porter unicode61')"
        )

        for doc in CAPSTONE_DOCUMENTS:
            pdf_path = pdfs_dir / doc.file
            if not pdf_path.is_file():
                raise FileNotFoundError(f"Missing PDF: {pdf_path}")
            doc_start = perf_counter()
            counts = {"text": 0, "image": 0, "blank": 0}
            with pymupdf.open(pdf_path) as pdf:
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
                                    f"{doc.doc_id}::p{page_num} ({orig_rot}->{best_rot}, q={best_score})"
                                )
                        ocr_seconds += perf_counter() - ocr_start
                        text = best_text
                        ocr_quality = best_score
                        route = "image"

                    compact = compact_page_text(text)
                    if not compact:
                        counts["blank"] += 1
                        continue
                    heading = extract_heading_text(compact, max_lines=6)
                    word_count = len(compact.split())
                    database.execute(
                        "INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            doc.doc_id,
                            page_num,
                            route,
                            compact,
                            doc.issuer,
                            heading,
                            word_count,
                            image_count,
                            best_rot,
                            ocr_quality,
                            img_ratio,
                        ),
                    )
                    counts[route] += 1
            doc_stats.append(
                {
                    "doc_id": doc.doc_id,
                    "file": doc.file,
                    "issuer": doc.issuer,
                    "pages": counts,
                    "index_seconds": round(perf_counter() - doc_start, 3),
                }
            )

        index_seconds = round(perf_counter() - start_total, 3)
        meta = {
            "index_seconds": index_seconds,
            "ocr_seconds": round(ocr_seconds, 3),
            "total_pages": total_pages,
            "tessdata_sha256": tessdata_sha,
            "auto_rotated_pages": auto_rotated_pages,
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


def retrieve_top_k(database: sqlite3.Connection, question: str, k: int = 5) -> list[dict[str, Any]]:
    """Retrieve top-k candidate pages using FTS5 BM25 with issuer and heading prioritization."""
    match = match_query(question)
    if not match:
        return []

    matched_issuers = match_question_issuers(question)
    rows: list[tuple[Any, ...]] = []
    base_cols = (
        "doc_id, page, route, body, issuer, heading, word_count, image_count, "
        "rotation, ocr_quality, img_area_ratio"
    )
    select_cols = f"{base_cols}, bm25(pages, 0, 0, 0, 1.0, 4.0, 1.5) AS score "
    if len(matched_issuers) == 1:
        rows = database.execute(
            f"SELECT {select_cols}"
            "FROM pages WHERE pages MATCH ? AND doc_id = ? "
            "ORDER BY score, doc_id, page LIMIT ?",
            (match, matched_issuers[0], k),
        ).fetchall()

    if not rows:
        rows = database.execute(
            f"SELECT {select_cols}"
            "FROM pages WHERE pages MATCH ? ORDER BY score, doc_id, page LIMIT ?",
            (match, k),
        ).fetchall()

    if len(matched_issuers) == 1:
        promoted_row: tuple[Any, ...] | None = None
        page_ref = re.search(r"\b(?:page|slide)\s+(\d+)\b", question, re.IGNORECASE)
        if page_ref:
            cited_page = int(page_ref.group(1))
            promoted_row = database.execute(
                f"SELECT {base_cols}, -999.0 AS score FROM pages WHERE doc_id = ? AND page = ? LIMIT 1",
                (matched_issuers[0], cited_page),
            ).fetchone()
        else:
            sec_ref = re.search(r"\b(appendix|statement)\s+([ivx]+|\d+)\b", question, re.IGNORECASE)
            if sec_ref:
                sec_pat = re.compile(
                    rf"^(?:{re.escape(sec_ref.group(1))})\s+{re.escape(sec_ref.group(2))}\b",
                    re.IGNORECASE,
                )
                pool = database.execute(
                    f"SELECT {select_cols}"
                    "FROM pages WHERE pages MATCH ? AND doc_id = ? "
                    "ORDER BY score, doc_id, page LIMIT 15",
                    (match, matched_issuers[0]),
                ).fetchall()
                for cand_row in pool:
                    cand_body = str(cand_row[3] or "")
                    cand_heading = str(cand_row[5] or "")
                    if "table of contents" in cand_heading.casefold():
                        continue
                    if any(
                        sec_pat.match(line.strip()) and not re.search(r"\.{3,}", line)
                        for line in cand_body.splitlines()
                    ):
                        promoted_row = cand_row
                        break

        if promoted_row is not None:
            seen = {(promoted_row[0], promoted_row[1])}
            deduped = [promoted_row]
            for row in rows:
                key = (row[0], row[1])
                if key not in seen:
                    seen.add(key)
                    deduped.append(row)
            rows = deduped[:k]

    return [
        {
            "page_id": f"{doc_id}::p{page}",
            "doc_id": doc_id,
            "source": doc_id,
            "page": page,
            "route": route,
            "body": body,
            "issuer": issuer,
            "heading": heading,
            "word_count": word_count,
            "image_count": image_count,
            "rotation": int(rotation),
            "ocr_quality": float(ocr_quality),
            "img_area_ratio": float(img_area_ratio),
            "score": round(float(score), 6),
        }
        for (
            doc_id,
            page,
            route,
            body,
            issuer,
            heading,
            word_count,
            image_count,
            rotation,
            ocr_quality,
            img_area_ratio,
            score,
        ) in rows
    ]


def choose_route(question: str, candidates: list[dict[str, Any]]) -> str:
    """Choose 'visual' for charts or low-confidence/sparse/embedded-raster scans, else 'text'."""
    if not candidates:
        return "text"
    if VISUAL_CUE_PATTERN.search(question):
        return "visual"
    top = candidates[0]
    if top.get("route") == "image":
        ocr_quality = float(top.get("ocr_quality", 0.0))
        image_count = int(top.get("image_count", 0))
        img_area_ratio = float(top.get("img_area_ratio", 1.0))
        if ocr_quality < OCR_VISUAL_ROUTE_THRESHOLD:
            return "visual"
        if image_count == 1 and 0.15 <= img_area_ratio <= 0.80:
            return "visual"
        same_doc = [c for c in candidates[:3] if c.get("doc_id") == top.get("doc_id")]
        if same_doc and all(int(c.get("word_count", 0)) < 60 for c in same_doc):
            return "visual"
    return "text"


class DoclingPageExtractor:
    """Lazy-initialized Docling TableFormer extractor with per-page Markdown cache."""

    def __init__(self, cache_dir: Path, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled and importlib.util.find_spec("docling") is not None
        self._converter: Any = None
        self._init_error: str | None = None

    def _ensure_converter(self) -> Any:
        if self._converter is not None or self._init_error is not None:
            return self._converter
        try:
            from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
            from docling.document_converter import DocumentConverter, PdfFormatOption

            options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
            options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
            options.table_structure_options.mode = TableFormerMode.ACCURATE
            self._converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
            )
        except Exception as exc:  # pragma: no cover - defensive runtime fallback
            self._init_error = str(exc)
        return self._converter

    def extract_page(self, pdf_path: Path, doc_id: str, page_number: int) -> tuple[str | None, float]:
        """Extract single digital PDF page to Markdown via Docling, returning (text, seconds)."""
        if not self.enabled:
            return None, 0.0
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"{doc_id}__p{page_number}.md"
        if cache_file.is_file():
            return cache_file.read_text(encoding="utf-8"), 0.0
        converter = self._ensure_converter()
        if converter is None:
            return None, 0.0
        start = perf_counter()
        try:
            from docling.datamodel.base_models import ConversionStatus

            result = converter.convert(pdf_path, page_range=(page_number, page_number))
            elapsed = perf_counter() - start
            if result.status == ConversionStatus.SUCCESS:
                markdown = result.document.export_to_markdown().strip()
                if markdown:
                    cache_file.write_text(markdown, encoding="utf-8")
                    return markdown, elapsed
        except Exception:  # pragma: no cover - fallback to PyMuPDF text
            return None, perf_counter() - start
        return None, perf_counter() - start


def select_context_pages(candidates: list[dict[str, Any]], max_pages: int = 2) -> list[dict[str, Any]]:
    """Select top-1 page plus up to max_pages-1 additional pages from the same document."""
    if not candidates:
        return []
    primary_doc = candidates[0]["doc_id"]
    selected = [candidates[0]]
    for cand in candidates[1:]:
        if len(selected) >= max_pages:
            break
        if cand["doc_id"] == primary_doc:
            selected.append(cand)
    return selected


def prepare_text_evidence(
    candidates: list[dict[str, Any]],
    pdfs_dir: Path,
    docling: DoclingPageExtractor | None,
) -> tuple[list[dict[str, Any]], float]:
    """Prepare compact PyMuPDF text (or optional Docling Markdown) and OCR on scans."""
    selected = select_context_pages(candidates, max_pages=3)
    doc_files = {doc.doc_id: pdfs_dir / doc.file for doc in CAPSTONE_DOCUMENTS}
    prepared: list[dict[str, Any]] = []
    docling_seconds = 0.0

    for item in selected:
        text = compact_page_text(item["body"])
        parser_used = "tesseract_ocr" if item["route"] == "image" else "pymupdf_text"
        if item["route"] == "text" and docling is not None:
            md, elapsed = docling.extract_page(
                doc_files[item["doc_id"]], item["doc_id"], item["page"]
            )
            docling_seconds += elapsed
            if md:
                text = md
                parser_used = "docling_tableformer"
        prepared.append({**item, "evidence_text": text, "parser_used": parser_used})

    return prepared, round(docling_seconds, 3)


def compute_content_bbox(page: Any) -> Any:
    """Compute a content-tight bounding box from text blocks, images, and non-bg drawings."""
    import pymupdf

    union = pymupdf.Rect()
    for block in page.get_text("blocks"):
        if len(block) >= 5 and str(block[4]).strip():
            union |= pymupdf.Rect(block[:4])

    for img in page.get_images(full=True):
        try:
            bbox = page.get_image_bbox(img)
            if not bbox.is_empty:
                union |= bbox
        except ValueError:
            continue

    page_area_w = page.rect.width * 0.98
    page_area_h = page.rect.height * 0.98
    for drawing in page.get_drawings():
        rect = drawing.get("rect")
        if rect is None or rect.is_empty:
            continue
        if rect.width >= page_area_w and rect.height >= page_area_h:
            continue
        union |= rect

    if union.is_empty:
        return page.rect
    padded = pymupdf.Rect(
        union.x0 - CROP_PADDING_PT,
        union.y0 - CROP_PADDING_PT,
        union.x1 + CROP_PADDING_PT,
        union.y1 + CROP_PADDING_PT,
    )
    clipped = padded & page.rect
    return clipped if not clipped.is_empty else page.rect


def trim_whitespace_pil(
    pil_img: Image.Image, threshold: int = 248, pad_px: int = 24
) -> Image.Image:
    """Trim uniform near-white outer margins in PIL pixel space without clipping rotated slides."""
    mask = pil_img.convert("L").point(lambda p: 0 if p >= threshold else 255)
    bbox = mask.getbbox()
    if bbox is None:
        return pil_img
    x0 = max(0, bbox[0] - pad_px)
    y0 = max(0, bbox[1] - pad_px)
    x1 = min(pil_img.width, bbox[2] + pad_px)
    y1 = min(pil_img.height, bbox[3] + pad_px)
    return pil_img.crop((x0, y0, x1, y1))


def prepare_visual_crops(
    candidates: list[dict[str, Any]],
    pdfs_dir: Path,
    crops_dir: Path,
    question_id: str,
    max_pages: int = 2,
) -> tuple[list[dict[str, Any]], int]:
    """Render upright, pixel-trimmed PNG crops for top candidate pages."""
    import pymupdf

    selected = select_context_pages(candidates, max_pages=max_pages)
    max_dim = 1280 if len(selected) > 1 else MAX_CROP_DIM
    doc_files = {doc.doc_id: pdfs_dir / doc.file for doc in CAPSTONE_DOCUMENTS}
    crops_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[dict[str, Any]] = []
    total_bytes = 0

    for idx, item in enumerate(selected, start=1):
        pdf_path = doc_files[item["doc_id"]]
        use_pil_trim = True
        with pymupdf.open(pdf_path) as pdf:
            page = pdf[item["page"] - 1]
            if item.get("rotation") is not None:
                page.set_rotation(int(item["rotation"]))

            crop_rect = None
            imgs = page.get_images(full=True)
            if item.get("route") == "image" and len(imgs) == 1:
                try:
                    img_bbox = page.get_image_bbox(imgs[0])
                    page_area = max(1.0, float(page.rect.width * page.rect.height))
                    ratio = float(img_bbox.width * img_bbox.height) / page_area
                    if 0.15 <= ratio <= 0.80:
                        padded = pymupdf.Rect(
                            img_bbox.x0 - CROP_PADDING_PT,
                            img_bbox.y0 - CROP_PADDING_PT,
                            img_bbox.x1 + CROP_PADDING_PT,
                            img_bbox.y1 + CROP_PADDING_PT,
                        )
                        clipped = padded & page.rect
                        if not clipped.is_empty:
                            crop_rect = clipped
                            use_pil_trim = False
                except ValueError:
                    crop_rect = None

            pix = (
                page.get_pixmap(clip=crop_rect, dpi=CROP_DPI, alpha=False)
                if crop_rect is not None
                else page.get_pixmap(dpi=CROP_DPI, alpha=False)
            )
            raw_png = pix.tobytes("png")
        with Image.open(io.BytesIO(raw_png)) as pil_img:
            if use_pil_trim:
                pil_img = trim_whitespace_pil(pil_img)
            width, height = pil_img.size
            if max(width, height) > max_dim:
                scale = max_dim / float(max(width, height))
                new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
                pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
            out_path = crops_dir / f"{question_id}_E{idx}_{item['doc_id']}_p{item['page']}.png"
            pil_img.save(out_path, format="PNG")
            final_size = pil_img.size
        png_bytes = out_path.read_bytes()
        total_bytes += len(png_bytes)
        prepared.append(
            {
                **item,
                "crop_path": str(out_path),
                "crop_size": list(final_size),
                "crop_bytes": len(png_bytes),
                "image_b64": base64.b64encode(png_bytes).decode("ascii"),
            }
        )
    return prepared, total_bytes


def post_ollama_chat(payload: dict[str, Any]) -> dict[str, Any]:
    """Call local Ollama /api/chat bypassing system HTTP(S) proxy env vars."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=300) as response:
        return json.load(response)


def get_gpu_vram_mb() -> int | None:
    """Query used GPU VRAM in MiB via nvidia-smi, returning None if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].strip()
        return int(first)
    except Exception:
        return None


def get_process_ram_mb() -> float:
    """Return current process RSS in MiB."""
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)


def sample_vram_during_call(
    fn: Callable[..., Any],
    *args: Any,
    interval_s: float = 0.5,
    **kwargs: Any,
) -> tuple[Any, int]:
    """Execute fn while polling active GPU VRAM in a daemon thread, returning (result, peak_mb)."""
    peak_box = [get_gpu_vram_mb() or 0]
    stop_event = threading.Event()

    def _poll() -> None:
        while not stop_event.wait(interval_s):
            vram = get_gpu_vram_mb()
            if vram is not None and vram > peak_box[0]:
                peak_box[0] = vram

    thread = threading.Thread(target=_poll, daemon=True)
    thread.start()
    try:
        result = fn(*args, **kwargs)
    finally:
        stop_event.set()
        thread.join(timeout=2.0)
        end_vram = get_gpu_vram_mb()
        if end_vram is not None and end_vram > peak_box[0]:
            peak_box[0] = end_vram
    return result, peak_box[0]


def parse_verified_response(reply: str, evidence: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Parse JSON QA reply and verify citation IDs (supporting either list or string IDs)."""
    try:
        fields = json.loads(reply)
    except ValueError:
        return {"status": "invalid_response"}
    if not isinstance(fields, dict) or not isinstance(fields.get("answer"), str):
        return {"status": "invalid_response"}
    answer = fields["answer"].strip()
    if answer == "NOT_COVERED":
        return {"status": "NOT_COVERED"}

    raw_ids = fields["evidence_ids"] if "evidence_ids" in fields else fields.get("evidence_id")
    if isinstance(raw_ids, str):
        stripped = raw_ids.strip()
        ids = [stripped] if stripped else []
    elif isinstance(raw_ids, list):
        if any(not isinstance(item, str) for item in raw_ids):
            return {"status": "invalid_citation"}
        ids = [item.strip() for item in raw_ids if item.strip()]
    else:
        return {"status": "invalid_citation"}

    if not answer or not ids or any(eid not in evidence for eid in ids):
        return {"status": "invalid_citation"}

    return {
        "status": "answered",
        "answer": answer,
        "citations": [
            {"source": evidence[eid]["source"], "page": evidence[eid]["page"]}
            for eid in dict.fromkeys(ids)
        ],
    }


def needs_thinking(question: str) -> bool:
    """Return True when the question involves multi-step analysis, tables, or math."""
    return bool(THINKING_CUE_PATTERN.search(question))


def is_calculation_question(question: str) -> bool:
    """Return True when the question requests explicit numeric calculations."""
    return bool(CALCULATION_CUE_PATTERN.search(question))


def is_extremum_question(question: str) -> bool:
    """Return True when the question asks which item/year has the highest or lowest value."""
    return (
        bool(EXTREMUM_CUE_PATTERN.search(question))
        and not is_calculation_question(question)
        and not bool(VISUAL_CUE_PATTERN.search(question))
    )


_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def safe_eval_arithmetic(expr: str, variables: dict[str, float]) -> float:
    """Safely evaluate basic arithmetic (+, -, *, /) over named numeric inputs via AST."""
    if not expr or not expr.strip():
        raise ValueError("Empty arithmetic expression")
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported constant: {node.value!r}")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"Unknown variable: {node.id}")
            return float(variables[node.id])
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0.0:
                raise ValueError("Division by zero")
            return op_fn(left, right)
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _eval(tree)


def ask_text_model(
    question: str,
    evidence_pages: list[dict[str, Any]],
    model: str = "qwen3:4b",
    keep_alive: int | str = 0,
    force_think: bool | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Run text-route QA against local Ollama with optional selective thinking and verify citations."""
    evidence = {f"E{i}": page for i, page in enumerate(evidence_pages, start=1)}
    think = (enable_thinking and needs_thinking(question)) if force_think is None else force_think
    prompt = (
        "Answer the question strictly using ONLY the supplied source pages. "
        "Search ALL supplied evidence pages (E1, E2, E3) carefully from top to bottom before "
        "concluding anything is missing—the exact table or period may appear on E2 or E3 even "
        "if E1 only covers a partial period. "
        "Return 'NOT_COVERED' in answer and an empty evidence_ids list [] ONLY when the "
        "requested company/organization, specific requested fiscal year/period/date "
        "(for example, asking for FY2025 when the pages only cover FY2024), or requested "
        "metric is genuinely absent from all supplied pages. "
        "Do NOT refuse due to minor phrasing differences (such as FY2024 vs Year Ended "
        "December 31, 2024), 1-2 letter OCR typos (such as MDP for MDF), or undated company "
        "overview pages when the matching company and facts are clearly present. "
        "Include all requested figures, dates, names, units, currency, scale, and signs. "
        "Return JSON with fields 'answer' (string) and 'evidence_ids' (array of "
        "evidence IDs such as ['E1']).\n\n"
        f"Question: {question}"
    )
    for eid, page in evidence.items():
        prompt += (
            f"\n\nEvidence ID: {eid} (Document: {page['doc_id']}, Page: {page['page']}, "
            f"Parser: {page['parser_used']})\n{page['evidence_text']}"
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["answer", "evidence_ids"],
        },
        "think": think,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "num_ctx": 4096},
    }
    started = perf_counter()
    record: dict[str, Any] = {
        "model": model,
        "think_enabled": think,
        "parsers": [p["parser_used"] for p in evidence_pages],
        "evidence_pages": [p["page_id"] for p in evidence_pages],
    }
    try:
        raw, peak_vram = sample_vram_during_call(post_ollama_chat, payload)
        record["peak_vram_mb"] = peak_vram
        record["eval_duration_s"] = round(raw.get("eval_duration", 0) / 1e9, 3)
        record.update(parse_verified_response(raw["message"]["content"], evidence))
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        record.update(status="blocked", error=str(exc))
    record["latency_s"] = round(perf_counter() - started, 3)
    return record


def _format_calc_value(value: float, unit: str) -> str:
    """Format a computed numeric value cleanly according to its unit string."""
    unit_clean = unit.strip()
    if "%" in unit_clean or "percent" in unit_clean.casefold():
        return f"{value:.2f}%"
    if abs(value - round(value)) < 1e-6:
        num_str = f"{int(round(value)):,}"
    else:
        num_str = f"{value:,.2f}"
    return f"{num_str} {unit_clean}".strip() if unit_clean else num_str


def run_calculation_qa(
    question: str,
    evidence_pages: list[dict[str, Any]],
    model: str = "qwen3:4b",
    keep_alive: int | str = 0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """2-step Extract-then-Compute QA: LLM extracts JSON inputs/formulas, Python computes math."""
    evidence = {f"E{i}": page for i, page in enumerate(evidence_pages, start=1)}
    prompt = (
        "Extract the exact raw numeric inputs and arithmetic expressions needed to answer the "
        "question using ONLY the supplied source pages. Do NOT compute the final results "
        "yourself—instead provide named input variables and Python-style arithmetic formulas "
        "(using ONLY +, -, *, /, parentheses, numeric constants such as 100, and the exact "
        "variable names you listed in inputs). "
        "Check all supplied pages (E1, E2, E3) carefully and prefer E1 when it contains the "
        "requested statement. Match the exact line item (for example Services net sales, NOT "
        "Net income) and exact fiscal period/column (for example Twelve Months Ended, NOT "
        "Three Months Ended). "
        "Use exact raw numbers as printed in the table—do NOT multiply by 1,000 or 1,000,000; "
        "record the printed scale (such as 'USD in millions', 'USD in thousands', or 'Rupees') "
        "in unit_note. All inputs in a formula must share the same scale. "
        "For ANY percentage output (unit: '%'), ALWAYS multiply the ratio by 100 in expr, e.g. "
        "(part / total) * 100 or ((new_val - old_val) / old_val) * 100. "
        "When the question asks for an expense split, share breakdown, or 'A versus B' "
        "comparison, include a separate percentage computation entry for EACH component (for "
        "example, one '%' entry for A's share of total AND one '%' entry for B's share of total). "
        "Set not_covered=true ONLY if the company, requested fiscal year, or required figures "
        "are genuinely missing from all supplied pages (do not refuse for 1-2 letter OCR typos "
        "such as MDP for MDF). "
        "Return JSON with fields: 'not_covered' (bool), 'unit_note' (string), "
        "'inputs' (array of {name, value}), 'computations' (array of {label, expr, unit}), "
        "and 'evidence_ids' (array such as ['E1']).\n\n"
        f"Question: {question}"
    )
    for eid, page in evidence.items():
        prompt += (
            f"\n\nEvidence ID: {eid} (Document: {page['doc_id']}, Page: {page['page']}, "
            f"Parser: {page['parser_used']})\n{page['evidence_text']}"
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": {
            "type": "object",
            "properties": {
                "not_covered": {"type": "boolean"},
                "unit_note": {"type": "string"},
                "inputs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "value": {"type": "number"},
                        },
                        "required": ["name", "value"],
                    },
                },
                "computations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "expr": {"type": "string"},
                            "unit": {"type": "string"},
                        },
                        "required": ["label", "expr", "unit"],
                    },
                },
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["not_covered", "unit_note", "inputs", "computations", "evidence_ids"],
        },
        "think": enable_thinking,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "num_ctx": 4096},
    }

    started = perf_counter()
    step_a_vram = 0
    try:
        raw, step_a_vram = sample_vram_during_call(post_ollama_chat, payload)
        eval_s = round(raw.get("eval_duration", 0) / 1e9, 3)
        fields = json.loads(raw["message"]["content"])
        if not isinstance(fields, dict):
            raise ValueError("Calculation extraction was not a JSON object")

        if fields.get("not_covered") is True:
            return {
                "model": model,
                "think_enabled": enable_thinking,
                "used_calculator": True,
                "parsers": [p["parser_used"] for p in evidence_pages],
                "evidence_pages": [p["page_id"] for p in evidence_pages],
                "peak_vram_mb": step_a_vram,
                "eval_duration_s": eval_s,
                "status": "NOT_COVERED",
                "latency_s": round(perf_counter() - started, 3),
            }

        raw_ids = fields.get("evidence_ids")
        if not isinstance(raw_ids, list) or not raw_ids or any(
            not isinstance(eid, str) or eid.strip() not in evidence for eid in raw_ids
        ):
            raise ValueError("Invalid evidence_ids in calculation extraction")
        citations = [
            {"source": evidence[eid.strip()]["source"], "page": evidence[eid.strip()]["page"]}
            for eid in dict.fromkeys(raw_ids)
        ]

        raw_inputs = fields.get("inputs")
        variables: dict[str, float] = {}
        if isinstance(raw_inputs, dict):
            for k, v in raw_inputs.items():
                if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    variables[k.strip()] = float(v)
        elif isinstance(raw_inputs, list):
            for entry in raw_inputs:
                if (
                    isinstance(entry, dict)
                    and isinstance(entry.get("name"), str)
                    and isinstance(entry.get("value"), (int, float))
                    and not isinstance(entry.get("value"), bool)
                ):
                    variables[entry["name"].strip()] = float(entry["value"])
        else:
            raise ValueError("Invalid inputs format")

        computations = fields.get("computations")
        if not isinstance(computations, list) or not computations:
            raise ValueError("No computations extracted")

        trace_comps: list[dict[str, Any]] = []
        parts: list[str] = []
        for comp in computations:
            if not isinstance(comp, dict):
                raise ValueError("Malformed computation entry")
            label = str(comp.get("label", "")).strip()
            expr = str(comp.get("expr", "")).strip()
            unit = str(comp.get("unit", "")).strip()
            result = safe_eval_arithmetic(expr, variables)
            if (
                ("%" in unit or "percent" in unit.casefold())
                and "/" in expr
                and "100" not in expr
                and 0.0 < abs(result) <= 1.0
            ):
                result *= 100.0
            formatted = _format_calc_value(result, unit)
            trace_comps.append(
                {
                    "label": label,
                    "expr": expr,
                    "unit": unit,
                    "result": round(result, 6),
                    "formatted": formatted,
                }
            )
            parts.append(f"{label}: {formatted} ({expr})")

        unit_note = str(fields.get("unit_note", "")).strip()
        inputs_summary = ", ".join(
            f"{k}={int(v):,}" if abs(v - round(v)) < 1e-6 else f"{k}={v:,.2f}"
            for k, v in variables.items()
        )
        answer_bits = parts + ([f"Inputs: {inputs_summary}"] if inputs_summary else [])
        if unit_note:
            answer_bits.append(f"Scale: {unit_note}")

        return {
            "model": model,
            "think_enabled": enable_thinking,
            "used_calculator": True,
            "parsers": [p["parser_used"] for p in evidence_pages],
            "evidence_pages": [p["page_id"] for p in evidence_pages],
            "peak_vram_mb": step_a_vram,
            "eval_duration_s": eval_s,
            "status": "answered",
            "answer": "; ".join(answer_bits),
            "citations": citations,
            "calculator_trace": {
                "unit_note": unit_note,
                "inputs": variables,
                "computations": trace_comps,
            },
            "latency_s": round(perf_counter() - started, 3),
        }
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        fallback = ask_text_model(
            question,
            evidence_pages,
            model=model,
            keep_alive=keep_alive,
            force_think=False,
        )
        fallback["calculator_fallback_reason"] = str(exc)
        fallback["peak_vram_mb"] = max(int(fallback.get("peak_vram_mb") or 0), step_a_vram)
        fallback["latency_s"] = round(perf_counter() - started, 3)
        return fallback


def run_extremum_qa(
    question: str,
    evidence_pages: list[dict[str, Any]],
    model: str = "qwen3:4b",
    keep_alive: int | str = 0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """2-step Extract-then-Compare QA: LLM extracts labeled series JSON, Python finds max/min."""
    evidence = {f"E{i}": page for i, page in enumerate(evidence_pages, start=1)}
    prompt = (
        "Scan ALL supplied source pages (E1, E2, E3) carefully from top to bottom for the "
        "exact requested metric row across all requested periods/years/items. "
        "Do NOT pick the winning year/item yourself—instead extract EVERY period/label and its "
        "exact raw numeric value for that metric row into the records array. "
        "Set not_covered=true ONLY if the company, metric row, or period range is genuinely "
        "missing from ALL supplied pages. "
        "Return JSON with fields: 'not_covered' (bool), 'metric' (string), 'unit' (string, "
        "for example '$' or 'USD' or '%'), 'direction' ('max' or 'min'), "
        "'records' (array of {label, value}), and 'evidence_ids' (array such as ['E2']).\n\n"
        f"Question: {question}"
    )
    for eid, page in evidence.items():
        prompt += (
            f"\n\nEvidence ID: {eid} (Document: {page['doc_id']}, Page: {page['page']}, "
            f"Parser: {page['parser_used']})\n{page['evidence_text']}"
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "format": {
            "type": "object",
            "properties": {
                "not_covered": {"type": "boolean"},
                "metric": {"type": "string"},
                "unit": {"type": "string"},
                "direction": {"type": "string"},
                "records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "value": {"type": "number"},
                        },
                        "required": ["label", "value"],
                    },
                },
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["not_covered", "metric", "unit", "direction", "records", "evidence_ids"],
        },
        "think": enable_thinking,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "num_ctx": 4096},
    }

    started = perf_counter()
    step_a_vram = 0
    try:
        raw, step_a_vram = sample_vram_during_call(post_ollama_chat, payload)
        eval_s = round(raw.get("eval_duration", 0) / 1e9, 3)
        fields = json.loads(raw["message"]["content"])
        if not isinstance(fields, dict):
            raise ValueError("Extremum extraction was not a JSON object")

        if fields.get("not_covered") is True:
            return {
                "model": model,
                "think_enabled": enable_thinking,
                "used_extremum_comparator": True,
                "parsers": [p["parser_used"] for p in evidence_pages],
                "evidence_pages": [p["page_id"] for p in evidence_pages],
                "peak_vram_mb": step_a_vram,
                "eval_duration_s": eval_s,
                "status": "NOT_COVERED",
                "latency_s": round(perf_counter() - started, 3),
            }

        raw_ids = fields.get("evidence_ids")
        if not isinstance(raw_ids, list) or not raw_ids or any(
            not isinstance(eid, str) or eid.strip() not in evidence for eid in raw_ids
        ):
            raise ValueError("Invalid evidence_ids in extremum extraction")
        citations = [
            {"source": evidence[eid.strip()]["source"], "page": evidence[eid.strip()]["page"]}
            for eid in dict.fromkeys(raw_ids)
        ]

        raw_records = fields.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("Invalid records list in extremum extraction")
        valid_records: list[dict[str, Any]] = []
        for entry in raw_records:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("label"), str)
                and entry["label"].strip()
                and isinstance(entry.get("value"), (int, float))
                and not isinstance(entry.get("value"), bool)
            ):
                valid_records.append(
                    {"label": entry["label"].strip(), "value": float(entry["value"])}
                )
        if len(valid_records) < 2:
            raise ValueError("Need at least 2 records to compare extremum")

        want_min = (
            str(fields.get("direction", "max")).strip().casefold()
            in {"min", "lowest", "smallest", "minimum"}
            or bool(re.search(r"\b(?:lowest|smallest|minimum)\b", question, re.IGNORECASE))
        )
        winner = (
            min(valid_records, key=lambda r: r["value"])
            if want_min
            else max(valid_records, key=lambda r: r["value"])
        )
        unit = str(fields.get("unit", "")).strip()
        metric = str(fields.get("metric", "")).strip() or "Value"

        def _fmt_val(val: float) -> str:
            if unit in {"$", "USD", "dollars", "dollar"}:
                return f"${int(round(val)):,}" if abs(val - round(val)) < 1e-6 else f"${val:,.2f}"
            return _format_calc_value(val, unit)

        series_str = ", ".join(f"{r['label']}: {_fmt_val(r['value'])}" for r in valid_records)
        kind_word = "lowest" if want_min else "highest"
        answer = (
            f"{winner['label']} had the {kind_word} {metric} at {_fmt_val(winner['value'])} "
            f"(extracted series: {series_str})"
        )
        return {
            "model": model,
            "think_enabled": enable_thinking,
            "used_extremum_comparator": True,
            "parsers": [p["parser_used"] for p in evidence_pages],
            "evidence_pages": [p["page_id"] for p in evidence_pages],
            "peak_vram_mb": step_a_vram,
            "eval_duration_s": eval_s,
            "status": "answered",
            "answer": answer,
            "citations": citations,
            "extremum_trace": {
                "metric": metric,
                "unit": unit,
                "direction": "min" if want_min else "max",
                "winner": winner,
                "records": valid_records,
            },
            "latency_s": round(perf_counter() - started, 3),
        }
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        fallback = ask_text_model(
            question,
            evidence_pages,
            model=model,
            keep_alive=keep_alive,
            force_think=False,
        )
        fallback["extremum_fallback_reason"] = str(exc)
        fallback["peak_vram_mb"] = max(int(fallback.get("peak_vram_mb") or 0), step_a_vram)
        fallback["latency_s"] = round(perf_counter() - started, 3)
        return fallback


def ask_vlm_model(
    question: str,
    crop_pages: list[dict[str, Any]],
    model: str = "qwen2.5vl:3b",
    keep_alive: int | str = 0,
) -> dict[str, Any]:
    """Run visual-crop QA against local Ollama VLM and verify citations."""
    evidence = {f"E{i}": page for i, page in enumerate(crop_pages, start=1)}
    image_labels = ", ".join(
        f"{eid}={page['doc_id']} (Issuer: {page.get('issuer', 'unknown')}, p.{page['page']})"
        for eid, page in evidence.items()
    )
    single_image = len(crop_pages) == 1
    cite_field = "evidence_id" if single_image else "evidence_ids"
    cite_instruction = (
        "'evidence_id' (string such as 'E1', or '' if NOT_COVERED)"
        if single_image
        else "'evidence_ids' (array such as ['E1'], or [] if NOT_COVERED)"
    )
    prompt = (
        "Answer the question strictly using ONLY the supplied cropped page image(s) and their "
        "auxiliary extracted page text (if provided below). "
        f"Image order: {image_labels}. "
        "Verify fiscal year/period/date carefully: if a specific fiscal year or date is "
        "requested (for example FY2025 or August 31, 2025) and the supplied page(s) only cover "
        "an earlier year (such as FY2024 or August 31, 2024), or if the requested company or "
        "metric is absent, return 'NOT_COVERED' in answer and an empty citation. Do NOT guess or "
        "invent values. Read all chart labels, legend colors, bar/slice values, table rows, "
        "currency, and scale carefully. Note accounting convention: numbers in parentheses such "
        "as (7)% or $(99,406) represent negative values—preserve the negative sign or "
        "parentheses, and distinguish individual monthly bars from quarterly averages. "
        "Cross-check exact numbers, companion summary tables, and row labels using any "
        "auxiliary extracted text below. Return JSON with fields 'answer' (string) and "
        f"{cite_instruction}.\n\n"
        f"Question: {question}"
    )
    for eid, page in evidence.items():
        if (
            int(page.get("word_count", 0)) >= 20
            and float(page.get("ocr_quality", 1.0)) >= 0.35
            and page.get("body")
        ):
            aux = compact_page_text(str(page["body"]))[:2200]
            prompt += (
                f"\n\nAuxiliary extracted text for {eid} "
                f"({page['doc_id']} p.{page['page']}):\n{aux}"
            )
    schema_props: dict[str, Any] = {
        "answer": {"type": "string"},
        cite_field: (
            {"type": "string"}
            if single_image
            else {"type": "array", "items": {"type": "string"}}
        ),
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [page["image_b64"] for page in crop_pages],
            }
        ],
        "format": {
            "type": "object",
            "properties": schema_props,
            "required": ["answer", cite_field],
        },
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    started = perf_counter()
    record: dict[str, Any] = {
        "model": model,
        "crop_sizes": [p["crop_size"] for p in crop_pages],
        "evidence_pages": [p["page_id"] for p in crop_pages],
    }
    try:
        raw, peak_vram = sample_vram_during_call(post_ollama_chat, payload)
        record["peak_vram_mb"] = peak_vram
        record["eval_duration_s"] = round(raw.get("eval_duration", 0) / 1e9, 3)
        record.update(parse_verified_response(raw["message"]["content"], evidence))
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        record.update(status="blocked", error=str(exc))
    record["latency_s"] = round(perf_counter() - started, 3)
    return record


def compute_retrieval_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Hit@1, Hit@5, Recall@5, MRR overall and per category on answerable questions."""
    answerable = [r for r in records if r["expected_page_ids"]]
    categories: dict[str, list[dict[str, Any]]] = {}
    for row in answerable:
        categories.setdefault(row["category"], []).append(row)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"count": 0, "hit_at_1": 0.0, "hit_at_5": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
        hit1 = 0
        hit5 = 0
        recall_sum = 0.0
        mrr_sum = 0.0
        for item in items:
            expected = set(item["expected_page_ids"])
            retrieved = [c["page_id"] for c in item["candidates"][:5]]
            if retrieved and retrieved[0] in expected:
                hit1 += 1
            matched = expected.intersection(retrieved)
            if matched:
                hit5 += 1
            recall_sum += len(matched) / len(expected)
            rr = 0.0
            for rank_idx, pid in enumerate(retrieved, start=1):
                if pid in expected:
                    rr = 1.0 / rank_idx
                    break
            mrr_sum += rr
        n = len(items)
        return {
            "count": n,
            "hit_at_1_count": hit1,
            "hit_at_5_count": hit5,
            "hit_at_1": round(hit1 / n, 4),
            "hit_at_5": round(hit5 / n, 4),
            "recall_at_5": round(recall_sum / n, 4),
            "mrr": round(mrr_sum / n, 4),
        }

    return {
        "overall": _agg(answerable),
        "by_category": {cat: _agg(items) for cat, items in categories.items()},
    }


def compute_refusal_metrics(records: list[dict[str, Any]], track_key: str) -> dict[str, Any]:
    """Compute out-of-scope NOT_COVERED refusal rate for a given QA track."""
    oos = [r for r in records if r["category"] == "out_of_scope"]
    if not oos:
        return {"count": 0, "refused": 0, "refusal_rate": 0.0}
    refused = sum(1 for r in oos if r.get(track_key, {}).get("status") == "NOT_COVERED")
    return {
        "count": len(oos),
        "refused": refused,
        "refusal_rate": round(refused / len(oos), 4),
    }


def render_report_md(records: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    """Generate a human-auditable Markdown report comparing Text, Visual, and Routed tracks."""
    ret = summary["retrieval"]["overall"]
    by_track = summary["hardware"].get("peak_vram_by_track", {})
    auto_rot = summary["index"].get("auto_rotated_pages") or []
    lines = [
        "# Story 1 Capstone 450-Page / 24-Question Benchmark Report",
        "",
        f"- **Index time:** {summary['index']['index_seconds']} s "
        f"(OCR: {summary['index']['ocr_seconds']} s, "
        f"Pages: {summary['index']['total_pages']}, "
        f"SQLite size: {round(summary['index']['index_disk_bytes'] / (1024 * 1024), 2)} MB"
        f"{', Auto-rotated: ' + ', '.join(auto_rot) if auto_rot else ''})",
        f"- **Retrieval (20 answerable):** Hit@1 = `{ret.get('hit_at_1_count', 0)}/{ret['count']}` "
        f"({ret['hit_at_1']:.1%}), Hit@5 = `{ret.get('hit_at_5_count', 0)}/{ret['count']}` "
        f"({ret['hit_at_5']:.1%}), Recall@5 = {ret['recall_at_5']:.1%}, MRR = `{ret['mrr']:.3f}`",
        f"- **Peak VRAM:** {summary['hardware'].get('peak_vram_mb')} MiB "
        f"(Text: {by_track.get('text_mb', 0)} MiB, Visual: {by_track.get('visual_mb', 0)} MiB) · "
        f"**Peak Process RAM:** {summary['hardware'].get('peak_ram_mb')} MiB",
        "",
        "## Per-Question Responses",
        "",
        "| ID | Category | Expected Pages | Top-3 Retrieved | Route | Text (`qwen3:4b`) | Visual Crop (`qwen2.5vl:3b`) | Expected Answer |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for rec in records:
        top3 = ", ".join(c["page_id"] for c in rec["candidates"][:3]) or "—"
        exp_pages = ", ".join(rec["expected_page_ids"]) or "—"
        text_res = rec.get("text_result", {})
        vis_res = rec.get("visual_result", {})
        t_str = (
            text_res.get("answer", text_res.get("status", "—"))
            if text_res.get("status") == "answered"
            else f"{text_res.get('status', '—')} ({text_res.get('reason', '')})"
        )
        v_str = (
            vis_res.get("answer", vis_res.get("status", "—"))
            if vis_res.get("status") == "answered"
            else f"{vis_res.get('status', '—')} ({vis_res.get('reason', '')})"
        )
        t_clean = str(t_str).replace("|", "\\|").replace("\n", " ")
        v_clean = str(v_str).replace("|", "\\|").replace("\n", " ")
        exp_clean = str(rec["expected_answer"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {rec['id']} | {rec['category']} | {exp_pages} | {top3} | "
            f"{rec.get('chosen_route', '—')} | {t_clean} | {v_clean} | {exp_clean} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> Path:
    """Execute the full Capstone 450-page / 24-question benchmark and write artifacts."""
    questions = json.loads(args.questions.read_bytes())
    if args.question:
        questions = [q for q in questions if q["id"] == args.question]
        if not questions:
            raise ValueError(f"Unknown question ID: {args.question}")

    started = datetime.now(UTC)
    run_dir = args.output_dir or (
        RESULTS_DIR / f"{started:%Y%m%dT%H%M%SZ}-capstone-450p"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    index_path = run_dir / "index.sqlite"

    peak_ram_mb = get_process_ram_mb()
    peak_vram_mb = get_gpu_vram_mb() or 0

    def _sample_hw() -> None:
        nonlocal peak_ram_mb, peak_vram_mb
        peak_ram_mb = max(peak_ram_mb, get_process_ram_mb())
        vram = get_gpu_vram_mb()
        if vram is not None:
            peak_vram_mb = max(peak_vram_mb, vram)

    if args.reuse_index:
        src_idx = args.reuse_index.resolve()
        if not src_idx.is_file():
            raise FileNotFoundError(f"Index not found: {src_idx}")
        if src_idx != index_path.resolve():
            index_path.write_bytes(src_idx.read_bytes())
        index_meta = load_index_meta(index_path)
    else:
        index_meta = build_index(args.pdfs_dir, args.tessdata_dir, index_path)
    _sample_hw()

    docling = (
        DoclingPageExtractor(cache_dir=run_dir / "docling_cache", enabled=True)
        if (args.use_docling and not args.no_docling and not args.retrieve_only)
        else None
    )

    records: list[dict[str, Any]] = []
    total_docling_seconds = 0.0
    total_crop_bytes = 0
    text_tasks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    visual_tasks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    with sqlite3.connect(index_path) as database:
        for q in questions:
            ret_start = perf_counter()
            oos, oos_reason = check_out_of_scope(database, q["question"])
            candidates = retrieve_top_k(database, q["question"], k=5)
            ret_seconds = round(perf_counter() - ret_start, 6)
            chosen_route = choose_route(q["question"], candidates)

            rec: dict[str, Any] = {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_page_ids": q["expected_page_ids"],
                "expected_answer": q["expected_answer"],
                "out_of_scope_gate": {"blocked": oos, "reason": oos_reason},
                "chosen_route": chosen_route,
                "retrieval_seconds": ret_seconds,
                "candidates": [
                    {k: v for k, v in cand.items() if k not in {"body", "heading"}}
                    for cand in candidates
                ],
            }
            records.append(rec)

            if args.retrieve_only:
                continue
            if oos:
                blocked_res = {"status": "NOT_COVERED", "reason": oos_reason, "latency_s": 0.0}
                rec["text_result"] = dict(blocked_res)
                rec["visual_result"] = dict(blocked_res)
                continue
            if not candidates:
                empty_res = {"status": "NOT_COVERED", "reason": "no_candidates", "latency_s": 0.0}
                rec["text_result"] = dict(empty_res)
                rec["visual_result"] = dict(empty_res)
                continue

            text_ev, d_secs = prepare_text_evidence(candidates, args.pdfs_dir, docling)
            total_docling_seconds += d_secs
            text_tasks.append((rec, text_ev))

            crop_max_pages = 1 if chosen_route == "visual" else 2
            crop_ev, crop_bytes = prepare_visual_crops(
                candidates,
                args.pdfs_dir,
                run_dir / "crops",
                q["id"],
                max_pages=crop_max_pages,
            )
            total_crop_bytes += crop_bytes
            visual_tasks.append((rec, crop_ev))
            _sample_hw()

    peak_text_vram = 0
    peak_visual_vram = 0
    if not args.retrieve_only:
        # Batch Text route calls first, then Visual route calls, to avoid 48 GPU model swaps.
        for idx, (rec, text_ev) in enumerate(text_tasks):
            use_calc = is_calculation_question(rec["question"])
            use_extr = not use_calc and is_extremum_question(rec["question"])
            tag = "CALC" if use_calc else ("EXTR" if use_extr else "TEXT")
            ka: int | str = 0 if idx == len(text_tasks) - 1 else "2m"
            print(f"[{tag} {args.text_model}] {rec['id']} ...", flush=True)
            if use_calc:
                res = run_calculation_qa(
                    rec["question"],
                    text_ev,
                    model=args.text_model,
                    keep_alive=ka,
                    enable_thinking=args.enable_thinking,
                )
            elif use_extr:
                res = run_extremum_qa(
                    rec["question"],
                    text_ev,
                    model=args.text_model,
                    keep_alive=ka,
                    enable_thinking=args.enable_thinking,
                )
            else:
                res = ask_text_model(
                    rec["question"],
                    text_ev,
                    model=args.text_model,
                    keep_alive=ka,
                    enable_thinking=args.enable_thinking,
                )
            rec["text_result"] = res
            call_vram = int(res.get("peak_vram_mb") or 0)
            peak_text_vram = max(peak_text_vram, call_vram)
            peak_vram_mb = max(peak_vram_mb, call_vram)
            _sample_hw()

        for idx, (rec, crop_ev) in enumerate(visual_tasks):
            ka = 0 if idx == len(visual_tasks) - 1 else "2m"
            print(f"[VLM  {args.vlm_model}] {rec['id']} ...", flush=True)
            res = ask_vlm_model(
                rec["question"], crop_ev, model=args.vlm_model, keep_alive=ka
            )
            rec["visual_result"] = res
            call_vram = int(res.get("peak_vram_mb") or 0)
            peak_visual_vram = max(peak_visual_vram, call_vram)
            peak_vram_mb = max(peak_vram_mb, call_vram)
            _sample_hw()

        for rec in records:
            route_key = "visual_result" if rec["chosen_route"] == "visual" else "text_result"
            rec["routed_result"] = rec.get(route_key, {})

    responses_path = run_dir / "responses.jsonl"
    with responses_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _avg_latency(track_key: str) -> float:
        vals = [
            r[track_key]["latency_s"] + r["retrieval_seconds"]
            for r in records
            if track_key in r and "latency_s" in r[track_key]
        ]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    summary: dict[str, Any] = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "retrieve_only": args.retrieve_only,
        "text_model": args.text_model,
        "vlm_model": args.vlm_model,
        "docling_enabled": bool(docling and docling.enabled),
        "docling_seconds": round(total_docling_seconds, 3),
        "crops_disk_bytes": total_crop_bytes,
        "index": index_meta,
        "retrieval": compute_retrieval_metrics(records),
        "refusal": {
            "text": compute_refusal_metrics(records, "text_result"),
            "visual": compute_refusal_metrics(records, "visual_result"),
            "routed": compute_refusal_metrics(records, "routed_result"),
        },
        "latency_avg_s": {
            "retrieval": round(
                sum(r["retrieval_seconds"] for r in records) / max(1, len(records)), 4
            ),
            "text": _avg_latency("text_result"),
            "visual": _avg_latency("visual_result"),
            "routed": _avg_latency("routed_result"),
        },
        "hardware": {
            "peak_vram_mb": peak_vram_mb,
            "peak_vram_by_track": {
                "text_mb": peak_text_vram,
                "visual_mb": peak_visual_vram,
            },
            "peak_ram_mb": peak_ram_mb,
        },
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "report.md").write_text(
        render_report_md(records, summary), encoding="utf-8"
    )
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdfs-dir", type=Path, default=PDFS_DIR)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--tessdata-dir", type=Path, default=TESSDATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reuse-index", type=Path)
    parser.add_argument("--text-model", default="qwen3:4b")
    parser.add_argument("--vlm-model", default="qwen2.5vl:3b")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable qwen3 thinking mode on complex/calculation queries (recommended >=6 GB VRAM)",
    )
    parser.add_argument(
        "--use-docling",
        action="store_true",
        help="Opt-in to Docling TableFormer extraction on digital pages (requires cached weights)",
    )
    parser.add_argument("--no-docling", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--question", help="Run only one question ID (e.g. Q01)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_dir = run_benchmark(parse_args(argv))
    print(f"Capstone benchmark complete: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
