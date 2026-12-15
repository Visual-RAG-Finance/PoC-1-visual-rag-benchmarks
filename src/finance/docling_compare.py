"""E3: Compare native Docling TableFormer extraction vs. PyMuPDF/Tesseract."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from decimal import Decimal
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.config import OCR_SHA256, sha256
from src.finance.types import (
    extract_currencies,
    extract_numeric_mentions,
    extract_periods,
    extract_scales,
    normalize_period,
)

BASELINE_OCR_WORD_THRESHOLD = 30
BASELINE_OCR_LANGUAGE = "eng"
BASELINE_OCR_DPI = 180
BASELINE_OCR_FULL = True

_MD_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_MULTI_SPACE_COL_RE = re.compile(r"(?:\t|\s{2,})")


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def parse_markdown_tables(markdown: str) -> list[dict[str, Any]]:
    """Parse pipe-delimited Markdown tables and measure column/row alignment."""
    lines = markdown.splitlines()
    tables: list[dict[str, Any]] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if "|" in line and idx + 1 < len(lines) and _MD_SEPARATOR_RE.match(lines[idx + 1].strip()):
            header_cells = _split_md_row(line)
            sep_cells = _split_md_row(lines[idx + 1])
            col_count = len(sep_cells)
            idx += 2
            data_rows: list[list[str]] = []
            while idx < len(lines):
                row_line = lines[idx].strip()
                if not row_line or "|" not in row_line:
                    break
                data_rows.append(_split_md_row(row_line))
                idx += 1
            aligned = sum(1 for row in data_rows if len(row) == col_count)
            misaligned = len(data_rows) - aligned
            total_cells = sum(len(row) for row in data_rows)
            empty_cells = sum(1 for row in data_rows for cell in row if not cell)
            tables.append(
                {
                    "headers": header_cells,
                    "column_count": col_count,
                    "row_count": len(data_rows),
                    "aligned_rows": aligned,
                    "misaligned_rows": misaligned,
                    "row_alignment_ratio": round(aligned / len(data_rows), 4) if data_rows else 1.0,
                    "empty_cell_ratio": round(empty_cells / total_cells, 4) if total_cells else 0.0,
                }
            )
            continue
        idx += 1
    return tables


def analyze_extraction(text: str, *, is_markdown: bool = False) -> dict[str, Any]:
    """Extract structural, header, and numeric alignment metrics from page text."""
    lines = text.splitlines()
    mentions = extract_numeric_mentions(text)
    non_year_mentions = [m for m in mentions if not m["is_year_like"]]
    negative_parens = sum(1 for m in non_year_mentions if m["has_parentheses"])

    multi_period_header_lines = 0
    structured_numeric_rows = 0
    orphan_numeric_lines = 0

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or _MD_SEPARATOR_RE.match(stripped):
            continue
        line_periods = extract_periods(stripped)
        if len(line_periods) >= 2:
            multi_period_header_lines += 1
        line_mentions = [m for m in extract_numeric_mentions(stripped) if not m["is_year_like"]]
        has_alpha = bool(_ALPHA_WORD_RE.search(stripped))
        if has_alpha and len(line_mentions) >= 2:
            structured_numeric_rows += 1
        elif not has_alpha and len(line_mentions) == 1:
            orphan_numeric_lines += 1

    metrics: dict[str, Any] = {
        "char_count": len(text),
        "word_count": len(text.split()),
        "line_count": len(lines),
        "numeric_token_count": len(non_year_mentions),
        "negative_paren_count": negative_parens,
        "currencies_detected": extract_currencies(text),
        "scales_detected": extract_scales(text),
        "periods_detected": extract_periods(text),
        "multi_period_header_lines": multi_period_header_lines,
        "structured_numeric_rows": structured_numeric_rows,
        "orphan_numeric_lines": orphan_numeric_lines,
    }
    if is_markdown:
        tables = parse_markdown_tables(text)
        ratios = [table["row_alignment_ratio"] for table in tables]
        metrics["table_count"] = len(tables)
        metrics["table_rows"] = sum(table["row_count"] for table in tables)
        metrics["mean_row_alignment_ratio"] = (
            round(sum(ratios) / len(ratios), 4) if ratios else None
        )
        metrics["tables"] = tables
    return metrics


def _normalize_row_label(raw: str) -> str:
    cleaned = re.sub(r"[*_`]+", "", raw).strip().rstrip(":").strip()
    return " ".join(cleaned.casefold().split())


def _normalize_col_header(raw: str) -> str:
    cleaned = " ".join(re.sub(r"[*_`]+", "", raw).strip().split())
    if not cleaned:
        return ""
    periods = [p for p in extract_periods(cleaned) if "-" not in p]
    if len(periods) == 1:
        return periods[0].casefold()
    norm_p = normalize_period(cleaned)
    if norm_p and norm_p != cleaned.casefold():
        return norm_p.casefold()
    return cleaned.casefold()


def _is_generic_value_header(norm_header: str) -> bool:
    return norm_header in {"", "amount", "amounts", "value", "values", "total", "figure", "figures"}


def _row_label_prefix(line: str, first_num_start: int) -> str:
    prefix = line[:first_num_start].strip()
    # Strip trailing currency symbols/codes directly before the numeric token.
    prefix = re.sub(
        r"(?:\b(?:USD|EUR|GBP|PKR|RWF|KHR|HKD|CNY|JPY|US\$|HK\$|Rs\.?|Frw)\s*$|[$€£¥]\s*$)",
        "",
        prefix,
        flags=re.IGNORECASE,
    ).strip()
    return prefix


def extract_table_relations(text: str, *, is_markdown: bool = False) -> dict[str, Any]:
    """Extract normalized (row_label, col_header, col_index, value) cell relations."""
    lines = text.splitlines()
    relations: list[dict[str, Any]] = []
    idx = 0
    pending_col_headers: list[str] = []

    while idx < len(lines):
        raw_line = lines[idx]
        stripped = raw_line.strip()
        if not stripped:
            pending_col_headers = []
            idx += 1
            continue

        if (
            is_markdown
            and "|" in stripped
            and idx + 1 < len(lines)
            and _MD_SEPARATOR_RE.match(lines[idx + 1].strip())
        ):
            headers = _split_md_row(stripped)
            sep_cells = _split_md_row(lines[idx + 1])
            col_count = len(sep_cells)
            idx += 2
            while idx < len(lines):
                row_line = lines[idx].strip()
                if not row_line or "|" not in row_line:
                    break
                cells = _split_md_row(row_line)
                if len(cells) != col_count or col_count < 2:
                    idx += 1
                    continue
                raw_label = cells[0]
                norm_label = _normalize_row_label(raw_label)
                if not norm_label or not _ALPHA_WORD_RE.search(raw_label):
                    idx += 1
                    continue
                for val_col_idx, cell_text in enumerate(cells[1:]):
                    raw_col = headers[val_col_idx + 1] if (val_col_idx + 1) < len(headers) else ""
                    norm_col = _normalize_col_header(raw_col)
                    cell_mentions = [
                        m for m in extract_numeric_mentions(cell_text) if not m["is_year_like"]
                    ]
                    if not cell_text.strip():
                        relations.append(
                            {
                                "row_label": norm_label,
                                "raw_row_label": raw_label.strip(),
                                "col_header": norm_col,
                                "raw_col_header": raw_col.strip(),
                                "col_index": val_col_idx,
                                "value": None,
                                "raw_value": "",
                                "source_kind": "markdown_table",
                            }
                        )
                    elif len(cell_mentions) == 1:
                        relations.append(
                            {
                                "row_label": norm_label,
                                "raw_row_label": raw_label.strip(),
                                "col_header": norm_col,
                                "raw_col_header": raw_col.strip(),
                                "col_index": val_col_idx,
                                "value": cell_mentions[0]["decimal"],
                                "raw_value": cell_mentions[0]["raw"],
                                "source_kind": "markdown_table",
                            }
                        )
                idx += 1
            pending_col_headers = []
            continue

        if _MD_SEPARATOR_RE.match(stripped) or stripped.startswith("#"):
            pending_col_headers = []
            idx += 1
            continue

        line_mentions = [m for m in extract_numeric_mentions(stripped) if not m["is_year_like"]]
        line_periods = [p for p in extract_periods(stripped) if "-" not in p]
        if not line_mentions:
            if len(line_periods) >= 2:
                pending_col_headers = [p.casefold() for p in line_periods]
            elif "|" not in stripped:
                cols = [c.strip() for c in _MULTI_SPACE_COL_RE.split(stripped) if c.strip()]
                if len(cols) >= 3:
                    pending_col_headers = [_normalize_col_header(c) for c in cols[1:]]
                else:
                    pending_col_headers = []
            idx += 1
            continue

        raw_label = _row_label_prefix(stripped, line_mentions[0]["start"])
        norm_label = _normalize_row_label(raw_label)
        if norm_label and _ALPHA_WORD_RE.search(raw_label):
            if pending_col_headers and len(line_mentions) == len(pending_col_headers):
                for val_col_idx, (col_hdr, mention) in enumerate(
                    zip(pending_col_headers, line_mentions, strict=True)
                ):
                    relations.append(
                        {
                            "row_label": norm_label,
                            "raw_row_label": raw_label,
                            "col_header": col_hdr,
                            "raw_col_header": col_hdr,
                            "col_index": val_col_idx,
                            "value": mention["decimal"],
                            "raw_value": mention["raw"],
                            "source_kind": "plain_table",
                        }
                    )
            elif len(line_mentions) == 1:
                relations.append(
                    {
                        "row_label": norm_label,
                        "raw_row_label": raw_label,
                        "col_header": "",
                        "raw_col_header": "",
                        "col_index": 0,
                        "value": line_mentions[0]["decimal"],
                        "raw_value": line_mentions[0]["raw"],
                        "source_kind": "plain_kv",
                    }
                )
        idx += 1

    seen_keys: dict[tuple[str, str | int], set[Decimal | None]] = {}
    duplicate_row_labels: set[str] = set()
    for rel in relations:
        key: tuple[str, str | int] = (
            rel["row_label"],
            rel["col_header"] if rel["col_header"] else rel["col_index"],
        )
        bucket = seen_keys.setdefault(key, set())
        if bucket and rel["value"] not in bucket:
            duplicate_row_labels.add(rel["row_label"])
        elif rel["value"] in bucket and len(bucket) >= 1:
            # Same (row, col) appears more than once in the table
            duplicate_row_labels.add(rel["row_label"])
        bucket.add(rel["value"])

    return {
        "relations": relations,
        "row_labels": list(dict.fromkeys(rel["row_label"] for rel in relations)),
        "duplicate_row_labels": sorted(duplicate_row_labels),
    }


def _find_matching_header_for_value(
    row_cells: dict[str, dict[str, Any]],
    expected_val: Decimal,
    exclude_col: str,
) -> str | None:
    for col_key, cell in row_cells.items():
        if col_key != exclude_col and cell["value"] == expected_val:
            return col_key
    return None


def compare_table_alignment(current_text: str, docling_markdown: str) -> dict[str, Any]:
    """Compare row-label, column-header, and value alignment between extractions."""
    cur_extracted = extract_table_relations(current_text, is_markdown=False)
    doc_extracted = extract_table_relations(docling_markdown, is_markdown=True)

    cur_rels = cur_extracted["relations"]
    doc_rels = doc_extracted["relations"]
    cur_dups = set(cur_extracted["duplicate_row_labels"])
    doc_dups = set(doc_extracted["duplicate_row_labels"])

    def _unassessable(reason: str, *, unassessable_rows: list[str] | None = None) -> dict[str, Any]:
        return {
            "status": "unassessable",
            "unassessable_reason": reason,
            "matching_mode": None,
            "compared_rows": 0,
            "compared_cells": 0,
            "exact_cell_matches": 0,
            "semantic_alignment_ratio": None,
            "swapped_values": [],
            "displaced_columns": [],
            "value_mismatches": [],
            "unassessable_rows": unassessable_rows or [],
            "current_relation_count": len(cur_rels),
            "docling_relation_count": len(doc_rels),
        }

    if not cur_rels and not doc_rels:
        return _unassessable("no_extractable_table_relations")
    if not cur_rels:
        return _unassessable("current_lacks_row_value_relations")
    if not doc_rels:
        return _unassessable("docling_lacks_row_value_relations")

    cur_labels = set(cur_extracted["row_labels"])
    doc_labels = set(doc_extracted["row_labels"])
    shared_labels = [lbl for lbl in cur_extracted["row_labels"] if lbl in doc_labels]
    if not shared_labels:
        return _unassessable("no_shared_row_labels")

    unassessable_rows = sorted((cur_dups | doc_dups) & cur_labels & doc_labels)
    assessable_labels = [lbl for lbl in shared_labels if lbl not in unassessable_rows]
    if not assessable_labels:
        return _unassessable(
            "ambiguous_duplicate_row_labels",
            unassessable_rows=unassessable_rows,
        )

    cur_by_row: dict[str, list[dict[str, Any]]] = {}
    for rel in cur_rels:
        if rel["row_label"] in assessable_labels:
            cur_by_row.setdefault(rel["row_label"], []).append(rel)

    doc_by_row: dict[str, list[dict[str, Any]]] = {}
    for rel in doc_rels:
        if rel["row_label"] in assessable_labels:
            doc_by_row.setdefault(rel["row_label"], []).append(rel)

    cur_has_explicit_headers = any(
        not _is_generic_value_header(rel["col_header"])
        for lbl in assessable_labels
        for rel in cur_by_row[lbl]
    )
    doc_has_explicit_headers = any(
        not _is_generic_value_header(rel["col_header"])
        for lbl in assessable_labels
        for rel in doc_by_row[lbl]
    )
    use_header_mode = cur_has_explicit_headers and doc_has_explicit_headers
    matching_mode = "header_and_row" if use_header_mode else "positional_and_row"

    cur_indexed: dict[str, dict[str, dict[str, Any]]] = {}
    doc_indexed: dict[str, dict[str, dict[str, Any]]] = {}
    for lbl in assessable_labels:
        cur_indexed[lbl] = {}
        for rel in cur_by_row[lbl]:
            key = rel["col_header"] if use_header_mode else str(rel["col_index"])
            cur_indexed[lbl][key] = rel
        doc_indexed[lbl] = {}
        for rel in doc_by_row[lbl]:
            key = rel["col_header"] if use_header_mode else str(rel["col_index"])
            doc_indexed[lbl][key] = rel

    compared_cells = 0
    exact_matches = 0
    displaced_columns: list[dict[str, Any]] = []
    mismatched_cells: list[dict[str, Any]] = []

    for lbl in assessable_labels:
        c_row = cur_indexed[lbl]
        d_row = doc_indexed[lbl]
        for col_key, c_cell in c_row.items():
            c_val = c_cell["value"]
            if c_val is None:
                continue
            d_cell = d_row.get(col_key)
            compared_cells += 1
            if d_cell is not None and d_cell["value"] == c_val:
                exact_matches += 1
                continue

            shifted_col = _find_matching_header_for_value(d_row, c_val, col_key)
            if shifted_col is not None:
                displaced_columns.append(
                    {
                        "row_label": lbl,
                        "expected_column": col_key,
                        "actual_docling_column": shifted_col,
                        "value": str(c_val),
                        "docling_value_at_expected_column": (
                            str(d_cell["value"])
                            if d_cell is not None and d_cell["value"] is not None
                            else None
                        ),
                    }
                )
            else:
                mismatched_cells.append(
                    {
                        "row_label": lbl,
                        "column": col_key,
                        "current_value": str(c_val),
                        "docling_value": (
                            str(d_cell["value"])
                            if d_cell is not None and d_cell["value"] is not None
                            else None
                        ),
                    }
                )

    # Detect cross-row value swaps among non-matching cells
    swapped_values: list[dict[str, Any]] = []
    remaining_value_mismatches: list[dict[str, Any]] = []
    swapped_indices: set[int] = set()
    for i, m1 in enumerate(mismatched_cells):
        if i in swapped_indices:
            continue
        found_swap = False
        for j in range(i + 1, len(mismatched_cells)):
            if j in swapped_indices:
                continue
            m2 = mismatched_cells[j]
            if (
                m1["column"] == m2["column"]
                and m1["row_label"] != m2["row_label"]
                and m1["current_value"] == m2["docling_value"]
                and m2["current_value"] == m1["docling_value"]
            ):
                swapped_values.append(
                    {
                        "column": m1["column"],
                        "row_a": m1["row_label"],
                        "row_b": m2["row_label"],
                        "current_values": [m1["current_value"], m2["current_value"]],
                        "docling_values": [m1["docling_value"], m2["docling_value"]],
                    }
                )
                swapped_indices.add(i)
                swapped_indices.add(j)
                found_swap = True
                break
        if not found_swap:
            remaining_value_mismatches.append(m1)

    if compared_cells == 0:
        return _unassessable("no_comparable_cells", unassessable_rows=unassessable_rows)

    ratio = round(exact_matches / compared_cells, 4)
    has_issues = bool(
        swapped_values or displaced_columns or remaining_value_mismatches or unassessable_rows
    )
    status = "aligned" if (not has_issues and exact_matches == compared_cells) else "misaligned"

    return {
        "status": status,
        "unassessable_reason": None,
        "matching_mode": matching_mode,
        "compared_rows": len(assessable_labels),
        "compared_cells": compared_cells,
        "exact_cell_matches": exact_matches,
        "semantic_alignment_ratio": ratio,
        "swapped_values": swapped_values,
        "displaced_columns": displaced_columns,
        "value_mismatches": remaining_value_mismatches,
        "unassessable_rows": unassessable_rows,
        "current_relation_count": len(cur_rels),
        "docling_relation_count": len(doc_rels),
    }


def compare_page_texts(
    source: str,
    page: int,
    current_text: str,
    docling_markdown: str,
    *,
    current_seconds: float | None = None,
    docling_seconds: float | None = None,
    current_route: str | None = None,
    current_ocr_triggered: bool | None = None,
    current_ocr_ran: bool | None = None,
    evidence_id: str = "E1",
    enabled: bool = True,
) -> dict[str, Any]:
    """Compare current PyMuPDF/OCR text against native Docling Markdown on one page."""
    if not enabled:
        return {
            "enabled": False,
            "status": "disabled",
            "evidence_id": evidence_id,
            "source": source,
            "page": page,
        }

    current_metrics = analyze_extraction(current_text, is_markdown=False)
    docling_metrics = analyze_extraction(docling_markdown, is_markdown=True)

    current_nums = {
        str(m["decimal"])
        for m in extract_numeric_mentions(current_text)
        if not m["is_year_like"]
    }
    docling_nums = {
        str(m["decimal"])
        for m in extract_numeric_mentions(docling_markdown)
        if not m["is_year_like"]
    }

    header_diff = {}
    for key in ("currencies_detected", "scales_detected", "periods_detected"):
        cur_set = set(current_metrics[key])
        doc_set = set(docling_metrics[key])
        header_diff[key] = {
            "shared": sorted(cur_set & doc_set),
            "only_in_current": sorted(cur_set - doc_set),
            "only_in_docling": sorted(doc_set - cur_set),
        }

    structural_consistency = {
        "scope": "structural_only",
        "structured_numeric_rows_delta": (
            docling_metrics["structured_numeric_rows"]
            - current_metrics["structured_numeric_rows"]
        ),
        "orphan_numeric_lines_delta": (
            docling_metrics["orphan_numeric_lines"] - current_metrics["orphan_numeric_lines"]
        ),
        "docling_table_count": docling_metrics["table_count"],
        "docling_mean_row_alignment_ratio": docling_metrics["mean_row_alignment_ratio"],
    }
    semantic_alignment = compare_table_alignment(current_text, docling_markdown)

    return {
        "enabled": True,
        "status": "compared",
        "evidence_id": evidence_id,
        "source": source,
        "page": page,
        "current_sha256": hashlib.sha256(current_text.encode("utf-8")).hexdigest(),
        "docling_sha256": hashlib.sha256(docling_markdown.encode("utf-8")).hexdigest(),
        "timings": {
            "current_seconds": current_seconds,
            "docling_seconds": docling_seconds,
        },
        "baseline_extraction": {
            "route": current_route,
            "ocr_triggered": current_ocr_triggered,
            "ocr_ran": current_ocr_ran,
        },
        "current_metrics": current_metrics,
        "docling_metrics": docling_metrics,
        "header_comparison": header_diff,
        "numeric_comparison": {
            "shared_unique_count": len(current_nums & docling_nums),
            "only_in_current": sorted(current_nums - docling_nums),
            "only_in_docling": sorted(docling_nums - current_nums),
            "negative_paren_delta": (
                docling_metrics["negative_paren_count"] - current_metrics["negative_paren_count"]
            ),
        },
        "row_alignment_comparison": dict(structural_consistency),
        "structural_consistency": structural_consistency,
        "semantic_table_alignment": semantic_alignment,
    }


def resolve_ocr_resources(
    tessdata: Path | None,
    *,
    input_dir: Path | None = None,
    expected_sha256: str | None = OCR_SHA256,
) -> dict[str, Any]:
    """Resolve and validate Tesseract eng.traineddata parity with baseline OCR."""
    tessdata_dir = (
        tessdata.resolve()
        if tessdata is not None
        else ((input_dir.resolve() / "tessdata") if input_dir is not None else None)
    )
    if tessdata_dir is None:
        return {
            "status": "missing",
            "tessdata_dir": None,
            "traineddata_path": None,
            "sha256": None,
            "reason": "no tessdata directory or input_dir provided",
        }
    if not tessdata_dir.exists():
        return {
            "status": "missing",
            "tessdata_dir": str(tessdata_dir),
            "traineddata_path": None,
            "sha256": None,
            "reason": f"tessdata directory does not exist: {tessdata_dir}",
        }
    if not tessdata_dir.is_dir():
        return {
            "status": "invalid",
            "tessdata_dir": str(tessdata_dir),
            "traineddata_path": None,
            "sha256": None,
            "reason": f"tessdata path is not a directory: {tessdata_dir}",
        }

    traineddata_path = tessdata_dir / f"{BASELINE_OCR_LANGUAGE}.traineddata"
    if not traineddata_path.exists():
        return {
            "status": "missing",
            "tessdata_dir": str(tessdata_dir),
            "traineddata_path": str(traineddata_path),
            "sha256": None,
            "reason": f"missing OCR traineddata file: {traineddata_path}",
        }
    if not traineddata_path.is_file() or traineddata_path.stat().st_size == 0:
        return {
            "status": "invalid",
            "tessdata_dir": str(tessdata_dir),
            "traineddata_path": str(traineddata_path),
            "sha256": None,
            "reason": f"empty or invalid OCR traineddata file: {traineddata_path}",
        }

    actual_sha = sha256(traineddata_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        return {
            "status": "invalid",
            "tessdata_dir": str(tessdata_dir),
            "traineddata_path": str(traineddata_path),
            "sha256": actual_sha,
            "reason": (
                f"OCR traineddata checksum mismatch for {traineddata_path}: "
                f"expected {expected_sha256}, got {actual_sha}"
            ),
        }

    return {
        "status": "available",
        "tessdata_dir": str(tessdata_dir),
        "traineddata_path": str(traineddata_path),
        "sha256": actual_sha,
        "reason": None,
    }


def extract_current_page(
    pdf_path: Path,
    page_number: int,
    *,
    tessdata: Path | None = None,
    input_dir: Path | None = None,
    expected_ocr_sha256: str | None = OCR_SHA256,
) -> dict[str, Any]:
    """Extract one page using the exact baseline PyMuPDF + Tesseract OCR fallback rule."""
    import pymupdf

    ocr_settings = {
        "word_threshold": BASELINE_OCR_WORD_THRESHOLD,
        "language": BASELINE_OCR_LANGUAGE,
        "dpi": BASELINE_OCR_DPI,
        "full": BASELINE_OCR_FULL,
    }
    started = perf_counter()
    ocr_triggered = False
    ocr_ran = False
    used_ocr_info: dict[str, Any] | None = None

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[page_number - 1]
        text = page.get_text("text", sort=True)
        route = "text"
        ocr_triggered = len(text.split()) < BASELINE_OCR_WORD_THRESHOLD and bool(
            page.get_images()
        )
        if ocr_triggered:
            ocr_info = resolve_ocr_resources(
                tessdata,
                input_dir=input_dir,
                expected_sha256=expected_ocr_sha256,
            )
            if ocr_info["status"] != "available":
                raise RuntimeError(
                    f"Baseline OCR blocked for {pdf_path.name} p{page_number}: {ocr_info['reason']}"
                )
            try:
                layer = page.get_textpage_ocr(
                    language=BASELINE_OCR_LANGUAGE,
                    dpi=BASELINE_OCR_DPI,
                    full=BASELINE_OCR_FULL,
                    tessdata=ocr_info["tessdata_dir"],
                )
                text = page.get_text("text", textpage=layer, sort=True)
            except Exception as exc:
                raise RuntimeError(
                    f"Baseline OCR execution failed for {pdf_path.name} p{page_number}: {exc}"
                ) from exc
            route = "image"
            ocr_ran = True
            used_ocr_info = ocr_info
        elif tessdata is not None:
            explicit_info = resolve_ocr_resources(
                tessdata,
                input_dir=input_dir,
                expected_sha256=expected_ocr_sha256,
            )
            if explicit_info["status"] != "available":
                raise RuntimeError(
                    f"Baseline OCR blocked for explicit tessdata: {explicit_info['reason']}"
                )

    elapsed = round(perf_counter() - started, 6)
    return {
        "extractor": "pymupdf_tesseract",
        "route": route,
        "ocr_triggered": ocr_triggered,
        "ocr_ran": ocr_ran,
        "ocr_settings": ocr_settings,
        "ocr_tessdata": used_ocr_info["tessdata_dir"] if used_ocr_info else None,
        "ocr_traineddata_sha256": used_ocr_info["sha256"] if used_ocr_info else None,
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "seconds": elapsed,
    }


def build_docling_converter(artifacts_path: Path | None = None) -> tuple[Any, str]:
    """Construct a CPU-only Docling TableFormer ACCURATE converter with do_ocr=False."""
    if find_spec("docling") is None:
        raise RuntimeError("Docling is missing. Install docling==2.156.0.")

    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    if artifacts_path is not None:
        options.artifacts_path = artifacts_path.resolve()

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    return converter, version("docling")


def extract_docling_page(
    pdf_path: Path,
    page_number: int,
    *,
    artifacts_path: Path | None = None,
    converter: Any = None,
    docling_version: str | None = None,
) -> dict[str, Any]:
    """Extract one page using native Docling TableFormer ACCURATE (CPU, do_ocr=False)."""
    if converter is None:
        converter, docling_version = build_docling_converter(artifacts_path=artifacts_path)

    from docling.datamodel.base_models import ConversionStatus

    started = perf_counter()
    result = converter.convert(pdf_path, page_range=(page_number, page_number))
    if result.status != ConversionStatus.SUCCESS:
        errors = getattr(result, "errors", [])
        raise RuntimeError(f"Docling conversion failed on {pdf_path.name} p{page_number}: {errors}")
    markdown = result.document.export_to_markdown().strip()
    elapsed = round(perf_counter() - started, 6)
    return {
        "extractor": "docling_tableformer_accurate",
        "text": markdown,
        "sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        "seconds": elapsed,
        "docling_version": docling_version or "unknown",
        "tableformer_mode": "accurate",
        "device": "cpu",
    }


def _parse_page_spec(spec: str) -> tuple[str, int]:
    source, sep, page_str = spec.rpartition(":")
    if not sep or not source.strip():
        raise ValueError(f"Invalid page spec {spec!r}; expected <source_id>:<page>.")
    page_num = int(page_str)
    if page_num < 1:
        raise ValueError(f"Page number must be >= 1 in {spec!r}.")
    return source.strip(), page_num


def compare_manifest_pages(
    manifest_path: Path,
    input_dir: Path,
    page_specs: list[tuple[str, int]],
    *,
    artifacts_path: Path | None = None,
    tessdata: Path | None = None,
    expected_ocr_sha256: str | None = OCR_SHA256,
    enabled: bool = True,
) -> dict[str, Any]:
    """Verify manifest PDF hashes and compare current vs. Docling extraction per page."""
    manifest = json.loads(manifest_path.read_bytes())
    docs_by_id = {doc["id"]: doc for doc in manifest["documents"]}

    if not enabled:
        return {
            "enabled": False,
            "status": "disabled",
            "manifest": str(manifest_path),
            "pages": [
                {
                    "enabled": False,
                    "status": "disabled",
                    "evidence_id": f"E{idx}",
                    "source": source,
                    "page": page_num,
                }
                for idx, (source, page_num) in enumerate(page_specs, start=1)
            ],
        }

    resolved_input_dir = input_dir.resolve()
    verified_paths: dict[str, Path] = {}
    for source, _ in page_specs:
        if source not in docs_by_id:
            raise KeyError(f"Source {source!r} not found in manifest {manifest_path}.")
        if source not in verified_paths:
            doc = docs_by_id[source]
            pdf_path = (resolved_input_dir / doc["file"]).resolve()
            if not pdf_path.is_relative_to(resolved_input_dir):
                raise ValueError(f"PDF path resolves outside input directory: {doc['file']}")
            with pdf_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != doc["sha256"]:
                raise ValueError(f"PDF checksum mismatch for {doc['file']}")
            verified_paths[source] = pdf_path

    ocr_resource_status = resolve_ocr_resources(
        tessdata,
        input_dir=resolved_input_dir,
        expected_sha256=expected_ocr_sha256,
    )
    current_extractions = [
        extract_current_page(
            verified_paths[source],
            page_num,
            tessdata=tessdata,
            input_dir=resolved_input_dir,
            expected_ocr_sha256=expected_ocr_sha256,
        )
        for source, page_num in page_specs
    ]
    converter, docling_version = build_docling_converter(artifacts_path=artifacts_path)
    comparisons: list[dict[str, Any]] = []
    for idx, ((source, page_num), cur) in enumerate(
        zip(page_specs, current_extractions, strict=True), start=1
    ):
        pdf_path = verified_paths[source]
        doc = extract_docling_page(
            pdf_path,
            page_num,
            artifacts_path=artifacts_path,
            converter=converter,
            docling_version=docling_version,
        )
        comp = compare_page_texts(
            source=source,
            page=page_num,
            current_text=cur["text"],
            docling_markdown=doc["text"],
            current_seconds=cur["seconds"],
            docling_seconds=doc["seconds"],
            current_route=cur["route"],
            current_ocr_triggered=cur["ocr_triggered"],
            current_ocr_ran=cur["ocr_ran"],
            evidence_id=f"E{idx}",
            enabled=True,
        )
        comp["current_route"] = cur["route"]
        comp["current_ocr_triggered"] = cur["ocr_triggered"]
        comp["current_ocr_ran"] = cur["ocr_ran"]
        comp["current_ocr_settings"] = cur["ocr_settings"]
        comp["current_ocr_traineddata_sha256"] = cur["ocr_traineddata_sha256"]
        comp["docling_version"] = doc["docling_version"]
        comp["current_excerpt"] = cur["text"][:1200]
        comp["docling_excerpt"] = doc["text"][:1200]
        comparisons.append(comp)

    return {
        "enabled": True,
        "status": "completed",
        "manifest": str(manifest_path),
        "docling_version": docling_version,
        "tableformer_mode": "accurate",
        "device": "cpu",
        "do_ocr": False,
        "ocr_resource_status": ocr_resource_status,
        "page_count": len(comparisons),
        "pages": comparisons,
    }


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Format a human-readable Markdown summary for Tin's E3 review."""
    if not report.get("enabled", True):
        return "# E3 Docling vs. Current Extraction Comparison\n\nStatus: `disabled`.\n"

    lines = [
        "# E3: Native Docling vs. Current PyMuPDF/OCR Extraction Comparison",
        "",
        f"- **Docling version:** `{report.get('docling_version', 'unknown')}` "
        f"(`TableFormer {report.get('tableformer_mode', 'accurate')}`, "
        f"`device={report.get('device', 'cpu')}`, `do_ocr={report.get('do_ocr', False)}`)",
        f"- **Pages compared:** {report.get('page_count', len(report.get('pages', [])))}",
        "",
        "| ID | Source | Page | Route / OCR Ran | Structural Tables (Ratio) | "
        "Semantic Table Alignment | Cur (s) | Docling (s) |",
        "| --- | --- | ---: | --- | ---: | --- | ---: | ---: |",
    ]
    for item in report.get("pages", []):
        align = item.get("structural_consistency", item["row_alignment_comparison"])
        align_ratio = align["docling_mean_row_alignment_ratio"]
        ratio_str = f"{align_ratio:.2f}" if align_ratio is not None else "N/A"
        base = item.get("baseline_extraction", {})
        route_str = base.get("route") or item.get("current_route") or "N/A"
        ocr_str = str(base.get("ocr_ran", item.get("current_ocr_ran", "N/A")))
        sem = item.get("semantic_table_alignment", {})
        sem_status = sem.get("status", "N/A")
        sem_ratio = sem.get("semantic_alignment_ratio")
        sem_cell = (
            f"{sem_status} ({sem_ratio:.2f})"
            if isinstance(sem_ratio, float)
            else f"{sem_status} ({sem.get('unassessable_reason') or 'N/A'})"
        )
        cur_sec = item["timings"]["current_seconds"]
        doc_sec = item["timings"]["docling_seconds"]
        lines.append(
            f"| {item['evidence_id']} | `{item['source']}` | {item['page']} | "
            f"{route_str} / {ocr_str} | "
            f"{align['docling_table_count']} ({ratio_str}) | "
            f"{sem_cell} | "
            f"{cur_sec if cur_sec is not None else 'N/A'} | "
            f"{doc_sec if doc_sec is not None else 'N/A'} |"
        )
    lines.append("")
    for item in report.get("pages", []):
        sem = item.get("semantic_table_alignment", {})
        lines.extend(
            [
                f"## {item['evidence_id']} — `{item['source']}` p.{item['page']}",
                "",
                f"- **Header currencies:** shared={item['header_comparison']['currencies_detected']['shared']}, "
                f"only_current={item['header_comparison']['currencies_detected']['only_in_current']}, "
                f"only_docling={item['header_comparison']['currencies_detected']['only_in_docling']}",
                f"- **Header scales:** shared={item['header_comparison']['scales_detected']['shared']}, "
                f"only_current={item['header_comparison']['scales_detected']['only_in_current']}, "
                f"only_docling={item['header_comparison']['scales_detected']['only_in_docling']}",
                f"- **Header periods:** shared={item['header_comparison']['periods_detected']['shared']}, "
                f"only_current={item['header_comparison']['periods_detected']['only_in_current']}, "
                f"only_docling={item['header_comparison']['periods_detected']['only_in_docling']}",
                f"- **Numeric diff:** shared={item['numeric_comparison']['shared_unique_count']}, "
                f"neg_paren_delta={item['numeric_comparison']['negative_paren_delta']}, "
                f"only_current={item['numeric_comparison']['only_in_current'][:8]}, "
                f"only_docling={item['numeric_comparison']['only_in_docling'][:8]}",
                f"- **Semantic alignment:** status={sem.get('status')}, "
                f"ratio={sem.get('semantic_alignment_ratio')}, "
                f"swapped={len(sem.get('swapped_values', []))}, "
                f"displaced_cols={len(sem.get('displaced_columns', []))}, "
                f"reason={sem.get('unassessable_reason')}",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for comparing native Docling against current PyMuPDF extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Suite manifest JSON path.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Root directory for PDFs.")
    parser.add_argument(
        "--pages", nargs="+", required=True, help="Target pages formatted as <source_id>:<page>."
    )
    parser.add_argument("--artifacts-path", type=Path, help="Local Docling model artifacts dir.")
    parser.add_argument("--tessdata", type=Path, help="Optional Tesseract tessdata directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--disabled", action="store_true", help="Return disabled ablation stub.")
    args = parser.parse_args()

    try:
        page_specs = [_parse_page_spec(spec) for spec in args.pages]
        report = compare_manifest_pages(
            manifest_path=args.manifest.resolve(),
            input_dir=args.input_dir.resolve(),
            page_specs=page_specs,
            artifacts_path=args.artifacts_path,
            tessdata=args.tessdata,
            enabled=not args.disabled,
        )
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"E3 comparison blocked: {error}\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (args.output_dir / "comparison.md").write_text(
        render_comparison_markdown(report), encoding="utf-8", newline="\n"
    )
    print(f"Saved E3 comparison for {len(page_specs)} page(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
