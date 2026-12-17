"""E3: Compare native Docling TableFormer extraction vs. PyMuPDF/Tesseract."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from decimal import Decimal
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.config import OCR_SHA256, RESULTS_DIR, sha256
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

DOCLING_OCR_ENGINE = "tesseract_cli"
DOCLING_OCR_LANG = ("eng",)
DOCLING_OCR_MODE = "default"
DOCLING_OCR_SCALE = 3.0
DEFAULT_TESSERACT_CMD = "tesseract"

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
            "|" in stripped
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
                    if len(cell_mentions) == 1:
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
                    elif not cell_mentions:
                        relations.append(
                            {
                                "row_label": norm_label,
                                "raw_row_label": raw_label.strip(),
                                "col_header": norm_col,
                                "raw_col_header": raw_col.strip(),
                                "col_index": val_col_idx,
                                "value": None,
                                "raw_value": cell_text.strip(),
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
                if len(cols) >= 3 or (
                    len(cols) == 2
                    and len([p for p in extract_periods(cols[1]) if "-" not in p]) == 1
                ):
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
    excluded_cols: set[str],
) -> str | None:
    for col_key, cell in row_cells.items():
        if col_key not in excluded_cols and cell["value"] == expected_val:
            return col_key
    return None


def compare_table_alignment(current_text: str, docling_markdown: str) -> dict[str, Any]:
    """Compare row-label, column-header, value alignment, and completeness symmetrically."""
    cur_extracted = extract_table_relations(current_text, is_markdown=False)
    doc_extracted = extract_table_relations(docling_markdown, is_markdown=True)

    cur_rels = cur_extracted["relations"]
    doc_rels = doc_extracted["relations"]
    cur_dups = set(cur_extracted["duplicate_row_labels"])
    doc_dups = set(doc_extracted["duplicate_row_labels"])

    cur_row_labels = cur_extracted["row_labels"]
    doc_row_labels = doc_extracted["row_labels"]
    cur_label_set = set(cur_row_labels)
    doc_label_set = set(doc_row_labels)
    shared_row_labels = [lbl for lbl in cur_row_labels if lbl in doc_label_set]
    rows_only_in_current = [lbl for lbl in cur_row_labels if lbl not in doc_label_set]
    rows_only_in_docling = [lbl for lbl in doc_row_labels if lbl not in cur_label_set]
    union_row_count = (
        len(shared_row_labels) + len(rows_only_in_current) + len(rows_only_in_docling)
    )
    row_coverage_ratio = (
        round(len(shared_row_labels) / union_row_count, 4) if union_row_count else None
    )

    only_cur_row_cells = sum(
        1
        for rel in cur_rels
        if rel["row_label"] in set(rows_only_in_current) and rel["value"] is not None
    )
    only_doc_row_cells = sum(
        1
        for rel in doc_rels
        if rel["row_label"] in set(rows_only_in_docling) and rel["value"] is not None
    )

    def _unassessable(
        reason: str,
        *,
        unassessable_rows: list[str] | None = None,
        shared_columns: list[str] | None = None,
        columns_only_in_current: list[str] | None = None,
        columns_only_in_docling: list[str] | None = None,
        column_coverage_ratio: float | None = None,
        values_only_in_current: list[dict[str, Any]] | None = None,
        values_only_in_docling: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return {
            "status": "unassessable",
            "unassessable_reason": reason,
            "matching_mode": None,
            "compared_rows": 0,
            "compared_cells": 0,
            "exact_cell_matches": 0,
            "semantic_alignment_ratio": None,
            "shared_row_labels": shared_row_labels,
            "rows_only_in_current": rows_only_in_current,
            "rows_only_in_docling": rows_only_in_docling,
            "row_coverage_ratio": row_coverage_ratio,
            "shared_columns": shared_columns or [],
            "columns_only_in_current": columns_only_in_current or [],
            "columns_only_in_docling": columns_only_in_docling or [],
            "column_coverage_ratio": column_coverage_ratio,
            "values_only_in_current": values_only_in_current or [],
            "values_only_in_docling": values_only_in_docling or [],
            "completeness": {
                "is_complete": False,
                "current_row_count": len(cur_row_labels),
                "docling_row_count": len(doc_row_labels),
                "shared_row_count": len(shared_row_labels),
                "union_row_count": union_row_count,
                "current_non_empty_cells": sum(1 for r in cur_rels if r["value"] is not None),
                "docling_non_empty_cells": sum(1 for r in doc_rels if r["value"] is not None),
                "cell_coverage_ratio": 0.0 if (cur_rels or doc_rels) else None,
                "end_to_end_exact_ratio": 0.0 if (cur_rels or doc_rels) else None,
            },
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

    if not shared_row_labels:
        return _unassessable("no_shared_row_labels")

    unassessable_rows = sorted((cur_dups | doc_dups) & cur_label_set & doc_label_set)
    assessable_labels = [lbl for lbl in shared_row_labels if lbl not in unassessable_rows]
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
    cur_col_order: list[str] = []
    doc_col_order: list[str] = []
    for lbl in assessable_labels:
        cur_indexed[lbl] = {}
        for rel in cur_by_row[lbl]:
            key = rel["col_header"] if use_header_mode else str(rel["col_index"])
            cur_indexed[lbl][key] = rel
            if key not in cur_col_order:
                cur_col_order.append(key)
        doc_indexed[lbl] = {}
        for rel in doc_by_row[lbl]:
            key = rel["col_header"] if use_header_mode else str(rel["col_index"])
            doc_indexed[lbl][key] = rel
            if key not in doc_col_order:
                doc_col_order.append(key)

    cur_col_set = set(cur_col_order)
    doc_col_set = set(doc_col_order)
    shared_columns = [c for c in cur_col_order if c in doc_col_set]
    columns_only_in_current = [c for c in cur_col_order if c not in doc_col_set]
    columns_only_in_docling = [c for c in doc_col_order if c not in cur_col_set]
    union_col_count = (
        len(shared_columns) + len(columns_only_in_current) + len(columns_only_in_docling)
    )
    column_coverage_ratio = (
        round(len(shared_columns) / union_col_count, 4) if union_col_count else None
    )

    compared_cells = 0
    exact_matches = 0
    displaced_columns: list[dict[str, Any]] = []
    mismatched_cells: list[dict[str, Any]] = []
    values_only_in_current: list[dict[str, Any]] = []
    values_only_in_docling: list[dict[str, Any]] = []
    displaced_docling_targets: set[tuple[str, str]] = set()
    displaced_current_targets: set[tuple[str, str]] = set()

    for lbl in assessable_labels:
        c_row = cur_indexed[lbl]
        d_row = doc_indexed[lbl]
        row_col_keys = list(dict.fromkeys([*c_row.keys(), *d_row.keys()]))
        exact_matched_cols = {
            k
            for k in row_col_keys
            if k in c_row
            and k in d_row
            and c_row[k]["value"] is not None
            and c_row[k]["value"] == d_row[k]["value"]
        }
        for col_key in row_col_keys:
            c_cell = c_row.get(col_key)
            d_cell = d_row.get(col_key)
            c_val = c_cell["value"] if c_cell is not None else None
            d_val = d_cell["value"] if d_cell is not None else None

            if c_val is not None and d_val is not None:
                compared_cells += 1
                if c_val == d_val:
                    exact_matches += 1
                    continue
                excluded = exact_matched_cols | {col_key}
                shifted_doc = _find_matching_header_for_value(d_row, c_val, excluded)
                if shifted_doc is not None:
                    displaced_docling_targets.add((lbl, shifted_doc))
                    displaced_columns.append(
                        {
                            "row_label": lbl,
                            "current_column": col_key,
                            "docling_column": shifted_doc,
                            "value": str(c_val),
                            "docling_value_at_current_column": str(d_val),
                        }
                    )
                    continue
                shifted_cur = _find_matching_header_for_value(c_row, d_val, excluded)
                if shifted_cur is not None:
                    displaced_current_targets.add((lbl, shifted_cur))
                    displaced_columns.append(
                        {
                            "row_label": lbl,
                            "current_column": shifted_cur,
                            "docling_column": col_key,
                            "value": str(d_val),
                            "current_value_at_docling_column": str(c_val),
                        }
                    )
                    continue
                mismatched_cells.append(
                    {
                        "row_label": lbl,
                        "column": col_key,
                        "current_value": str(c_val),
                        "docling_value": str(d_val),
                    }
                )
            elif c_val is not None and d_val is None:
                if (lbl, col_key) in displaced_current_targets:
                    continue
                shifted_doc = _find_matching_header_for_value(
                    d_row, c_val, exact_matched_cols | {col_key}
                )
                if shifted_doc is not None:
                    compared_cells += 1
                    displaced_docling_targets.add((lbl, shifted_doc))
                    displaced_columns.append(
                        {
                            "row_label": lbl,
                            "current_column": col_key,
                            "docling_column": shifted_doc,
                            "value": str(c_val),
                            "docling_value_at_current_column": None,
                        }
                    )
                else:
                    values_only_in_current.append(
                        {
                            "row_label": lbl,
                            "column": col_key,
                            "value": str(c_val),
                            "reason": (
                                "column_only_in_current"
                                if col_key not in d_row
                                else "empty_in_docling"
                            ),
                        }
                    )
            elif c_val is None and d_val is not None:
                if (lbl, col_key) in displaced_docling_targets:
                    continue
                shifted_cur = _find_matching_header_for_value(
                    c_row, d_val, exact_matched_cols | {col_key}
                )
                if shifted_cur is not None:
                    compared_cells += 1
                    displaced_current_targets.add((lbl, shifted_cur))
                    displaced_columns.append(
                        {
                            "row_label": lbl,
                            "current_column": shifted_cur,
                            "docling_column": col_key,
                            "value": str(d_val),
                            "current_value_at_docling_column": None,
                        }
                    )
                else:
                    values_only_in_docling.append(
                        {
                            "row_label": lbl,
                            "column": col_key,
                            "value": str(d_val),
                            "reason": (
                                "column_only_in_docling"
                                if col_key not in c_row
                                else "empty_in_current"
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
        return _unassessable(
            "no_comparable_cells",
            unassessable_rows=unassessable_rows,
            shared_columns=shared_columns,
            columns_only_in_current=columns_only_in_current,
            columns_only_in_docling=columns_only_in_docling,
            column_coverage_ratio=column_coverage_ratio,
            values_only_in_current=values_only_in_current,
            values_only_in_docling=values_only_in_docling,
        )

    unassessable_row_cells = sum(
        max(
            sum(1 for r in cur_rels if r["row_label"] == lbl and r["value"] is not None),
            sum(1 for r in doc_rels if r["row_label"] == lbl and r["value"] is not None),
        )
        for lbl in unassessable_rows
    )
    union_non_empty_cells = (
        compared_cells
        + len(values_only_in_current)
        + len(values_only_in_docling)
        + only_cur_row_cells
        + only_doc_row_cells
        + unassessable_row_cells
    )
    is_complete = not any(
        (
            rows_only_in_current,
            rows_only_in_docling,
            columns_only_in_current,
            columns_only_in_docling,
            values_only_in_current,
            values_only_in_docling,
            unassessable_rows,
        )
    )
    cell_coverage_ratio = (
        round(compared_cells / union_non_empty_cells, 4) if union_non_empty_cells else None
    )
    end_to_end_exact_ratio = (
        round(exact_matches / union_non_empty_cells, 4) if union_non_empty_cells else None
    )

    ratio = round(exact_matches / compared_cells, 4)
    has_alignment_errors = bool(
        swapped_values or displaced_columns or remaining_value_mismatches or unassessable_rows
    )
    if has_alignment_errors or exact_matches < compared_cells:
        status = "misaligned"
    elif not is_complete:
        status = "partially_aligned"
    else:
        status = "aligned"

    return {
        "status": status,
        "unassessable_reason": None,
        "matching_mode": matching_mode,
        "compared_rows": len(assessable_labels),
        "compared_cells": compared_cells,
        "exact_cell_matches": exact_matches,
        "semantic_alignment_ratio": ratio,
        "shared_row_labels": shared_row_labels,
        "rows_only_in_current": rows_only_in_current,
        "rows_only_in_docling": rows_only_in_docling,
        "row_coverage_ratio": row_coverage_ratio,
        "shared_columns": shared_columns,
        "columns_only_in_current": columns_only_in_current,
        "columns_only_in_docling": columns_only_in_docling,
        "column_coverage_ratio": column_coverage_ratio,
        "values_only_in_current": values_only_in_current,
        "values_only_in_docling": values_only_in_docling,
        "completeness": {
            "is_complete": is_complete,
            "current_row_count": len(cur_row_labels),
            "docling_row_count": len(doc_row_labels),
            "shared_row_count": len(shared_row_labels),
            "union_row_count": union_row_count,
            "current_non_empty_cells": sum(1 for r in cur_rels if r["value"] is not None),
            "docling_non_empty_cells": sum(1 for r in doc_rels if r["value"] is not None),
            "cell_coverage_ratio": cell_coverage_ratio,
            "end_to_end_exact_ratio": end_to_end_exact_ratio,
        },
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


def _find_tesseract_tsv_config(resolved_cmd: str) -> Path | None:
    """Locate Tesseract's standard configs/tsv file from the installed binary layout."""
    bin_path = Path(resolved_cmd).resolve()
    candidates = [
        bin_path.parent / "tessdata" / "configs" / "tsv",
        bin_path.parent.parent / "share" / "tessdata" / "configs" / "tsv",
    ]
    env_prefix = os.environ.get("TESSDATA_PREFIX")
    if env_prefix:
        candidates.append(Path(env_prefix) / "configs" / "tsv")
    if os.name != "nt":
        candidates.extend(
            [
                Path("/usr/share/tesseract-ocr/5/tessdata/configs/tsv"),
                Path("/usr/share/tesseract-ocr/4.00/tessdata/configs/tsv"),
                Path("/usr/share/tessdata/configs/tsv"),
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _prepare_cli_tessdata_dir(
    ocr_info: dict[str, Any],
    resolved_cmd: str,
    *,
    staging_root: Path | None = None,
) -> tuple[str, str]:
    """Ensure the tessdata directory handed to Tesseract CLI contains configs/tsv.

    PyMuPDF-only ``<input_dir>/tessdata`` packs ship only ``eng.traineddata``.
    Tesseract CLI ``stdout tsv`` silently exits 0 with empty stdout if
    ``configs/tsv`` is missing. Never mutate ``input_dir/tessdata``; instead
    stage a deterministic runtime directory pairing the verified
    ``eng.traineddata`` with the installed Tesseract CLI's ``configs/tsv``.
    """
    source_dir = Path(ocr_info["tessdata_dir"]).resolve()
    if (source_dir / "configs" / "tsv").is_file():
        return str(source_dir), "direct"

    tsv_config = _find_tesseract_tsv_config(resolved_cmd)
    if tsv_config is None:
        raise RuntimeError(
            "Tesseract CLI TSV config file (configs/tsv) not found in "
            f"{source_dir} or alongside {resolved_cmd}."
        )

    base_stage = staging_root or (RESULTS_DIR / "_cache" / "tesseract_cli_tessdata")
    staged_dir = (base_stage / f"eng-{ocr_info['sha256'][:16]}").resolve()
    (staged_dir / "configs").mkdir(parents=True, exist_ok=True)
    staged_trained = staged_dir / f"{BASELINE_OCR_LANGUAGE}.traineddata"
    if not staged_trained.is_file() or sha256(staged_trained) != ocr_info["sha256"]:
        shutil.copy2(ocr_info["traineddata_path"], staged_trained)
        if sha256(staged_trained) != ocr_info["sha256"]:
            raise RuntimeError(f"Staged eng.traineddata checksum mismatch at {staged_trained}")
    shutil.copy2(tsv_config, staged_dir / "configs" / "tsv")
    return str(staged_dir), "staged_with_cli_tsv_config"


def resolve_tesseract_cli(
    tesseract_cmd: str = DEFAULT_TESSERACT_CMD,
    *,
    tessdata: Path | None = None,
    input_dir: Path | None = None,
    expected_ocr_sha256: str | None = OCR_SHA256,
    staging_root: Path | None = None,
) -> dict[str, Any]:
    """Resolve and validate the Tesseract CLI binary and pinned eng.traineddata."""
    cmd_text = (tesseract_cmd or "").strip()
    if not cmd_text:
        raise RuntimeError("Tesseract CLI command must not be empty.")

    candidate_path = Path(cmd_text)
    if any(sep in cmd_text for sep in ("/", "\\")) or candidate_path.is_file():
        if not candidate_path.is_file():
            raise RuntimeError(f"Tesseract CLI binary not found: {cmd_text}")
        resolved_cmd = str(candidate_path.resolve())
    else:
        found = shutil.which(cmd_text)
        if not found:
            raise RuntimeError(
                f"Tesseract CLI executable {cmd_text!r} is missing from PATH. "
                "Install Tesseract OCR or pass --tesseract-cmd."
            )
        resolved_cmd = str(Path(found).resolve())

    ver_proc = subprocess.run(
        [resolved_cmd, "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    ver_lines = [
        line.strip()
        for line in ((ver_proc.stdout or "") + "\n" + (ver_proc.stderr or "")).splitlines()
        if line.strip()
    ]
    if ver_proc.returncode != 0 or not ver_lines:
        raise RuntimeError(
            f"tesseract --version failed (exit={ver_proc.returncode}): "
            f"{(ver_proc.stderr or ver_proc.stdout or '').strip()}"
        )
    tesseract_version = ver_lines[0]

    ocr_info = resolve_ocr_resources(
        tessdata,
        input_dir=input_dir,
        expected_sha256=expected_ocr_sha256,
    )
    if ocr_info["status"] != "available":
        raise RuntimeError(f"Tesseract OCR resources unavailable: {ocr_info['reason']}")

    cli_tessdata_dir, tessdata_mode = _prepare_cli_tessdata_dir(
        ocr_info,
        resolved_cmd,
        staging_root=staging_root,
    )

    langs_proc = subprocess.run(
        [resolved_cmd, "--tessdata-dir", cli_tessdata_dir, "--list-langs"],
        capture_output=True,
        text=True,
        check=False,
    )
    lang_output = (langs_proc.stdout or "") + "\n" + (langs_proc.stderr or "")
    available_langs = {
        line.strip()
        for line in lang_output.splitlines()
        if line.strip() and not line.strip().lower().startswith("list of available languages")
    }
    if langs_proc.returncode != 0 or BASELINE_OCR_LANGUAGE not in available_langs:
        raise RuntimeError(
            f"Tesseract --list-langs did not report required {BASELINE_OCR_LANGUAGE!r} "
            f"language in {cli_tessdata_dir} (exit={langs_proc.returncode})."
        )

    return {
        "engine": DOCLING_OCR_ENGINE,
        "tesseract_cmd": resolved_cmd,
        "tesseract_version": tesseract_version,
        "lang": list(DOCLING_OCR_LANG),
        "mode": DOCLING_OCR_MODE,
        "scale": DOCLING_OCR_SCALE,
        "dpi": int(round(72 * DOCLING_OCR_SCALE)),
        "tessdata_dir": cli_tessdata_dir,
        "source_tessdata_dir": ocr_info["tessdata_dir"],
        "tessdata_mode": tessdata_mode,
        "traineddata_path": ocr_info["traineddata_path"],
        "traineddata_sha256": ocr_info["sha256"],
    }


def resolve_docling_artifacts_identity(artifacts_path: Path | None) -> dict[str, Any]:
    """Compute a content-based identity for local Docling model artifacts."""
    if artifacts_path is None:
        return {
            "source": "docling_default_cache",
            "artifacts_path": None,
            "fingerprint_kind": "unpinned_default_cache",
            "sha256": "unpinned_default_cache",
            "file_count": None,
            "total_bytes": None,
        }

    root = artifacts_path.resolve()
    if not root.exists() or not root.is_dir():
        raise RuntimeError(f"Docling artifacts directory not found or invalid: {root}")

    files: list[tuple[str, int, Path]] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if ".cache" in rel_parts or ".locks" in rel_parts:
            continue
        files.append((path.relative_to(root).as_posix(), path.stat().st_size, path))

    files.sort(key=lambda item: item[0])
    if not files:
        raise RuntimeError(f"Docling artifacts directory contains no model files: {root}")

    tree_hash = hashlib.sha256()
    total_bytes = 0
    for rel, size, file_path in files:
        with file_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        total_bytes += size
        tree_hash.update(f"{rel}\0{size}\0{digest}\n".encode("utf-8"))

    return {
        "source": "explicit_artifacts_path",
        "artifacts_path": str(root),
        "fingerprint_kind": "sha256_tree_content_v1",
        "sha256": tree_hash.hexdigest(),
        "file_count": len(files),
        "total_bytes": total_bytes,
    }


def build_docling_tesseract_ocr_converter(
    artifacts_path: Path | None = None,
    *,
    tessdata: Path | None = None,
    input_dir: Path | None = None,
    expected_ocr_sha256: str | None = OCR_SHA256,
    tesseract_cmd: str = DEFAULT_TESSERACT_CMD,
) -> tuple[Any, str, dict[str, Any]]:
    """Construct a CPU-only Docling TableFormer ACCURATE converter with Tesseract CLI OCR."""
    if find_spec("docling") is None:
        raise RuntimeError("Docling is missing. Install docling==2.156.0.")

    artifacts_identity = resolve_docling_artifacts_identity(artifacts_path)
    ocr_info = resolve_tesseract_cli(
        tesseract_cmd=tesseract_cmd,
        tessdata=tessdata,
        input_dir=input_dir,
        expected_ocr_sha256=expected_ocr_sha256,
    )
    ocr_info["docling_artifacts"] = artifacts_identity
    ocr_info["docling_artifacts_sha256"] = artifacts_identity["sha256"]

    from importlib import import_module

    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.document_converter import DocumentConverter, PdfFormatOption

    try:
        pipeline_options = import_module("docling.datamodel.pipeline_options")
    except ImportError as exc:
        raise RuntimeError(
            f"Installed Docling version does not support pipeline_options: {exc}"
        ) from exc

    for attr in ("OcrMode", "PdfPipelineOptions", "TableFormerMode", "TesseractCliOcrOptions"):
        if not hasattr(pipeline_options, attr):
            raise RuntimeError(
                f"Installed Docling version does not support {attr} required for Tesseract OCR."
            )

    ocr_options = pipeline_options.TesseractCliOcrOptions(
        lang=list(DOCLING_OCR_LANG),
        tesseract_cmd=ocr_info["tesseract_cmd"],
        path=ocr_info["tessdata_dir"],
        mode=pipeline_options.OcrMode.DEFAULT,
        scale=DOCLING_OCR_SCALE,
    )
    options = pipeline_options.PdfPipelineOptions(
        do_ocr=True,
        ocr_options=ocr_options,
        do_table_structure=True,
    )
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    options.table_structure_options.mode = pipeline_options.TableFormerMode.ACCURATE
    if artifacts_path is not None:
        options.artifacts_path = artifacts_path.resolve()

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    # Docling 2.156.0's TesseractOcrCliModel._set_languages runs `tesseract --list-langs`
    # without `--tessdata-dir`, so bind TESSDATA_PREFIX during pipeline preflight init.
    if hasattr(converter, "initialize_pipeline"):
        prev_prefix = os.environ.get("TESSDATA_PREFIX")
        os.environ["TESSDATA_PREFIX"] = ocr_info["tessdata_dir"]
        try:
            converter.initialize_pipeline(InputFormat.PDF)
        finally:
            if prev_prefix is None:
                os.environ.pop("TESSDATA_PREFIX", None)
            else:
                os.environ["TESSDATA_PREFIX"] = prev_prefix

    return converter, version("docling"), ocr_info


def extract_docling_tesseract_ocr_page(
    pdf_path: Path,
    page_number: int,
    *,
    artifacts_path: Path | None = None,
    tessdata: Path | None = None,
    input_dir: Path | None = None,
    expected_ocr_sha256: str | None = OCR_SHA256,
    tesseract_cmd: str = DEFAULT_TESSERACT_CMD,
    converter: Any = None,
    docling_version: str | None = None,
    ocr_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract one page using Docling TableFormer ACCURATE with Tesseract CLI OCR enabled."""
    if converter is None:
        converter, docling_version, ocr_info = build_docling_tesseract_ocr_converter(
            artifacts_path=artifacts_path,
            tessdata=tessdata,
            input_dir=input_dir,
            expected_ocr_sha256=expected_ocr_sha256,
            tesseract_cmd=tesseract_cmd,
        )

    from docling.datamodel.base_models import ConversionStatus

    started = perf_counter()
    result = converter.convert(pdf_path, page_range=(page_number, page_number))
    if result.status != ConversionStatus.SUCCESS:
        errors = getattr(result, "errors", [])
        raise RuntimeError(
            f"Docling Tesseract OCR conversion failed on {pdf_path.name} p{page_number}: {errors}"
        )

    markdown = result.document.export_to_markdown().strip()
    elapsed = round(perf_counter() - started, 6)

    ocr_cell_count = 0
    total_cell_count = 0
    for page_obj in getattr(result, "pages", []) or []:
        cells = list(getattr(page_obj, "cells", []) or [])
        if not cells:
            assembled = getattr(page_obj, "assembled", None)
            for element in getattr(assembled, "elements", []) or []:
                cluster = getattr(element, "cluster", None)
                cluster_cells = getattr(cluster, "cells", None) or []
                if cluster_cells:
                    cells.extend(cluster_cells)
                table_cells = getattr(element, "table_cells", None) or []
                if table_cells:
                    cells.extend(table_cells)
        total_cell_count += len(cells)
        ocr_cell_count += sum(1 for cell in cells if getattr(cell, "from_ocr", False))

    raw_ocr_score = getattr(getattr(result, "confidence", None), "ocr_score", None)
    ocr_score: float | None = (
        round(float(raw_ocr_score), 6)
        if isinstance(raw_ocr_score, (int, float)) and math.isfinite(float(raw_ocr_score))
        else None
    )

    numeric_token_count = len(
        [m for m in extract_numeric_mentions(markdown) if not m["is_year_like"]]
    )
    info = ocr_info or {}
    return {
        "extractor": "docling_tableformer_accurate_tesseract_ocr",
        "text": markdown,
        "sha256": hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        "seconds": elapsed,
        "docling_version": docling_version or "unknown",
        "tableformer_mode": "accurate",
        "device": "cpu",
        "do_ocr": True,
        "ocr_engine": info.get("engine", DOCLING_OCR_ENGINE),
        "ocr_lang": list(info.get("lang", DOCLING_OCR_LANG)),
        "ocr_mode": info.get("mode", DOCLING_OCR_MODE),
        "ocr_scale": info.get("scale", DOCLING_OCR_SCALE),
        "ocr_dpi": info.get("dpi", int(round(72 * DOCLING_OCR_SCALE))),
        "tesseract_version": info.get("tesseract_version"),
        "ocr_traineddata_sha256": info.get("traineddata_sha256"),
        "ocr_invoked": ocr_cell_count > 0 or ocr_score is not None,
        "ocr_cell_count": ocr_cell_count,
        "total_cell_count": total_cell_count,
        "ocr_score": ocr_score,
        "numeric_token_count": numeric_token_count,
        "docling_artifacts": info.get("docling_artifacts"),
        "docling_artifacts_sha256": info.get("docling_artifacts_sha256"),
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
        row_cov = sem.get("row_coverage_ratio")
        if isinstance(sem_ratio, float):
            row_part = f", rows={row_cov:.2f}" if isinstance(row_cov, float) else ""
            sem_cell = f"{sem_status} (align={sem_ratio:.2f}{row_part})"
        else:
            sem_cell = f"{sem_status} ({sem.get('unassessable_reason') or 'N/A'})"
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
                f"- **Row & column coverage:** complete={sem.get('completeness', {}).get('is_complete')}, "
                f"row_coverage={sem.get('row_coverage_ratio')}, "
                f"column_coverage={sem.get('column_coverage_ratio')}, "
                f"cell_coverage={sem.get('completeness', {}).get('cell_coverage_ratio')}, "
                f"rows_only_current={sem.get('rows_only_in_current', [])}, "
                f"rows_only_docling={sem.get('rows_only_in_docling', [])}, "
                f"cols_only_current={sem.get('columns_only_in_current', [])}, "
                f"cols_only_docling={sem.get('columns_only_in_docling', [])}, "
                f"values_only_current={len(sem.get('values_only_in_current', []))}, "
                f"values_only_docling={len(sem.get('values_only_in_docling', []))}",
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
