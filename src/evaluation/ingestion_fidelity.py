"""CPU-only, zero-Ollama Ingestion Fidelity Evaluator for PoC 1."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from src.core.config import (
    DOCLING_MODELS_DIR,
    INGESTION_PROBES_PATH,
    PDFS_DIR,
    RESULTS_DIR,
    TESSDATA_DIR,
)
from src.indexing.extractors import MAX_CROP_DIM, DoclingPageExtractor
from src.indexing.ocr import compact_page_text
from src.indexing.pdf_index import build_index, load_index_meta
from src.retrieval.evidence import prepare_visual_crops
from src.retrieval.router import choose_route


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
    cleaned_lines = ["| " + " | ".join(row[idx] for idx in keep_cols) + " |" for row in padded]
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


def check_fact_preserved(text: str, fact: dict[str, Any]) -> dict[str, Any]:
    """Check whether a required text or numeric fact (including negative sign) is preserved."""
    label = str(fact.get("label", ""))
    raw_val = str(fact.get("value", "")).strip()
    kind = str(fact.get("kind", "number")).casefold()
    require_neg = bool(fact.get("negative", False))
    norm_text = re.sub(r"\s+", " ", text or "")

    if kind == "text":
        tokens = [re.escape(tok) for tok in raw_val.split() if tok]
        if not tokens:
            return {"label": label, "preserved": False, "matched_snippet": None, "sign_error": False}
        pat = re.compile(r"\s+".join(tokens), re.IGNORECASE)
        m = pat.search(norm_text)
        return {
            "label": label,
            "preserved": m is not None,
            "matched_snippet": m.group(0) if m else None,
            "sign_error": False,
        }

    core = raw_val.strip().lstrip("$-(").rstrip(")")
    has_pct = core.endswith("%")
    core_digits = core[:-1].strip() if has_pct else core
    pct_suffix = r"\s*%" if has_pct else r"(?:\s*%)?"
    escaped_core = re.escape(core_digits)
    currency = r"(?:US\$|\$|£|€|¥)?\s*"

    if require_neg:
        neg_pat = re.compile(
            rf"(?:\(\s*{currency}{escaped_core}\s*\){pct_suffix}"
            rf"|-\s*{currency}{escaped_core}{pct_suffix})"
        )
        m_neg = neg_pat.search(norm_text)
        if m_neg:
            return {
                "label": label,
                "preserved": True,
                "matched_snippet": m_neg.group(0),
                "sign_error": False,
            }
        bare_pat = re.compile(rf"(?<!\d){escaped_core}(?!\d)")
        m_bare = bare_pat.search(norm_text)
        return {
            "label": label,
            "preserved": False,
            "matched_snippet": m_bare.group(0) if m_bare else None,
            "sign_error": m_bare is not None,
        }

    pos_pat = re.compile(rf"(?<!\d){escaped_core}{pct_suffix if has_pct else ''}(?!\d)")
    m_pos = pos_pat.search(norm_text)
    return {
        "label": label,
        "preserved": m_pos is not None,
        "matched_snippet": m_pos.group(0) if m_pos else None,
        "sign_error": False,
    }


def parse_markdown_tables(md_text: str) -> list[tuple[list[str], list[list[str]]]]:
    """Parse Markdown pipe tables into (headers, data_rows) tuples."""
    tables: list[tuple[list[str], list[list[str]]]] = []
    block: list[str] = []

    def _flush() -> None:
        nonlocal block
        if len(block) >= 3:
            rows = [
                [cell.strip() for cell in line.strip().strip("|").split("|")]
                for line in block
            ]
            sep_idx = next(
                (
                    i
                    for i, r in enumerate(rows)
                    if r and all(re.fullmatch(r":?-{2,}:?", c) or not c for c in r)
                ),
                None,
            )
            if sep_idx is not None and sep_idx >= 1:
                header_rows = rows[:sep_idx]
                col_count = max(len(r) for r in rows)
                merged_headers = []
                for col_i in range(col_count):
                    parts = [
                        hr[col_i].strip()
                        for hr in header_rows
                        if col_i < len(hr) and hr[col_i].strip()
                    ]
                    merged_headers.append(" ".join(parts))
                data_rows = [
                    r + [""] * (col_count - len(r))
                    for r in rows[sep_idx + 1 :]
                ]
                tables.append((merged_headers, data_rows))
        block = []

    for raw_line in (md_text or "").splitlines():
        stripped = raw_line.strip()
        if "|" in stripped and stripped.startswith("|"):
            block.append(stripped)
        else:
            _flush()
    _flush()
    return tables


def _lookup_markdown_cell(
    tables: list[tuple[list[str], list[list[str]]]],
    row_contains: str,
    col_header: str,
    expected_value: str,
) -> bool:
    """Return True if any parsed Markdown table matches (row_contains, col_header) -> expected_value."""
    row_needle = row_contains.casefold()
    col_needle = col_header.casefold()
    val_needle = re.sub(r"\s+", "", expected_value).lstrip("$")

    for headers, data_rows in tables:
        matching_cols = [idx for idx, hdr in enumerate(headers) if col_needle in hdr.casefold()]
        if not matching_cols:
            continue
        for row in data_rows:
            row_text = " ".join(row).casefold()
            if row_needle not in row_text:
                continue
            for col_idx in matching_cols:
                if col_idx < len(row):
                    cell_clean = re.sub(r"\s+", "", row[col_idx]).lstrip("$")
                    if val_needle in cell_clean:
                        return True
    return False


def evaluate_table_alignment(
    page: Any,
    compact_text: str,
    table_cells: list[dict[str, Any]],
    docling_md: str | None = None,
) -> dict[str, Any]:
    """Evaluate table cell alignment across flat text, PyMuPDF Markdown tables, and optional Docling."""
    if not table_cells:
        return {
            "applicable": False,
            "cell_count": 0,
            "flat_text_hits": 0,
            "note_traps_flagged": 0,
            "pymupdf_tables_hits": 0,
            "docling_hits": None,
        }

    lines = compact_text.splitlines()
    flat_hits = 0
    note_traps_flagged = 0
    for cell in table_cells:
        row_needle = str(cell["row_contains"]).casefold()
        val_str = str(cell["value"]).strip()
        val_core = val_str.strip("()$")
        matched_line = next(
            (ln for ln in lines if row_needle in ln.casefold() and val_core in ln),
            None,
        )
        if matched_line is not None:
            flat_hits += 1
            if cell.get("has_note_col_trap") and "|" not in matched_line:
                after_label = matched_line.casefold().split(row_needle, 1)[-1]
                before_val = after_label.split(val_core.casefold(), 1)[0]
                if re.search(r"\b\d{1,2}\b", before_val):
                    note_traps_flagged += 1

    pymupdf_hits = 0
    pymupdf_parser = "none"
    if page is not None:
        md_text, pymupdf_parser = extract_page_markdown(page, compact_text)
        md_tables = parse_markdown_tables(md_text)
        for cell in table_cells:
            if _lookup_markdown_cell(
                md_tables,
                str(cell["row_contains"]),
                str(cell["col_header"]),
                str(cell["value"]),
            ):
                pymupdf_hits += 1

    docling_hits: int | None = None
    if docling_md:
        doc_tables = parse_markdown_tables(docling_md)
        docling_hits = sum(
            1
            for cell in table_cells
            if _lookup_markdown_cell(
                doc_tables,
                str(cell["row_contains"]),
                str(cell["col_header"]),
                str(cell["value"]),
            )
        )

    return {
        "applicable": True,
        "cell_count": len(table_cells),
        "flat_text_hits": flat_hits,
        "note_traps_flagged": note_traps_flagged,
        "pymupdf_parser": pymupdf_parser,
        "pymupdf_tables_hits": pymupdf_hits,
        "docling_hits": docling_hits,
    }


def evaluate_page_classification_and_routing(
    row: dict[str, Any], probe: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate indexed page_type, orientation rotation, and two-sided router accuracy."""
    actual_type = str(row.get("route", ""))
    expected_type = str(probe.get("expected_page_type", ""))
    actual_rot = int(row.get("rotation", 0))
    expected_rot = int(probe.get("expected_rotation", 0))
    actual_route = choose_route(str(probe.get("question", "")), [row])
    expected_route = str(probe.get("expected_route", ""))

    return {
        "page_type_match": actual_type == expected_type,
        "actual_page_type": actual_type,
        "expected_page_type": expected_type,
        "rotation_match": actual_rot == expected_rot,
        "actual_rotation": actual_rot,
        "expected_rotation": expected_rot,
        "route_match": actual_route == expected_route,
        "actual_route": actual_route,
        "expected_route": expected_route,
        "ocr_quality": float(row.get("ocr_quality", 1.0)),
    }


def evaluate_visual_crop_integrity(
    crop_path: Path, expected_orientation: str | None
) -> dict[str, Any]:
    """Inspect rendered PNG crop dimensions, orientation, non-blank ink ratio, and border padding."""
    if not crop_path.is_file():
        return {"exists": False, "passed": False, "reason": "missing_crop"}

    with Image.open(crop_path) as img:
        gray = img.convert("L")
        width, height = gray.size
        get_data = getattr(gray, "get_flattened_data", gray.getdata)
        pixels = list(get_data())

    total = max(1, len(pixels))
    non_white = sum(1 for p in pixels if p < 248)
    non_blank_ratio = round(non_white / total, 4)

    within_max_dim = max(width, height) <= MAX_CROP_DIM
    if expected_orientation == "landscape":
        orientation_ok = width >= height
    elif expected_orientation == "portrait":
        orientation_ok = height >= width
    else:
        orientation_ok = True

    top_dark = sum(1 for x in range(width) if pixels[x] < 128) / max(1, width)
    bottom_dark = sum(1 for x in range(width) if pixels[(height - 1) * width + x] < 128) / max(1, width)
    left_dark = sum(1 for y in range(height) if pixels[y * width] < 128) / max(1, height)
    right_dark = sum(1 for y in range(height) if pixels[y * width + (width - 1)] < 128) / max(1, height)
    clipped_edges = sum(1 for ratio in (top_dark, bottom_dark, left_dark, right_dark) if ratio > 0.80)
    padding_intact = clipped_edges <= 1

    passed = (
        within_max_dim
        and orientation_ok
        and (0.02 <= non_blank_ratio <= 0.98)
        and padding_intact
    )
    return {
        "exists": True,
        "size": [width, height],
        "bytes": crop_path.stat().st_size,
        "within_max_dim": within_max_dim,
        "orientation_ok": orientation_ok,
        "expected_orientation": expected_orientation,
        "non_blank_ratio": non_blank_ratio,
        "padding_intact": padding_intact,
        "passed": passed,
    }


def build_crop_contact_sheet(
    crop_records: list[dict[str, Any]], out_path: Path, cols: int = 3
) -> Path:
    """Render a Pillow-only contact sheet grid of visual crops with dimensions and status."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h = 440, 320
    pad = 16
    header_h = 42

    if not crop_records:
        canvas = Image.new("RGB", (cell_w, 120), color=(248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        draw.text((20, 48), "No visual crops generated.", fill=(30, 41, 59))
        canvas.save(out_path, format="PNG")
        return out_path

    rows = (len(crop_records) + cols - 1) // cols
    canvas_w = cols * cell_w + (cols + 1) * pad
    canvas_h = rows * cell_h + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    for idx, rec in enumerate(crop_records):
        row_i = idx // cols
        col_i = idx % cols
        x0 = pad + col_i * (cell_w + pad)
        y0 = pad + row_i * (cell_h + pad)
        draw.rectangle((x0, y0, x0 + cell_w, y0 + cell_h), fill=(255, 255, 255), outline=(203, 213, 225))

        status = "PASS" if rec.get("passed") else "WARN"
        badge_color = (22, 163, 74) if rec.get("passed") else (217, 119, 6)
        size = rec.get("size", [0, 0])
        kb = round(rec.get("bytes", 0) / 1024, 1)
        label = f"{rec.get('probe_id', '?')} ({rec.get('linked_question_id', '')}) | {size[0]}x{size[1]} | {kb} KB | {status}"
        draw.text((x0 + 10, y0 + 12), label, fill=badge_color)

        crop_path = Path(str(rec.get("crop_path", "")))
        if crop_path.is_file():
            with Image.open(crop_path) as thumb:
                thumb_rgb = thumb.convert("RGB")
                thumb_rgb.thumbnail((cell_w - 20, cell_h - header_h - 14), Image.Resampling.LANCZOS)
                tx = x0 + (cell_w - thumb_rgb.width) // 2
                ty = y0 + header_h + (cell_h - header_h - thumb_rgb.height) // 2
                canvas.paste(thumb_rgb, (tx, ty))

    canvas.save(out_path, format="PNG")
    return out_path


def build_attribution_matrix(
    probe_results: list[dict[str, Any]], responses_jsonl: Path | None
) -> dict[str, Any]:
    """Attribute Run/QA outcomes to ingestion gaps, retrieval rank gaps, or 4B/3B model limits."""
    if responses_jsonl is None or not responses_jsonl.is_file():
        return {"available": False, "counts": {}, "items": []}

    resp_by_id: dict[str, dict[str, Any]] = {}
    for line in responses_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            resp_by_id[str(obj.get("id", ""))] = obj

    counts = {
        "end_to_end_answered": 0,
        "ingestion_table_or_ocr_gap": 0,
        "retrieval_rank_gap": 0,
        "model_limit_4b_3b": 0,
    }
    items: list[dict[str, Any]] = []

    for probe in probe_results:
        qid = str(probe.get("linked_question_id", ""))
        rec = resp_by_id.get(qid)
        if rec is None:
            continue

        facts_ok = probe["facts_preserved"] == probe["facts_total"] and probe["sign_errors"] == 0
        table_ok = (
            not probe["table"]["applicable"]
            or probe["table"]["pymupdf_tables_hits"] == probe["table"]["cell_count"]
            or (
                probe["table"].get("docling_hits") is not None
                and probe["table"]["docling_hits"] == probe["table"]["cell_count"]
            )
        )
        ingestion_clean = facts_ok and table_ok and probe["classification"]["route_match"]

        expected_pid = f"{probe['doc_id']}::p{probe['page']}"
        cands = rec.get("candidates", [])
        rank_1 = bool(cands and cands[0].get("page_id") == expected_pid)
        routed_status = rec.get("routed_result", {}).get("status")

        if not ingestion_clean:
            bucket = "ingestion_table_or_ocr_gap"
        elif not rank_1:
            bucket = "retrieval_rank_gap"
        elif routed_status != "answered":
            bucket = "model_limit_4b_3b"
        else:
            bucket = "end_to_end_answered"

        counts[bucket] += 1
        items.append(
            {
                "probe_id": probe["probe_id"],
                "question_id": qid,
                "ingestion_clean": ingestion_clean,
                "rank_1": rank_1,
                "routed_status": routed_status,
                "bucket": bucket,
            }
        )

    return {"available": True, "counts": counts, "items": items}


def evaluate_acceptance_gates(summary: dict[str, Any]) -> dict[str, Any]:
    """Evaluate deterministic G1-G7 PASS / CONDITIONAL / FAIL gates for isolated PoC 1."""
    gates: list[dict[str, Any]] = []

    dig_pct = float(summary["digital_facts"]["preservation_rate"]) * 100.0
    dig_signs = int(summary["digital_facts"]["sign_errors"])
    g1 = "PASS" if (dig_pct >= 95.0 and dig_signs == 0) else (
        "CONDITIONAL" if (dig_pct >= 85.0 and dig_signs == 0) else "FAIL"
    )
    gates.append({"id": "G1", "name": "Digital Fact & Sign Preservation", "status": g1, "value": f"{dig_pct:.1f}% (sign_errors={dig_signs})"})

    ocr_pct = float(summary["scanned_ocr"]["preservation_rate"]) * 100.0
    clean_ocr_pct = float(summary["scanned_ocr"]["clean_scan_rate"]) * 100.0
    g2 = "PASS" if ocr_pct >= 85.0 else (
        "CONDITIONAL" if (ocr_pct >= 70.0 and clean_ocr_pct >= 85.0) else "FAIL"
    )
    gates.append({"id": "G2", "name": "Scanned OCR Numeric & Sign Recall", "status": g2, "value": f"{ocr_pct:.1f}% (clean={clean_ocr_pct:.1f}%)"})

    tbl_pct = float(summary["table_alignment"]["pymupdf_tables_rate"]) * 100.0
    doc_rate = summary["table_alignment"].get("docling_rate")
    doc_pct = float(doc_rate) * 100.0 if doc_rate is not None else None
    best_md_pct = max(tbl_pct, doc_pct) if doc_pct is not None else tbl_pct
    flat_pct = float(summary["table_alignment"]["flat_text_rate"]) * 100.0
    g3 = "PASS" if best_md_pct >= 90.0 else (
        "CONDITIONAL" if (best_md_pct >= 70.0 or flat_pct >= 90.0) else "FAIL"
    )
    g3_val = (
        f"Docling-MD={doc_pct:.1f}% (PyMuPDF-MD={tbl_pct:.1f}%, flat={flat_pct:.1f}%)"
        if doc_pct is not None
        else f"PyMuPDF-MD={tbl_pct:.1f}% (flat={flat_pct:.1f}%)"
    )
    gates.append({"id": "G3", "name": "Table Cell-Alignment & Structure", "status": g3, "value": g3_val})

    cls_pct = float(summary["classification"]["page_type_accuracy"]) * 100.0
    rot_pct = float(summary["classification"]["rotation_accuracy"]) * 100.0
    g4 = "PASS" if (cls_pct >= 95.0 and rot_pct == 100.0) else (
        "CONDITIONAL" if (cls_pct >= 85.0 and rot_pct >= 85.0) else "FAIL"
    )
    gates.append({"id": "G4", "name": "Page Classification & Auto-Rotation", "status": g4, "value": f"type={cls_pct:.1f}%, rot={rot_pct:.1f}%"})

    route_pct = float(summary["classification"]["route_accuracy"]) * 100.0
    charts_pct = float(summary["classification"]["pure_chart_visual_rate"]) * 100.0
    g5 = "PASS" if (route_pct >= 90.0 and charts_pct == 100.0) else (
        "CONDITIONAL" if (route_pct >= 80.0 and charts_pct == 100.0) else "FAIL"
    )
    gates.append({"id": "G5", "name": "Two-Sided Router Accuracy", "status": g5, "value": f"route={route_pct:.1f}% (charts={charts_pct:.1f}%)"})

    crop_pct = float(summary["visual_crops"]["integrity_rate"]) * 100.0
    g6 = "PASS" if crop_pct == 100.0 else ("CONDITIONAL" if crop_pct >= 90.0 else "FAIL")
    gates.append({"id": "G6", "name": "Visual Crop Integrity", "status": g6, "value": f"{crop_pct:.1f}%"})

    idx_s = float(summary["index_meta"].get("index_seconds", 0.0))
    idx_mb = float(summary["index_meta"].get("index_disk_bytes", 0)) / (1024 * 1024)
    g7 = "PASS" if (idx_s < 120.0 and idx_mb < 10.0) else ("CONDITIONAL" if idx_s < 180.0 else "FAIL")
    gates.append({"id": "G7", "name": "4 GB Hardware & Index Footprint", "status": g7, "value": f"{idx_s:.2f}s CPU, {idx_mb:.2f} MB SQLite"})

    statuses = [g["status"] for g in gates]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif all(s == "PASS" for s in statuses):
        overall = "PASS"
    elif statuses.count("PASS") >= 5:
        overall = "CONDITIONAL PASS"
    else:
        overall = "FAIL"

    return {"overall_verdict": overall, "gates": gates}


def render_fidelity_report_md(
    probe_results: list[dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    """Render a clean Markdown Ingestion Fidelity audit report."""
    verdict = summary["acceptance"]
    lines = [
        "# PoC 1 CPU-Only Ingestion Fidelity Report (Zero LLM)",
        "",
        f"- **Overall PoC 1 Verdict:** **`{verdict['overall_verdict']}`**",
        f"- **Probes Evaluated:** `{summary['total_probes']}` (`{summary['index_meta'].get('total_pages', 0)}` indexed pages)",
        f"- **CPU Index Time / Footprint:** `{summary['index_meta'].get('index_seconds', 0)} s` / `{round(summary['index_meta'].get('index_disk_bytes', 0) / (1024 * 1024), 2)} MB`",
        "",
        "## Acceptance Gates (G1–G7)",
        "",
        "| Gate | Dimension | Measured | Status |",
        "| :---: | :--- | :--- | :---: |",
    ]
    for g in verdict["gates"]:
        lines.append(f"| **{g['id']}** | {g['name']} | {g['value']} | **{g['status']}** |")

    lines.extend(
        [
            "",
            "## Per-Probe Ingestion Audit",
            "",
            "| Probe | Q-ID | Category | Facts Preserved | Sign Errs | Table Cells (Flat / MD) | Type / Rot / Route | Crop |",
            "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for pr in probe_results:
        cls = pr["classification"]
        tbl = pr["table"]
        if tbl["applicable"]:
            doc_str = f" / Doc:{tbl['docling_hits']}/{tbl['cell_count']}" if tbl.get("docling_hits") is not None else ""
            tbl_str = f"{tbl['flat_text_hits']}/{tbl['cell_count']} / {tbl['pymupdf_tables_hits']}/{tbl['cell_count']}{doc_str}"
        else:
            tbl_str = "—"
        cls_str = f"{'OK' if cls['page_type_match'] else 'ERR'} / {'OK' if cls['rotation_match'] else 'ERR'} / {'OK' if cls['route_match'] else 'ERR'}"
        crop_str = "PASS" if (pr["crop"] and pr["crop"]["passed"]) else ("WARN" if pr["crop"] else "—")
        lines.append(
            f"| {pr['probe_id']} | {pr['linked_question_id']} | {pr['category']} | "
            f"{pr['facts_preserved']}/{pr['facts_total']} | {pr['sign_errors']} | "
            f"{tbl_str} | {cls_str} | {crop_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_ingestion_fidelity(args: argparse.Namespace) -> Path:
    """Execute CPU-only Ingestion Fidelity evaluation and write JSON, Markdown, and contact sheet."""
    import pymupdf

    probes: list[dict[str, Any]] = json.loads(args.probes.read_bytes())
    started = datetime.now(UTC)
    run_dir = args.output_dir or (RESULTS_DIR / f"{started:%Y%m%dT%H%M%SZ}-ingestion-fidelity")
    run_dir.mkdir(parents=True, exist_ok=True)
    index_path = run_dir / "index.sqlite"

    if args.index:
        src_idx = args.index.resolve()
        if not src_idx.is_file():
            raise FileNotFoundError(f"Index not found: {src_idx}")
        if src_idx != index_path.resolve():
            index_path.write_bytes(src_idx.read_bytes())
        index_meta = load_index_meta(index_path)
    else:
        index_meta = build_index(args.pdfs_dir, args.tessdata_dir, index_path)

    docling = (
        DoclingPageExtractor(
            cache_dir=run_dir / "docling_cache",
            enabled=True,
            artifacts_path=args.docling_artifacts_path,
        )
        if args.use_docling
        else None
    )

    probe_results: list[dict[str, Any]] = []
    crop_records: list[dict[str, Any]] = []
    open_pdfs: dict[str, Any] = {}

    try:
        with sqlite3.connect(index_path) as database:
            doc_files = {
                str(did): str(fname)
                for did, fname in database.execute("SELECT doc_id, file FROM documents").fetchall()
            }
            for probe in probes:
                doc_id = str(probe["doc_id"])
                page_num = int(probe["page"])
                row_tup = database.execute(
                    "SELECT doc_id, page, route, body, doc_profile, heading, word_count, "
                    "image_count, rotation, ocr_quality, img_area_ratio "
                    "FROM pages WHERE doc_id = ? AND page = ? LIMIT 1",
                    (doc_id, page_num),
                ).fetchone()
                if row_tup is None:
                    raise ValueError(f"Probe target missing from index: {doc_id}::p{page_num}")

                row = {
                    "page_id": f"{row_tup[0]}::p{row_tup[1]}",
                    "doc_id": row_tup[0],
                    "file": doc_files.get(row_tup[0], f"{row_tup[0]}.pdf"),
                    "source": row_tup[0],
                    "page": row_tup[1],
                    "route": row_tup[2],
                    "body": row_tup[3],
                    "doc_profile": row_tup[4],
                    "heading": row_tup[5],
                    "word_count": row_tup[6],
                    "image_count": row_tup[7],
                    "rotation": int(row_tup[8]),
                    "ocr_quality": float(row_tup[9]),
                    "img_area_ratio": float(row_tup[10]),
                }

                compact_text = compact_page_text(str(row["body"]))
                fact_checks = [check_fact_preserved(compact_text, f) for f in probe.get("required_facts", [])]
                facts_preserved = sum(1 for fc in fact_checks if fc["preserved"])
                sign_errors = sum(1 for fc in fact_checks if fc["sign_error"])

                pdf_file = args.pdfs_dir / row["file"]
                pdf_page = None
                if pdf_file.is_file():
                    if doc_id not in open_pdfs:
                        open_pdfs[doc_id] = pymupdf.open(pdf_file)
                    pdf_doc = open_pdfs[doc_id]
                    if 1 <= page_num <= len(pdf_doc):
                        pdf_page = pdf_doc[page_num - 1]

                docling_md: str | None = None
                if docling is not None and row["route"] == "text" and probe.get("table_cells"):
                    docling_md, _ = docling.extract_page(pdf_file, doc_id, page_num)

                table_eval = evaluate_table_alignment(
                    pdf_page, compact_text, probe.get("table_cells", []), docling_md=docling_md
                )
                cls_eval = evaluate_page_classification_and_routing(row, probe)

                crop_eval: dict[str, Any] | None = None
                if probe.get("requires_visual_crop") and pdf_file.is_file():
                    crop_ev, _ = prepare_visual_crops(
                        [row], args.pdfs_dir, run_dir / "crops", probe["probe_id"], max_pages=1
                    )
                    crop_path = Path(crop_ev[0]["crop_path"])
                    crop_eval = evaluate_visual_crop_integrity(
                        crop_path, probe.get("expected_crop_orientation")
                    )
                    crop_eval["crop_path"] = str(crop_path)
                    crop_records.append(
                        {
                            "probe_id": probe["probe_id"],
                            "linked_question_id": probe["linked_question_id"],
                            **crop_eval,
                        }
                    )

                probe_results.append(
                    {
                        "probe_id": probe["probe_id"],
                        "linked_question_id": probe["linked_question_id"],
                        "category": probe["category"],
                        "doc_id": doc_id,
                        "page": page_num,
                        "facts_total": len(fact_checks),
                        "facts_preserved": facts_preserved,
                        "sign_errors": sign_errors,
                        "fact_checks": fact_checks,
                        "table": table_eval,
                        "classification": cls_eval,
                        "crop": crop_eval,
                    }
                )
    finally:
        for pdf_doc in open_pdfs.values():
            pdf_doc.close()

    contact_sheet_path = build_crop_contact_sheet(crop_records, run_dir / "crops_contact_sheet.png")

    dig_probes = [p for p in probe_results if p["classification"]["expected_page_type"] == "text"]
    img_probes = [p for p in probe_results if p["classification"]["expected_page_type"] == "image"]
    clean_img_probes = [p for p in img_probes if p["classification"]["expected_rotation"] == 0]
    tbl_probes = [p for p in probe_results if p["table"]["applicable"]]
    chart_probes = [p for p in probe_results if p["category"] == "visual_chart"]

    dig_total = sum(p["facts_total"] for p in dig_probes)
    dig_ok = sum(p["facts_preserved"] for p in dig_probes)
    img_total = sum(p["facts_total"] for p in img_probes)
    img_ok = sum(p["facts_preserved"] for p in img_probes)
    clean_img_total = sum(p["facts_total"] for p in clean_img_probes)
    clean_img_ok = sum(p["facts_preserved"] for p in clean_img_probes)
    tbl_total = sum(p["table"]["cell_count"] for p in tbl_probes)
    tbl_flat_ok = sum(p["table"]["flat_text_hits"] for p in tbl_probes)
    tbl_md_ok = sum(p["table"]["pymupdf_tables_hits"] for p in tbl_probes)
    doc_applicable = [p for p in tbl_probes if p["table"].get("docling_hits") is not None]
    tbl_doc_ok = sum(int(p["table"]["docling_hits"]) for p in doc_applicable) if doc_applicable else None
    tbl_doc_total = sum(p["table"]["cell_count"] for p in doc_applicable) if doc_applicable else 0

    summary: dict[str, Any] = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "total_probes": len(probe_results),
        "index_meta": index_meta,
        "digital_facts": {
            "preserved": dig_ok,
            "total": dig_total,
            "preservation_rate": round(dig_ok / max(1, dig_total), 4),
            "sign_errors": sum(p["sign_errors"] for p in dig_probes),
        },
        "scanned_ocr": {
            "preserved": img_ok,
            "total": img_total,
            "preservation_rate": round(img_ok / max(1, img_total), 4),
            "clean_scan_rate": round(clean_img_ok / max(1, clean_img_total), 4),
            "sign_errors": sum(p["sign_errors"] for p in img_probes),
        },
        "table_alignment": {
            "cells_total": tbl_total,
            "flat_text_hits": tbl_flat_ok,
            "flat_text_rate": round(tbl_flat_ok / max(1, tbl_total), 4),
            "pymupdf_tables_hits": tbl_md_ok,
            "pymupdf_tables_rate": round(tbl_md_ok / max(1, tbl_total), 4),
            "docling_hits": tbl_doc_ok,
            "docling_rate": round(tbl_doc_ok / max(1, tbl_doc_total), 4) if tbl_doc_ok is not None else None,
            "note_traps_flagged": sum(p["table"]["note_traps_flagged"] for p in tbl_probes),
        },
        "classification": {
            "page_type_accuracy": round(
                sum(1 for p in probe_results if p["classification"]["page_type_match"])
                / max(1, len(probe_results)),
                4,
            ),
            "rotation_accuracy": round(
                sum(1 for p in probe_results if p["classification"]["rotation_match"])
                / max(1, len(probe_results)),
                4,
            ),
            "route_accuracy": round(
                sum(1 for p in probe_results if p["classification"]["route_match"])
                / max(1, len(probe_results)),
                4,
            ),
            "pure_chart_visual_rate": round(
                sum(1 for p in chart_probes if p["classification"]["actual_route"] == "visual")
                / max(1, len(chart_probes)),
                4,
            ),
        },
        "visual_crops": {
            "total": len(crop_records),
            "passed": sum(1 for c in crop_records if c["passed"]),
            "integrity_rate": round(
                sum(1 for c in crop_records if c["passed"]) / max(1, len(crop_records)), 4
            ),
            "contact_sheet": str(contact_sheet_path),
        },
        "attribution": build_attribution_matrix(probe_results, args.responses),
        "probes": probe_results,
    }
    summary["acceptance"] = evaluate_acceptance_gates(summary)

    (run_dir / "fidelity_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "fidelity_report.md").write_text(
        render_fidelity_report_md(probe_results, summary), encoding="utf-8"
    )
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="Existing SQLite index to audit (or build fresh)")
    parser.add_argument("--probes", type=Path, default=INGESTION_PROBES_PATH)
    parser.add_argument("--responses", type=Path, help="Optional responses.jsonl for attribution matrix")
    parser.add_argument("--pdfs-dir", type=Path, default=PDFS_DIR)
    parser.add_argument("--tessdata-dir", type=Path, default=TESSDATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--use-docling", action="store_true")
    parser.add_argument(
        "--docling-artifacts-path",
        type=Path,
        default=DOCLING_MODELS_DIR if DOCLING_MODELS_DIR.is_dir() else None,
        help="Local offline Docling artifacts directory (default: models/docling if present)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_dir = run_ingestion_fidelity(parse_args(argv))
    print(f"Ingestion fidelity audit complete: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
