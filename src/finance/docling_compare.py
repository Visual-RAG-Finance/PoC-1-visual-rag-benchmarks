"""E3: Compare native Docling TableFormer extraction vs. PyMuPDF/Tesseract."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import Any

from src.finance.types import (
    extract_currencies,
    extract_numeric_mentions,
    extract_periods,
    extract_scales,
)

_MD_SEPARATOR_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{2,}")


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


def compare_page_texts(
    source: str,
    page: int,
    current_text: str,
    docling_markdown: str,
    *,
    current_seconds: float | None = None,
    docling_seconds: float | None = None,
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
        "row_alignment_comparison": {
            "structured_numeric_rows_delta": (
                docling_metrics["structured_numeric_rows"]
                - current_metrics["structured_numeric_rows"]
            ),
            "orphan_numeric_lines_delta": (
                docling_metrics["orphan_numeric_lines"] - current_metrics["orphan_numeric_lines"]
            ),
            "docling_table_count": docling_metrics["table_count"],
            "docling_mean_row_alignment_ratio": docling_metrics["mean_row_alignment_ratio"],
        },
    }


def extract_current_page(
    pdf_path: Path,
    page_number: int,
    *,
    tessdata: Path | None = None,
) -> dict[str, Any]:
    """Extract one page using the current PyMuPDF + Tesseract OCR fallback rule."""
    import pymupdf

    started = perf_counter()
    with pymupdf.open(pdf_path) as pdf:
        page = pdf[page_number - 1]
        text = page.get_text("text", sort=True)
        route = "text"
        if len(text.split()) < 30 and page.get_images():
            if tessdata is not None and tessdata.exists():
                layer = page.get_textpage_ocr(
                    language="eng", dpi=180, full=True, tessdata=str(tessdata)
                )
                text = page.get_text("text", textpage=layer, sort=True)
            route = "image"
    elapsed = round(perf_counter() - started, 6)
    return {
        "extractor": "pymupdf_tesseract",
        "route": route,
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

    verified_paths: dict[str, Path] = {}
    for source, _ in page_specs:
        if source not in docs_by_id:
            raise KeyError(f"Source {source!r} not found in manifest {manifest_path}.")
        if source not in verified_paths:
            doc = docs_by_id[source]
            pdf_path = (input_dir / doc["file"]).resolve()
            with pdf_path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != doc["sha256"]:
                raise ValueError(f"PDF checksum mismatch for {doc['file']}")
            verified_paths[source] = pdf_path

    converter, docling_version = build_docling_converter(artifacts_path=artifacts_path)
    comparisons: list[dict[str, Any]] = []
    for idx, (source, page_num) in enumerate(page_specs, start=1):
        pdf_path = verified_paths[source]
        cur = extract_current_page(pdf_path, page_num, tessdata=tessdata)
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
            evidence_id=f"E{idx}",
            enabled=True,
        )
        comp["current_route"] = cur["route"]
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
        "| ID | Source | Page | PyMuPDF Structured Rows / Orphans | Docling Tables (Align Ratio) | "
        "Docling Structured Rows / Orphans | Cur (s) | Docling (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in report.get("pages", []):
        cur_m = item["current_metrics"]
        doc_m = item["docling_metrics"]
        align = item["row_alignment_comparison"]
        align_ratio = align["docling_mean_row_alignment_ratio"]
        ratio_str = f"{align_ratio:.2f}" if align_ratio is not None else "N/A"
        cur_sec = item["timings"]["current_seconds"]
        doc_sec = item["timings"]["docling_seconds"]
        lines.append(
            f"| {item['evidence_id']} | `{item['source']}` | {item['page']} | "
            f"{cur_m['structured_numeric_rows']} / {cur_m['orphan_numeric_lines']} | "
            f"{align['docling_table_count']} ({ratio_str}) | "
            f"{doc_m['structured_numeric_rows']} / {doc_m['orphan_numeric_lines']} | "
            f"{cur_sec if cur_sec is not None else 'N/A'} | "
            f"{doc_sec if doc_sec is not None else 'N/A'} |"
        )
    lines.append("")
    for item in report.get("pages", []):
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
