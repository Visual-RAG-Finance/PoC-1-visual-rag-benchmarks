"""Extract the digital PDF evidence for SCRUM-199 with Docling TableFormer."""

import argparse
import hashlib
import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", nargs="*", type=Path, help="Case JSON paths. Default: all digital cases."
    )
    parser.add_argument("--artifacts-path", type=Path, help="Use a downloaded Docling model cache.")
    args = parser.parse_args()

    case_paths = args.cases or sorted(
        (Path(__file__).resolve().parents[2] / "data" / "cases").glob("*-case.json")
    )
    cases = []
    for path in case_paths:
        case_path = path.resolve()
        case = json.loads(case_path.read_bytes())
        if "scan" in case:
            if args.cases:
                parser.error(f"{path.name} uses the Tesseract OCR path.")
            continue
        source = case_path.parent / case["source_file"]
        with source.open("rb") as pdf:
            source_hash = hashlib.file_digest(pdf, "sha256").hexdigest()
        if source_hash != case["source_sha256"]:
            parser.error(f"Source PDF checksum does not match: {source}")
        pages = [region["pdf_page"] for region in case.get("pages", [case])]
        if not pages or pages != sorted(set(pages)) or pages[0] < 1:
            parser.error(f"{path.name} must list PDF pages in ascending order without repeats.")
        cases.append((case_path.parent, case["id"], source, source_hash, pages))

    if find_spec("docling") is None:
        parser.exit(1, "Docling is missing. Install docling==2.156.0.\n")

    from docling.datamodel.accelerator_options import (
        AcceleratorDevice,
        AcceleratorOptions,
    )
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CPU)
    options.table_structure_options.mode = TableFormerMode.ACCURATE
    if args.artifacts_path:
        options.artifacts_path = args.artifacts_path.resolve()
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    docling_version = version("docling")

    for case_dir, case_id, source, source_hash, pages in cases:
        start = perf_counter()
        sections = []
        for page in pages:
            result = converter.convert(source, page_range=(page, page))
            if result.status != ConversionStatus.SUCCESS:
                raise SystemExit(f"{case_id} page {page}: {result.status}: {result.errors}")
            markdown = result.document.export_to_markdown().strip()
            if not markdown:
                raise SystemExit(f"{case_id} page {page}: Docling returned empty Markdown.")
            sections.append(f"# PDF page {page}\n\n{markdown}")

        data = ("\n\n".join(sections) + "\n").encode("utf-8")
        output = case_dir / "storage" / case_id
        output.mkdir(parents=True, exist_ok=True)
        (output / "docling.md").write_bytes(data)
        metadata = {
            "case_id": case_id,
            "pages": pages,
            "source_sha256": source_hash,
            "text_sha256": hashlib.sha256(data).hexdigest(),
            "docling_version": docling_version,
            "tableformer_mode": "accurate",
            "device": "cpu",
            "extraction_seconds": round(perf_counter() - start, 3),
        }
        (output / "docling.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{case_id}: saved Docling evidence for PDF pages {pages}")


if __name__ == "__main__":
    main()
