"""Render the source pages and evidence crops for a visual reading test case."""

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Path to the test case JSON file")
    args = parser.parse_args()
    case_path = args.case.resolve()
    case = json.loads(case_path.read_text(encoding="utf-8"))
    source_path = case_path.parent / case["source_file"]

    with source_path.open("rb") as source:
        source_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    if source_sha256 != case["source_sha256"]:
        raise SystemExit(f"Source PDF checksum does not match the case: {source_path}")

    output = case_path.parent / "storage" / case["id"]
    regions = case.get("pages", [case])
    if not regions:
        raise SystemExit("The case must include at least one source page.")
    dpi = case["render_dpi"]
    crop_kind = case.get("crop_kind", "table")
    if crop_kind not in ("table", "chart"):
        raise SystemExit("Crop kind must be 'table' or 'chart'.")
    crop_name = f"{crop_kind}-crop"

    with pymupdf.open(source_path) as document:
        crops: dict[int, pymupdf.Rect] = {}
        for region in regions:
            page_number = region["pdf_page"]
            if not 1 <= page_number <= len(document):
                raise SystemExit(f"PDF page {page_number} is outside the document.")
            if page_number in crops:
                raise SystemExit(f"PDF page {page_number} is listed more than once.")
            crop = pymupdf.Rect(region["crop_points"])
            if crop.is_empty or not document[page_number - 1].rect.contains(crop):
                raise SystemExit(f"Crop must fit inside PDF page {page_number}.")
            crops[page_number] = crop

        output.mkdir(parents=True, exist_ok=True)
        for page_number, crop in crops.items():
            page = document[page_number - 1]
            stem = "page" if len(crops) == 1 else f"page-{page_number:03d}"
            crop_stem = crop_name if len(crops) == 1 else f"{stem}-{crop_name}"
            page.get_pixmap(dpi=dpi).save(output / f"{stem}.png")
            page.get_pixmap(clip=crop, dpi=dpi).save(output / f"{crop_stem}.png")
            print(f"Saved PDF page {page_number} and its {crop_kind} crop to {output}")


if __name__ == "__main__":
    main()
