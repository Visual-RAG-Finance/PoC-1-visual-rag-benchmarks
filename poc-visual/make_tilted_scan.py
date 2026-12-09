"""Build an image-only PDF from the clean scan referenced by a tilted case."""

import argparse
import hashlib
import json
from pathlib import Path

import pymupdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Path to the tilted test case JSON file")
    args = parser.parse_args()
    case_path = args.case.resolve()
    case = json.loads(case_path.read_text(encoding="utf-8"))
    original = case["derived_from"]
    clean_path = case_path.parent / original["case_file"]
    clean = json.loads(clean_path.read_text(encoding="utf-8"))
    clean_pdf = clean_path.parent / clean["source_file"]
    with clean_pdf.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != clean["source_sha256"]:
            raise SystemExit(f"Source PDF checksum does not match the case: {clean_pdf}")

    degrees = original["rotation_degrees_clockwise"]
    scale = clean["render_dpi"] / 72
    transform = pymupdf.Matrix(scale, scale).prerotate(degrees)
    with pymupdf.open(clean_pdf) as source:
        clean_page = source[original["original_pdf_page"] - 1]
        tilted_image = clean_page.get_pixmap(matrix=transform)

    with pymupdf.open() as derived:
        page = derived.new_page(width=tilted_image.width / scale, height=tilted_image.height / scale)
        page.insert_image(page.rect, pixmap=tilted_image)
        derived.set_metadata({"title": f"Controlled scan tilt ({degrees:g} degrees clockwise)"})
        pdf_bytes = derived.tobytes(deflate=True, no_new_id=True)

    if hashlib.sha256(pdf_bytes).hexdigest() != case["source_sha256"]:
        raise SystemExit("Generated PDF checksum differs from the case. Check the PyMuPDF version.")
    destination = case_path.parent / case["source_file"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(pdf_bytes)
    print(f"Saved tilted PDF to {destination}")


if __name__ == "__main__":
    main()
