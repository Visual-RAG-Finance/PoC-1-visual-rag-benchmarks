"""Retest two holdout failures with source checks and page-to-answer timings."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from urllib.error import URLError
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    import pymupdf


BUDGET_CASE = "cambodia-health-budget-variance"
SCAN_CASE = "cambodia-scan-ending-cash"
UNIT = "Amount in million Riels"
INTEGER = re.compile(r"(?:\d+|\d{1,3}(?:,\d{3})+)")
SCAN_FIELDS = {
    "type": "object",
    "properties": {key: {"type": "string"} for key in ("amount", "currency", "scale")},
    "required": ["amount", "currency", "scale"],
}


def only_match(page: pymupdf.Page, text: str) -> pymupdf.Rect:
    matches = page.search_for(text)
    if len(matches) != 1:
        raise ValueError(f"Expected one page location for {text!r}, found {len(matches)}.")
    return matches[0]


def read_budget(page: pymupdf.Page) -> dict:
    """Read the source cells by their page positions, then check the signed difference."""
    from pymupdf import Rect

    only_match(page, UNIT)
    row = only_match(page, "Ministry of Health")
    actual = only_match(page, "Actual 2024")
    prior = only_match(page, "Actual 2023")
    printed = only_match(page, "Different Act VS")
    final_headers = [
        rect
        for rect in page.search_for("Final Budget")
        if rect.x1 < actual.x0 and abs(rect.y0 - actual.y0) <= actual.height
    ]
    if len(final_headers) != 1:
        raise ValueError("Could not separate the Final Budget header from the variance header.")
    final = final_headers[0]
    final_year = Rect(final.x0, final.y1, final.x1, final.y1 + final.height + 2)
    if page.get_text(clip=final_year).strip() != "2024":
        raise ValueError("The Final Budget column does not have a verified 2024 header.")
    headers = {
        "final_budget_2024": final,
        "actual_2024": actual,
        "actual_2023": prior,
        "printed_variance": printed,
    }
    if not final.x1 < actual.x0 < prior.x0 < printed.x0 or row.y0 <= prior.y1:
        raise ValueError("The row and year columns do not have the expected order.")

    words = page.get_text("words", clip=Rect(0, row.y0 - 2, page.rect.x1, row.y1 + 2))
    cells = {}
    for name, header in headers.items():
        candidates = [
            word
            for word in words
            if abs(word[2] - header.x1) < header.width / 2
            and INTEGER.fullmatch(word[4].strip("()"))
        ]
        if len(candidates) != 1:
            raise ValueError(f"The Ministry of Health row has no unique value for {name}.")
        x0, y0, x1, y1, printed_value, *_ = candidates[0]
        signed = int(printed_value.strip("()").replace(",", ""))
        cells[name] = {
            "value": -signed if printed_value.startswith("(") else signed,
            "header_box": list(header),
            "value_box": [x0, y0, x1, y1],
        }
    variance = cells["actual_2024"]["value"] - cells["final_budget_2024"]["value"]
    if variance != cells["printed_variance"]["value"]:
        raise ValueError("The verified 2024 columns disagree with the printed variance.")
    return {"amount": variance, "currency": "KHR", "scale": "million", "verified_cells": cells}


def read_scan_answer(content: str) -> dict | None:
    """Accept only a complete amount in the currency and scale printed on this page."""
    try:
        fields = json.loads(content)
    except ValueError:
        return None
    if not isinstance(fields, dict):
        return None
    amount, currency, scale = (fields.get(key) for key in ("amount", "currency", "scale"))
    if not all(isinstance(item, str) for item in (amount, currency, scale)):
        return None
    if (
        not INTEGER.fullmatch(amount.strip())
        or currency.strip().casefold()
        not in {"khr", "riel", "riels", "cambodian riel", "cambodian riels"}
        or scale.strip().casefold() not in {"million", "millions"}
    ):
        return None
    return {"amount": int(amount.strip().replace(",", "")), "currency": "KHR", "scale": "million"}


def answer_scan(
    question: str, header: str, call: Callable[[str], dict]
) -> tuple[dict | None, list[dict]]:
    prompt = (
        "Use only the attached crop. " + question + " Return the amount as printed, its "
        "currency and its scale in the requested JSON fields. Use an empty string for "
        "any field the supplied evidence does not support."
    )
    attempts = []
    for prompt_text in (
        prompt,
        prompt + f" The source page's table header reads: {header}. Read the target "
        "amount from the crop and check all three fields against that evidence.",
    ):
        start = perf_counter()
        try:
            result = call(prompt_text)
        except URLError as error:
            attempts.append(
                {
                    "prompt": prompt_text,
                    "error": str(error),
                    "request_seconds": round(perf_counter() - start, 6),
                }
            )
            break
        duration = perf_counter() - start
        answer = read_scan_answer(result["message"]["content"])
        attempts.append(
            {
                "prompt": prompt_text,
                "response": result,
                "request_seconds": round(duration, 6),
                "complete": answer is not None,
            }
        )
        if answer is not None:
            return answer, attempts
    return None, attempts


def chat(model: str, prompt: str, image: str) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt, "images": [image]}],
            "format": SCAN_FIELDS,
            "stream": False,
            "options": {"temperature": 0, "num_ctx": 8192},
        }
    ).encode()
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        return json.load(response)


def retest(case: dict, source: Path, tessdata: Path, model: str, repetition: int) -> dict:
    import pymupdf

    record = {
        "case_id": case["id"],
        "repetition": repetition,
        "source_page": case["page"],
        "timing_scope": "page_to_answer_known_page",
    }
    start = perf_counter()
    try:
        with pymupdf.open(source) as pdf:
            page = pdf[case["page"] - 1]
            if case["id"] == BUDGET_CASE:
                record.update(method="verified PDF cells and arithmetic", answer=read_budget(page))
            else:
                record.update(method="image with a source-unit check", model=model)
                textpage = page.get_textpage_ocr(
                    language="eng", dpi=270, full=True, tessdata=str(tessdata)
                )
                if UNIT.casefold() not in " ".join(textpage.extractText().casefold().split()):
                    raise ValueError("OCR could not verify the table's currency and scale.")
                crop = page.get_pixmap(clip=pymupdf.Rect(case["crop_points"]), dpi=180)
                png = crop.tobytes("png")
                record["crop_sha256"] = hashlib.sha256(png).hexdigest()
                record["verified_unit_header"] = UNIT
                image = base64.b64encode(png).decode("ascii")
                record["evidence_prep_seconds"] = round(perf_counter() - start, 6)
                answer, attempts = answer_scan(
                    case["question"], UNIT, lambda prompt: chat(model, prompt, image)
                )
                record.update(answer=answer, attempts=attempts)
        record["status"] = "answered" if record["answer"] is not None else "NOT_COVERED"
        if any("error" in attempt for attempt in record.get("attempts", [])):
            record["status"] = "blocked"
    except ValueError as error:
        record.update(status="NOT_COVERED", error=str(error))
    record["page_to_answer_seconds"] = round(perf_counter() - start, 6)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", "budget", "scan"], default="all")
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--manifest", type=Path, help="Use a separate holdout manifest.")
    parser.add_argument("--output", type=Path, default=Path("retest-results.jsonl"))
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive.")

    manifest = json.loads((args.manifest or args.input_dir / "cases.json").read_bytes())
    sources = {name: args.input_dir / "source-pdfs" / name for name in manifest["sources"]}
    for name, path in sources.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sources"][name]["sha256"]:
            parser.error(f"Source checksum mismatch: {path}")
    case_ids = {"all": (BUDGET_CASE, SCAN_CASE), "budget": (BUDGET_CASE,), "scan": (SCAN_CASE,)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    success = True
    with args.output.open("x", encoding="utf-8") as output:
        for trial in range(1, args.repeats + 1):
            for case in manifest["cases"]:
                if case["id"] in case_ids[args.case]:
                    record = retest(
                        case,
                        sources[case["source"]],
                        args.input_dir / "tessdata",
                        args.model,
                        trial,
                    )
                    output.write(json.dumps(record) + "\n")
                    print(f"{record['case_id']} {trial}: {record['status']}")
                    success &= record["status"] == "answered"
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
