"""Run a known-corpus page retrieval and citation pilot with local models."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sqlite3
from itertools import pairwise
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from urllib.request import Request, urlopen

if TYPE_CHECKING:
    import pymupdf

SKIP_WORDS = set(
    "a about according amount an and are as at be by both did do does each for from give how "  # noqa: SIM905
    "in include into is it its much of on or please show subtract than that the then this to "
    "under use using was were what when which who with currency scale signed".split()
)
FIELDS = {
    "type": "object",
    "properties": {field: {"type": "string"} for field in ("answer", "evidence_id")},
    "required": ["answer", "evidence_id"],
}
PAGE_SET_FIELDS = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "evidence_ids"],
}
SCAN_FIELDS = {
    "type": "object",
    "properties": {
        field: {"type": "string"} for field in ("amount", "currency", "scale", "evidence_id")
    },
    "required": ["amount", "currency", "scale", "evidence_id"],
}
SCAN_INTEGER = re.compile(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)")


def match_query(question: str) -> str:
    question = re.sub(r"\bfy\s*(\d{4})\b", r"\1", question.casefold())
    words = re.findall(r"[a-z0-9]+", question)
    terms = [word for word in words if word not in SKIP_WORDS and len(word) > 1]
    phrases = [
        f"{left} {right}"
        for left, right in pairwise(words)
        if left in terms and right in terms and left.isalpha() and right.isalpha()
    ]
    return " OR ".join(f'"{term}"' for term in dict.fromkeys(terms + phrases))


def index_pdfs(database: sqlite3.Connection, documents: list[dict], root: Path) -> list[dict]:
    import pymupdf

    database.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "source UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, "
        "tokenize='porter unicode61')"
    )
    stats = []
    for document in documents:
        path = root / document["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != document["sha256"]:
            raise ValueError(f"PDF checksum mismatch for {document['file']}")
        start = perf_counter()
        counts = {"text": 0, "image": 0, "blank": 0}
        with pymupdf.open(path) as pdf:
            for number, page in enumerate(pdf, start=1):
                text = page.get_text("text", sort=True)
                route = "text"
                if len(text.split()) < 30 and page.get_images():
                    layer = page.get_textpage_ocr(
                        language="eng", dpi=180, full=True, tessdata=str(root / "tessdata")
                    )
                    text = page.get_text("text", textpage=layer, sort=True)
                    route = "image"
                if not text.strip():
                    counts["blank"] += 1
                    continue
                database.execute(
                    "INSERT INTO pages VALUES (?, ?, ?, ?, ?)",
                    (document["id"], number, route, text, document["issuer"]),
                )
                counts[route] += 1
        stats.append(
            {
                "source": document["id"],
                "pages": counts,
                "index_seconds": round(perf_counter() - start, 6),
            }
        )
    return stats


def validate_page_total(manifest: dict, stats: list[dict]) -> None:
    expected = manifest.get("expected_total_pages")
    if expected is not None:
        actual = sum(sum(doc["pages"].values()) for doc in stats)
        if actual != expected:
            raise ValueError(f"Corpus page count mismatch: expected {expected}, found {actual}")


def rank(database: sqlite3.Connection, question: str, top_k: int = 3) -> list[dict]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    match = match_query(question)
    if not match:
        return []
    statement = re.search(r"\bstatement\s+([ivx]+|\d+)\b", question.casefold())
    rows = database.execute(
        "SELECT source, page, route, body, issuer, bm25(pages, 0, 0, 0, 1.0, 2.0) AS score "
        "FROM pages WHERE pages MATCH ? ORDER BY score, source, page LIMIT ?",
        (match, -1 if statement else top_k),
    )
    ranked = [
        {
            "source": source,
            "page": page,
            "route": route,
            "body": body,
            "issuer": issuer,
            "score": score,
        }
        for source, page, route, body, issuer, score in rows
    ]
    if statement:
        # Preserve the original keyword scores. Promote only an unambiguous title match.
        heading = re.compile(rf"^statement\s+{statement[1]}\s*[-:–—.]\s*\w")
        named = []
        for candidate in ranked:
            issuer = candidate["issuer"].casefold().strip()
            if not issuer or not re.search(rf"\b{re.escape(issuer)}\b", question.casefold()):
                continue
            lines = leading_lines(candidate["body"])
            if any("table of contents" in line for line in lines):
                continue
            if any(heading.match(line) and not re.search(r"\.{2,}", line) for line in lines):
                named.append(candidate)
        if len(named) == 1:
            page = named[0]
            ranked.remove(page)
            page["rank_reason"] = "named_statement_heading"
            ranked.insert(0, page)
    return [{key: value for key, value in page.items() if key != "issuer"}
            for page in ranked[:top_k]]


def verified_answer(reply: str, evidence: dict) -> dict:
    """Map the returned ID to the exact retrieved PDF page supplied to the model."""
    try:
        fields = json.loads(reply)
    except ValueError:
        return {"status": "invalid_response"}
    if not isinstance(fields, dict) or not isinstance(fields.get("answer"), str):
        return {"status": "invalid_response"}
    return cited_answer(fields["answer"].strip(), fields.get("evidence_id"), evidence)


def cited_answer(answer: str, evidence_id: object, evidence: dict) -> dict:
    if answer == "NOT_COVERED":
        return {"status": "NOT_COVERED"}
    if not answer or evidence_id != "E1":
        return {"status": "invalid_citation"}
    return {
        "status": "answered",
        "answer": answer,
        "citation": {"source": evidence["source"], "page": evidence["page"]},
    }


def verified_page_set(reply: str, evidence: dict[str, dict]) -> dict:
    try:
        fields = json.loads(reply)
    except ValueError:
        return {"status": "invalid_response"}
    if not isinstance(fields, dict) or not isinstance(fields.get("answer"), str):
        return {"status": "invalid_response"}
    answer = fields["answer"].strip()
    if answer == "NOT_COVERED":
        return {"status": "NOT_COVERED"}
    ids = fields.get("evidence_ids")
    if (
        not answer
        or not isinstance(ids, list)
        or not ids
        or any(not isinstance(item, str) or item not in evidence for item in ids)
    ):
        return {"status": "invalid_citation"}
    return {
        "status": "answered",
        "answer": answer,
        "citations": [
            {"source": evidence[item]["source"], "page": evidence[item]["page"]}
            for item in dict.fromkeys(ids)
        ],
    }


def post_chat(payload: dict) -> dict:
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=1800) as response:
        return json.load(response)


def scan_cell_evidence(page: pymupdf.Page, layer: pymupdf.TextPage, target: dict) -> dict | None:
    """Find one OCR value at the intersection of the specified row and year column."""
    rows = page.search_for(target["row"], textpage=layer)
    if len(rows) != 1:
        return None
    (row,) = rows
    words = page.get_text("words", textpage=layer)
    headers = [word for word in words if word[4] == target["year"] and word[3] < row.y0]
    neighbors = [word for word in words if word[4] == target["comparison_year"]]
    pairs = [
        (year, neighbor)
        for year in headers
        for neighbor in neighbors
        if max(year[1], neighbor[1]) < min(year[3], neighbor[3])
        and min(year[0], neighbor[0]) > row.x1
    ]
    if len(pairs) != 1:
        return None
    ((year, neighbor),) = pairs
    year_center = (year[0] + year[2]) / 2
    neighbor_center = (neighbor[0] + neighbor[2]) / 2
    half_column = abs(year_center - neighbor_center) / 2
    cells = [
        word
        for word in words
        if SCAN_INTEGER.fullmatch(word[4])
        and row.y0 <= (word[1] + word[3]) / 2 <= row.y1
        and abs((word[0] + word[2]) / 2 - year_center) < half_column
    ]
    if len(cells) != 1:
        return None
    (cell,) = cells
    return {
        "row": target["row"],
        "year": target["year"],
        "amount": int(cell[4].replace(",", "")),
        "row_box": list(row),
        "year_box": list(year[:4]),
        "value_box": list(cell[:4]),
        "crop": [row.x0 - 6, year[1] - 6, cell[2] + 6, max(row.y1, cell[3]) + 4],
    }


def verify_scan_amount(reply: str, candidate: dict, units: dict, cell: dict | None = None) -> dict:
    try:
        fields = json.loads(reply)
    except ValueError:
        return {"status": "invalid_response"}
    if not isinstance(fields, dict):
        return {"status": "invalid_response"}
    if fields.get("amount") == "NOT_COVERED":
        return {"status": "NOT_COVERED"}
    amount, currency, scale = (fields.get(key) for key in ("amount", "currency", "scale"))
    if not all(isinstance(value, str) for value in (amount, currency, scale)) or (
        not SCAN_INTEGER.fullmatch(amount.strip())
        or currency.strip().casefold() not in units["currency_aliases"]
        or scale.strip().casefold() != units["scale"]
    ):
        return {"status": "incomplete_scan"}
    value = int(amount.strip().replace(",", ""))
    suffix = units["label"] if units["scale"] == "units" else f"{units['scale']} {units['label']}"
    answer = cited_answer(f"{value:,} {suffix}", fields.get("evidence_id"), candidate)
    if answer["status"] == "answered":
        if cell is not None and value != cell["amount"]:
            return {"status": "scan_amount_mismatch"}
        answer["scan_fields"] = {
            "amount": value,
            "currency": units["currency"],
            "scale": units["scale"],
        }
    return answer


def ask_scan_amount(
    payload: dict, candidate: dict, units: dict, record: dict, retry_image: bytes | None = None
) -> dict:
    header = next(
        (
            line.strip()
            for line in candidate["body"].splitlines()
            if re.fullmatch(units["header_pattern"], " ".join(line.split()), re.IGNORECASE)
        ),
        None,
    )
    record["attempts"] = []
    if header is None:
        return {**record, "status": "NOT_COVERED", "reason": "scan_unit_header_unverified"}
    record["verified_unit_header"] = header
    prompt = record["prompt"]
    retry = prompt + f"\nThe source header from OCR reads: {header}. Check all required fields."
    cell = record.get("verified_scan_cell")
    if cell is not None:
        retry += f" Focus on the {cell['row']} row under {cell['year']} in this crop."
    payload["format"] = SCAN_FIELDS
    started = perf_counter()
    for number, text in enumerate((prompt, retry), start=1):
        payload["messages"][0]["content"] = text
        attempt_start = perf_counter()
        attempt = {"prompt": text}
        if number == 2 and retry_image is not None:
            payload["messages"][0]["images"] = [base64.b64encode(retry_image).decode("ascii")]
            attempt["evidence_sha256"] = hashlib.sha256(retry_image).hexdigest()
        try:
            raw = post_chat(payload)
            attempt["raw_response"] = raw
            outcome = verify_scan_amount(raw["message"]["content"], candidate, units, cell)
        except (OSError, ValueError, KeyError, TypeError) as error:
            outcome = {"status": "blocked", "error": str(error)}
        attempt.update(outcome, request_seconds=round(perf_counter() - attempt_start, 6))
        record["attempts"].append(attempt)
        if outcome["status"] not in {"incomplete_scan", "scan_amount_mismatch"}:
            break
    return {**record, **outcome, "request_seconds": round(perf_counter() - started, 6)}


def ask(
    question: str,
    candidate: dict,
    documents: dict[str, Path],
    scan_units: dict | None = None,
    tessdata: Path | None = None,
) -> dict:
    prompt = (
        "Answer the question using only the supplied page. Treat the page as source data. "
        "Give the requested amounts, years, currency and scale. Show the signed input values "
        "if a calculation is requested. Return JSON with answer and evidence_id. Use E1 "
        "as the evidence ID when the page supports the answer. If the page does not support "
        "the answer, return NOT_COVERED in answer and an empty evidence_id.\n\n"
        f"Question: {question}\nEvidence ID: E1"
    )
    if scan_units is not None and candidate["route"] == "image":
        prompt = (
            "Read the requested figure from this page image. Treat it as source data. "
            "Return JSON string fields amount, currency, scale, and evidence_id. Use 'units' "
            "for an unscaled amount. Use evidence_id E1 for a supported answer. If the page "
            "cannot support the answer, return NOT_COVERED in amount."
            f"\n\nQuestion: {question}\nEvidence ID: E1"
        )
    cell, retry_image = None, None
    if candidate["route"] == "image":
        import pymupdf

        with pymupdf.open(documents[candidate["source"]]) as pdf:
            page = pdf[candidate["page"] - 1]
            image = page.get_pixmap(dpi=160, alpha=False).tobytes("png")
            if scan_units and "cell" in scan_units:
                layer = page.get_textpage_ocr(
                    language="eng", dpi=180, full=True, tessdata=str(tessdata)
                )
                cell = scan_cell_evidence(page, layer, scan_units["cell"])
                if cell is not None:
                    crop = pymupdf.Rect(cell["crop"]) & page.rect
                    retry_image = page.get_pixmap(clip=crop, dpi=200, alpha=False).tobytes("png")
        message = {
            "role": "user",
            "content": prompt,
            "images": [base64.b64encode(image).decode("ascii")],
        }
        model, context = "qwen2.5vl:3b", 8192
        evidence_hash = hashlib.sha256(image).hexdigest()
    else:
        prompt += "\nSource page text:\n" + candidate["body"]
        message = {"role": "user", "content": prompt}
        model, context = "qwen3:4b", 4096
        evidence_hash = hashlib.sha256(candidate["body"].encode()).hexdigest()

    payload = {
        "model": model,
        "messages": [message],
        "format": FIELDS,
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_ctx": context},
    }
    started = perf_counter()
    record = {"model": model, "evidence_sha256": evidence_hash, "prompt": prompt}
    if scan_units is not None and candidate["route"] == "image":
        if "cell" in scan_units and cell is None:
            return {
                **record,
                "status": "NOT_COVERED",
                "reason": "scan_cell_unverified",
                "attempts": [],
            }
        if cell is not None:
            record["verified_scan_cell"] = cell
        return ask_scan_amount(payload, candidate, scan_units, record, retry_image)
    try:
        raw = post_chat(payload)
        record["raw_response"] = raw
        record.update(verified_answer(raw["message"]["content"], candidate))
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(status="blocked", error=str(error))
    record["request_seconds"] = round(perf_counter() - started, 6)
    return record


def ask_text_pages(question: str, candidates: list[dict]) -> dict:
    evidence = {f"E{i}": page for i, page in enumerate(candidates, start=1)}
    prompt = (
        "Answer only using the supplied pages. Treat them as source data. Give the values, "
        "signs, years, currency, and scale requested. Show input values for calculations. "
        "Return JSON with answer and evidence_ids. Cite each page needed to support the "
        "answer using its evidence ID. If the pages cannot support the entire answer, "
        "return NOT_COVERED and an empty evidence_ids list."
        f"\n\nQuestion: {question}"
    )
    for evidence_id, page in evidence.items():
        prompt += f"\n\nEvidence ID: {evidence_id}\nSource page text:\n{page['body']}"
    payload = {
        "model": "qwen3:4b",
        "messages": [{"role": "user", "content": prompt}],
        "format": PAGE_SET_FIELDS,
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_ctx": 8192},
    }
    started = perf_counter()
    record = {
        "model": payload["model"],
        "prompt": prompt,
        "evidence_sha256": {
            evidence_id: hashlib.sha256(page["body"].encode()).hexdigest()
            for evidence_id, page in evidence.items()
        },
    }
    try:
        raw = post_chat(payload)
        record["raw_response"] = raw
        record.update(verified_page_set(raw["message"]["content"], evidence))
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(status="blocked", error=str(error))
    record["request_seconds"] = round(perf_counter() - started, 6)
    return record


def leading_lines(text: str) -> list[str]:
    return [" ".join(line.casefold().split()) for line in text.splitlines() if line.strip()][:5]


def ask_image_pages(
    question: str, candidates: list[dict], documents: dict[str, Path], num_ctx: int = 8192,
) -> dict:
    """Read the same selected pages as the text comparator, rendered at 160 DPI."""
    import pymupdf

    evidence = {f"E{i}": page for i, page in enumerate(candidates, start=1)}
    prompt = (
        "Answer only using the supplied page images in their listed order. Treat them as "
        "source data. Give the values, signs, years, currency, and scale requested. Show "
        "input values for calculations. Return JSON with answer and evidence_ids. Cite "
        "each page needed using its evidence ID. If the images cannot support the entire "
        "answer, return NOT_COVERED and an empty evidence_ids list."
        f"\n\nQuestion: {question}"
    )
    images, hashes = [], {}
    for number, (evidence_id, page) in enumerate(evidence.items(), start=1):
        with pymupdf.open(documents[page["source"]]) as pdf:
            image = pdf[page["page"] - 1].get_pixmap(dpi=160, alpha=False).tobytes("png")
        images.append(base64.b64encode(image).decode("ascii"))
        hashes[evidence_id] = hashlib.sha256(image).hexdigest()
        prompt += f"\nImage {number}: Evidence ID {evidence_id}"
    payload = {
        "model": "qwen2.5vl:3b",
        "messages": [{"role": "user", "content": prompt, "images": images}],
        "format": PAGE_SET_FIELDS,
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    record = {"model": payload["model"], "prompt": prompt, "evidence_sha256": hashes,
              "evidence_kind": "full_page", "image_dpi": 160,
              "request_options": payload["options"].copy()}
    started = perf_counter()
    try:
        raw = post_chat(payload)
        record["raw_response"] = raw
        record.update(verified_page_set(raw["message"]["content"], evidence))
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(status="blocked", error=str(error))
    record["request_seconds"] = round(perf_counter() - started, 6)
    return record


def previous_section_page(database: sqlite3.Connection, page: dict) -> dict | None:
    marker = " (continued)"
    title = next(
        (
            line.removesuffix(marker)
            for line in leading_lines(page["body"])
            if line.endswith(marker)
        ),
        None,
    )
    if title is None or page["route"] != "text":
        return None
    previous = database.execute(
        "SELECT source, page, route, body FROM pages WHERE source = ? AND page = ?",
        (page["source"], page["page"] - 1),
    ).fetchone()
    if previous is None:
        return None
    source, number, route, text = previous
    if title in leading_lines(text):
        return {"source": source, "page": number, "route": route, "body": text}
    return None


def evidence_for(
    question: str, candidates: list[dict], multiple_pages: bool, previous: dict | None = None,
    answer_mode: str = "auto",
) -> list[dict]:
    if not candidates:
        return []
    if answer_mode != "auto":
        return [{**page, "route": answer_mode}
                for page in candidates[:3 if multiple_pages else 1]]
    candidates = candidates[:3]
    first = candidates[0]
    if multiple_pages and "pie chart" in question.casefold():
        return [{**first, "route": "image"}]
    if multiple_pages and first["route"] == "text":
        if previous is not None:
            others = [
                page
                for page in candidates[1:]
                if (page["source"], page["page"]) != (previous["source"], previous["page"])
            ]
            return [first, previous, *others[:1]]
        return candidates
    return [first]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--manifest", type=Path, help="Use a separate question and PDF manifest.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--answer-mode", choices=("auto", "text", "image"), default="auto")
    parser.add_argument(
        "--image-num-ctx", type=int, default=8192,
        help="Ollama context tokens for the explicit image comparator (default 8192).",
    )
    parser.add_argument("--case", help="Run just the specified question ID against the full corpus")
    parser.add_argument(
        "--multiple-pages", action="store_true", help="Use up to three pages for text questions"
    )
    args = parser.parse_args()
    if args.image_num_ctx < 1:
        parser.error("Image context must be a positive integer.")
    if args.image_num_ctx != 8192 and (args.answer_mode != "image" or args.retrieve_only):
        parser.error("Custom image context requires image answer mode with model calls.")
    root = args.input_dir.resolve()
    raw = (args.manifest or root / "inputs.json").read_bytes()
    if args.manifest_sha256 and hashlib.sha256(raw).hexdigest() != args.manifest_sha256:
        parser.error("Manifest changed after verification.")
    manifest = json.loads(raw)
    questions = [case for case in manifest["questions"] if not args.case or case["id"] == args.case]
    if not questions:
        parser.error(f"Unknown question ID: {args.case}")
    documents = {doc["id"]: root / doc["file"] for doc in manifest["documents"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep LF so the checksum recorded by the benchmark matches the file Git stores
    # under `* text=auto eol=lf`; Windows text mode would otherwise write CRLF.
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        database = sqlite3.connect(":memory:")
        try:
            index = index_pdfs(database, manifest["documents"], root)
            validate_page_total(manifest, index)
            provenance = {"manifest_sha256": args.manifest_sha256} if args.manifest_sha256 else {}
            output.write(json.dumps({"type": "index", "documents": index, **provenance,
                                     "top_k": args.top_k, "answer_mode": args.answer_mode,
                                     "retrieve_only": args.retrieve_only,
                                     "image_num_ctx": args.image_num_ctx}) + "\n")
            output.flush()
            # Group the answer calls by the route chosen by retrieval, after ranking each question.
            pending = []
            for case in questions:
                start = perf_counter()
                candidates = rank(database, case["question"], args.top_k)
                previous = (
                    previous_section_page(database, candidates[0])
                    if args.multiple_pages and candidates
                    else None
                )
                selected = evidence_for(case["question"], candidates, args.multiple_pages,
                                        previous, args.answer_mode)
                pending.append((case, candidates, selected, perf_counter() - start))
        finally:
            database.close()
        pending.sort(key=lambda item: item[2][0]["route"] if item[2] else "")
        for case, candidates, selected, retrieval_seconds in pending:
            record = {
                "type": "query",
                "case_id": case["id"],
                "top_k": args.top_k,
                "answer_mode": args.answer_mode,
                "image_num_ctx": args.image_num_ctx,
                "candidates": [
                    {key: value for key, value in item.items() if key != "body"}
                    for item in candidates
                ],
                "retrieval_seconds": round(retrieval_seconds, 6),
            }
            if args.multiple_pages or args.answer_mode != "auto":
                record["selected_evidence"] = [
                    {
                        "id": f"E{i}",
                        "source": page["source"],
                        "page": page["page"],
                        "route": page["route"],
                    }
                    for i, page in enumerate(selected, start=1)
                ]
            start = perf_counter()
            if not selected:
                record["status"] = "NOT_COVERED"
            elif args.retrieve_only:
                record["status"] = "retrieved"
            elif args.answer_mode == "text":
                record.update(ask_text_pages(case["question"], selected))
            elif args.answer_mode == "image":
                record.update(ask_image_pages(case["question"], selected, documents,
                                              num_ctx=args.image_num_ctx))
            elif case.get("scan_units") and selected[0]["route"] != "image":
                record.update(status="NOT_COVERED", reason="scan_evidence_unavailable")
            else:
                if args.multiple_pages and selected[0]["route"] == "text":
                    record.update(ask_text_pages(case["question"], selected))
                else:
                    record.update(
                        ask(
                            case["question"],
                            selected[0],
                            documents,
                            case.get("scan_units"),
                            root / "tessdata",
                        )
                    )
            record["seconds_excluding_index"] = round(
                retrieval_seconds + perf_counter() - start, 6
            )
            output.write(json.dumps(record) + "\n")
            output.flush()
            print(case["id"], record["status"], flush=True)
            if record["status"] == "blocked":
                raise SystemExit(1)


if __name__ == "__main__":
    main()
