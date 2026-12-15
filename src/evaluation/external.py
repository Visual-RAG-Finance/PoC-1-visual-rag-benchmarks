"""Validate private benchmark inputs without importing an answer key at runtime."""

import hashlib
import json
import re
from pathlib import Path


def load_external(path: Path, digest: str) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("External manifest SHA-256 mismatch.")
    data = json.loads(raw)
    if not isinstance(data, dict) or set(data) != {
        "expected_total_pages",
        "documents",
        "questions",
    }:
        raise ValueError("Unexpected runtime manifest fields.")
    if type(data["expected_total_pages"]) is not int or data["expected_total_pages"] < 1:
        raise ValueError("Invalid expected_total_pages.")
    for group, fields in (
        ("documents", {"id", "issuer", "file", "sha256"}),
        ("questions", {"id", "question"}),
    ):
        rows = data[group]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing {group}.")
        seen = set()
        for row in rows:
            if (
                not isinstance(row, dict)
                or set(row) != fields
                or not all(isinstance(v, str) and v.strip() for v in row.values())
            ):
                raise ValueError(f"Invalid runtime fields in {group}.")
            if row["id"] in seen:
                raise ValueError(f"Duplicate ID in {group}.")
            seen.add(row["id"])
    files = set()
    for doc in data["documents"]:
        name = doc["file"]
        if not re.fullmatch(r'pdfs/[^/\\:*?"<>|\x00-\x1f]+\.pdf', name, re.I):
            raise ValueError("Expected a relative pdfs/filename.pdf path.")
        if name.casefold() in files or not re.fullmatch("[a-f0-9]{64}", doc["sha256"]):
            raise ValueError("Duplicate PDF path or invalid SHA-256.")
        files.add(name.casefold())
    return raw, data


def validate_key(data: dict, questions: list, documents: list) -> None:
    expected = {q["id"]: q["question"] for q in data["questions"]}
    if len(questions) != len(expected) or {q["id"]: q["question"] for q in questions} != expected:
        raise ValueError("Private scoring questions do not match the runtime pack.")
    counts = {doc["source"]: sum(doc["pages"].values()) for doc in documents}
    if (
        set(counts) != {d["id"] for d in data["documents"]}
        or len(counts) != len(documents)
        or sum(counts.values()) != data["expected_total_pages"]
    ):
        raise ValueError("Indexed documents do not match the runtime pack.")
    for q in questions:
        pages = q["expected_page_ids"]
        if not isinstance(pages, list) or (not pages) != (q["category"] == "out_of_scope"):
            raise ValueError("Invalid scoring targets.")
        for page in pages:
            source, _, number = page.rpartition("::p")
            if not number.isdecimal() or not 1 <= int(number) <= counts.get(source, 0):
                raise ValueError("Scoring page outside indexed documents.")
