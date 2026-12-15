"""Standalone E6 CLI for two-stage citation-ID and claim-support verification.

Runs ``src.retrieval.claim_verifier.verify_response`` on any saved
``responses.jsonl`` (e.g., committed PR #14 text or PR #16 image evidence)
without modifying source evidence, E7 retrieval modules, or the shared
``src.evaluation.check_evidence`` module.

- Never loads ``data/questions.json``, expected answers, target pages, or
  categories. Uses only the question text, raw model reply, and cited page
  text/metadata.
- Uses local ``qwen3:4b`` at ``num_ctx = 8192`` (``temperature = 0``,
  ``keep_alive = 0``) for claim-support assessment; no additional models.
- Writes structured ``verification.jsonl`` and ``verification-summary.json``
  into gitignored ``results/`` directories.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from src.core.config import OCR_SHA256, RESULTS_DIR, SUITES, SUITES_DIR, sha256
from src.retrieval.claim_verifier import (
    VERIFIER_MODEL,
    VERIFIER_NUM_CTX,
    canonical_page_id,
    verify_response,
)
from src.retrieval.page_retrieval import index_pdfs, validate_page_total

PROMPT_EVIDENCE_SPLIT_RE = re.compile(r"\n\nEvidence ID: (E\d+)\nSource page text:\n")
PROMPT_QUESTION_RE = re.compile(
    r"\n\nQuestion: (.+?)(?:\n\nEvidence ID:|\nImage 1:|$)", re.DOTALL
)


def verify_inputs(manifest: dict[str, Any], input_dir: Path) -> dict[str, str]:
    """Verify all PDF and OCR SHA-256 checksums before loading corpus page bodies."""
    expected = {
        **{doc["file"]: doc["sha256"] for doc in manifest["documents"]},
        "tessdata/eng.traineddata": OCR_SHA256,
    }
    actual: dict[str, str] = {}
    for rel_path, expected_hash in expected.items():
        digest = sha256(input_dir / rel_path)
        if digest != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_path}")
        actual[rel_path] = digest
    return actual


def parse_prompt_evidence_bodies(prompt: str) -> dict[str, str]:
    """Extract embedded E1..En page texts from a saved text-mode query prompt."""
    parts = PROMPT_EVIDENCE_SPLIT_RE.split(prompt)
    if len(parts) < 3:
        return {}
    bodies: dict[str, str] = {}
    for index in range(1, len(parts), 2):
        evidence_id = parts[index]
        body = parts[index + 1] if index + 1 < len(parts) else ""
        bodies[evidence_id] = body
    return bodies


def extract_question_from_prompt(prompt: str) -> str:
    """Recover the question string from a saved prompt when manifest lookup is absent."""
    match = PROMPT_QUESTION_RE.search(prompt)
    return match.group(1).strip() if match else ""


def _load_corpus_pages(
    manifest: dict[str, Any], input_dir: Path
) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, str]]:
    resolved_input = input_dir.resolve()
    input_hashes = verify_inputs(manifest, resolved_input)
    database = sqlite3.connect(":memory:")
    try:
        index_stats = index_pdfs(database, manifest["documents"], resolved_input)
        validate_page_total(manifest, index_stats)
        rows = database.execute(
            "SELECT source, page, route, body FROM pages ORDER BY source, page"
        ).fetchall()
    finally:
        database.close()
    pages = {
        (source, page): {
            "source": source,
            "page": page,
            "page_id": canonical_page_id(source, page),
            "route": route,
            "body": body,
        }
        for source, page, route, body in rows
    }
    return pages, input_hashes


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return sha256(path)


def run_e6_verification(
    *,
    responses_path: Path,
    suite: str = "capstone",
    input_dir: Path | None = None,
    cases: list[str] | None = None,
    use_llm: bool = True,
    output_dir: Path | None = None,
) -> Path:
    """Run E6 two-stage citation-ID and claim-support checks on saved responses."""
    manifest_path = SUITES_DIR / SUITES[suite]
    manifest = json.loads(manifest_path.read_bytes())
    questions_by_id = {item["id"]: item["question"] for item in manifest["questions"]}

    rows = [
        json.loads(line)
        for line in responses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or rows[0].get("type") != "index":
        raise ValueError("responses.jsonl must start with an index record.")
    queries = [row for row in rows[1:] if row.get("type") == "query"]
    if cases:
        allowed = set(cases)
        queries = [row for row in queries if row.get("case_id") in allowed]
    if not queries:
        raise ValueError("No matching query records found to verify.")

    corpus_pages: dict[tuple[str, int], dict[str, Any]] = {}
    input_hashes: dict[str, str] | None = None
    if input_dir is not None:
        corpus_pages, input_hashes = _load_corpus_pages(manifest, input_dir)

    started = datetime.now(UTC)
    if output_dir is None:
        RESULTS_DIR.mkdir(exist_ok=True)
        run_dir = Path(
            mkdtemp(prefix=f"{started:%Y%m%dT%H%M%SZ}-e6-verify-{suite}-", dir=RESULTS_DIR)
        )
    else:
        run_dir = output_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=False)

    verified_rows: list[dict[str, Any]] = []
    stage1_counts: Counter[str] = Counter()
    stage2_counts: Counter[str] = Counter()
    disposition_counts: Counter[str] = Counter()
    review_count = 0

    for row in queries:
        case_id = row["case_id"]
        question = questions_by_id.get(case_id) or extract_question_from_prompt(
            str(row.get("prompt") or "")
        )
        prompt_bodies = parse_prompt_evidence_bodies(str(row.get("prompt") or ""))
        candidate_routes = {
            (cand["source"], cand["page"]): cand.get("route")
            for cand in row.get("candidates", [])
            if isinstance(cand, dict) and "source" in cand and "page" in cand
        }

        evidence_map: dict[str, dict[str, Any]] = {}
        selected_list = row.get("selected_evidence") or []
        if not selected_list and row.get("candidates"):
            first = row["candidates"][0]
            selected_list = [
                {
                    "id": "E1",
                    "source": first["source"],
                    "page": first["page"],
                    "route": first.get("route"),
                }
            ]
        for item in selected_list:
            eid = item["id"]
            key = (item["source"], item["page"])
            indexed_page = corpus_pages.get(key)
            body = (
                indexed_page["body"]
                if indexed_page is not None
                else prompt_bodies.get(eid, "")
            )
            source_route = (
                indexed_page["route"]
                if indexed_page is not None
                else candidate_routes.get(key, item.get("route"))
            )
            evidence_map[eid] = {
                "source": item["source"],
                "page": item["page"],
                "page_id": canonical_page_id(item["source"], item["page"]),
                "route": item.get("route"),
                "source_route": source_route,
                "body": body,
            }

        raw_response = row.get("raw_response")
        if (
            isinstance(raw_response, dict)
            and isinstance(raw_response.get("message"), dict)
            and isinstance(raw_response["message"].get("content"), str)
        ):
            reply_input: str | dict[str, Any] = raw_response["message"]["content"]
        else:
            reply_input = {
                "answer": row.get("answer")
                or ("NOT_COVERED" if row.get("status") == "NOT_COVERED" else ""),
                "evidence_ids": [],
            }

        verdict = verify_response(
            question,
            reply_input,
            evidence_map,
            use_llm=use_llm,
            model=VERIFIER_MODEL,
            num_ctx=VERIFIER_NUM_CTX,
        )
        stage1_counts[verdict["citation_id_validity"]["status"]] += 1
        stage2_counts[verdict["claim_support"]["status"]] += 1
        disposition_counts[verdict["disposition"]] += 1
        if verdict["needs_human_review"]:
            review_count += 1

        verified_rows.append(
            {
                "type": "verification",
                "case_id": case_id,
                "original_runner_status": row.get("status"),
                "answer_mode": row.get("answer_mode"),
                **verdict,
            }
        )

    out_jsonl = run_dir / "verification.jsonl"
    out_sha = _write_jsonl(out_jsonl, verified_rows)
    summary = {
        "experiment": "E6_citation_and_claim_verification",
        "suite": suite,
        "source_responses_path": str(responses_path.resolve()),
        "source_responses_sha256": sha256(responses_path),
        "manifest_sha256": sha256(manifest_path),
        "input_sha256": input_hashes,
        "use_llm": use_llm,
        "verifier_model": VERIFIER_MODEL if use_llm else None,
        "verifier_num_ctx": VERIFIER_NUM_CTX if use_llm else None,
        "cases_verified": len(verified_rows),
        "disposition_counts": dict(disposition_counts),
        "citation_id_validity_counts": dict(stage1_counts),
        "claim_support_counts": dict(stage2_counts),
        "needs_human_review_count": review_count,
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pymupdf": version("PyMuPDF"),
            "sqlite": sqlite3.sqlite_version,
        },
        "verification_jsonl_sha256": out_sha,
    }
    (run_dir / "verification-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"E6 verification folder: {run_dir}", flush=True)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, default="capstone")
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Optional PDF/OCR input directory to load fixed page bodies for image runs.",
    )
    parser.add_argument("--case", action="append", help="Optional question ID filter.")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip qwen3:4b (diagnostic only; never marks claims as supported).",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    run_e6_verification(
        responses_path=args.responses,
        suite=args.suite,
        input_dir=args.input_dir,
        cases=args.case,
        use_llm=not args.no_llm,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
