"""Standalone E6 CLI for two-stage citation-ID and claim-support verification.

Runs ``src.retrieval.claim_verifier.verify_response`` on any saved
``responses.jsonl`` (e.g., committed PR #14 text, PR #16 image, or external
development-pack evidence) without modifying source evidence, E7 retrieval
modules, or the shared ``src.evaluation.check_evidence`` module.

- Never loads ``data/questions.json``, expected answers, target pages, or
  categories. Uses only the runtime manifest question text, raw model reply,
  and cited page text/metadata.
- Never manufactures a model response from runner status when
  ``raw_response.message.content`` is missing. Explicitly distinguishes
  execution failures, missing raw responses, malformed response envelopes,
  and actual model refusals.
- Binds verification to the runtime manifest (and sibling ``run.json`` when
  present), rejecting conflicting manifest hashes, duplicate/unexpected case
  IDs, missing requested cases, and mismatched prompt question text.
- Uses local ``qwen3:4b`` at ``num_ctx = 8192`` (``temperature = 0``,
  ``keep_alive = 0``) for claim-support assessment; no additional models.
- Writes structured ``verification.jsonl`` and ``verification-summary.json``
  with Git/dataset/model provenance into gitignored ``results/`` directories.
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
from src.retrieval import claim_verifier as claim_verifier_module
from src.retrieval.claim_verifier import (
    VERIFIER_MODEL,
    VERIFIER_NUM_CTX,
    canonical_page_id,
    verify_response,
)
from src.retrieval.experiment_provenance import (
    collect_git_provenance,
    load_runtime_manifest,
    lookup_ollama_model_info,
    require_clean_commit,
)
from src.retrieval.page_retrieval import index_pdfs, validate_page_total

PROMPT_EVIDENCE_SPLIT_RE = re.compile(r"\n\nEvidence ID: (E\d+)\nSource page text:\n")
PROMPT_QUESTION_RE = re.compile(
    r"(?:^|\n\n)Question: (.+?)(?:\n\nEvidence ID:|\nImage 1:|$)", re.DOTALL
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
    """Recover the question string from a saved prompt header when available."""
    header = re.split(r"\n\nEvidence ID:|\n+Image 1:", prompt, maxsplit=1)[0]
    match = PROMPT_QUESTION_RE.search(header)
    return match.group(1).strip() if match else ""


def _normalize_question_text(text: str) -> str:
    return " ".join(text.split())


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


def _extract_execution_error(row: dict[str, Any]) -> str | None:
    if row.get("status") == "blocked" or row.get("error"):
        return str(row.get("error") or "blocked")
    for attempt in row.get("attempts") or []:
        if isinstance(attempt, dict) and (attempt.get("status") == "blocked" or attempt.get("error")):
            return str(attempt.get("error") or "attempt_blocked")
    return None


def _extract_raw_model_reply(row: dict[str, Any]) -> tuple[str, str | None]:
    """Inspect a query record for an actual raw model reply without inventing one.

    Returns ``(kind, content)`` where ``kind`` is one of:
    - ``"ok"``: ``content`` is the actual raw string emitted by the model.
    - ``"missing"``: no ``raw_response`` exists on the record (or attempts).
    - ``"malformed"``: ``raw_response`` is present but lacks a string ``message.content``.
    """
    candidates: list[Any] = []
    if "raw_response" in row and row["raw_response"] is not None:
        candidates.append(row["raw_response"])
    else:
        for attempt in reversed(row.get("attempts") or []):
            if isinstance(attempt, dict) and attempt.get("raw_response") is not None:
                candidates.append(attempt["raw_response"])
                break

    if not candidates:
        return ("missing", None)

    raw_response = candidates[0]
    if isinstance(raw_response, dict) and not raw_response:
        return ("missing", None)
    if (
        isinstance(raw_response, dict)
        and isinstance(raw_response.get("message"), dict)
        and isinstance(raw_response["message"].get("content"), str)
    ):
        return ("ok", raw_response["message"]["content"])
    return ("malformed", None)


def _non_model_verdict(
    *,
    stage1_status: str,
    stage1_reason: str,
    disposition: str,
    needs_human_review: bool,
    review_reasons: list[str],
) -> dict[str, Any]:
    return {
        "disposition": disposition,
        "citation_id_validity": {
            "status": stage1_status,
            "answer": None,
            "cited_evidence_ids": [],
            "invalid_evidence_ids": [],
            "citations": [],
            "reason": stage1_reason,
        },
        "claim_support": {
            "status": "not_applicable",
            "needs_human_review": needs_human_review,
            "review_reasons": review_reasons,
            "signals": None,
            "llm_assessment": None,
        },
        "needs_human_review": needs_human_review,
    }


def _validate_query_identities(
    queries: list[dict[str, Any]],
    questions_by_id: dict[str, str],
    manifest_doc_ids: set[str],
) -> dict[str, Any]:
    """Validate every available question source and document membership upfront.

    When both ``row["question"]`` and a recoverable prompt question exist, BOTH
    are validated against the runtime manifest so conflicting sources are
    rejected before claim verification or any model invocation.
    """
    question_verified_cases: list[str] = []
    question_unverified_cases: list[str] = []
    question_sources_by_case: dict[str, list[str]] = {}

    for row in queries:
        case_id = row["case_id"]
        expected_norm = _normalize_question_text(questions_by_id[case_id])

        raw_saved_question = row.get("question")
        if raw_saved_question is not None and not isinstance(raw_saved_question, str):
            raise ValueError(f"Invalid non-string question field for {case_id}.")
        saved_question = (
            raw_saved_question.strip()
            if isinstance(raw_saved_question, str) and raw_saved_question.strip()
            else ""
        )
        prompt_question = extract_question_from_prompt(str(row.get("prompt") or ""))

        verified_sources: list[str] = []
        if saved_question:
            if _normalize_question_text(saved_question) != expected_norm:
                raise ValueError(
                    f"Question text mismatch for {case_id} (saved question field): "
                    "saved response does not match the runtime manifest."
                )
            verified_sources.append("saved_question")
        if prompt_question:
            if _normalize_question_text(prompt_question) != expected_norm:
                raise ValueError(
                    f"Question text mismatch for {case_id} (prompt question): "
                    "saved prompt does not match the runtime manifest."
                )
            verified_sources.append("prompt_question")

        if verified_sources:
            question_verified_cases.append(case_id)
        else:
            question_unverified_cases.append(case_id)
        question_sources_by_case[case_id] = verified_sources

        if manifest_doc_ids:
            for item in (row.get("selected_evidence") or []) + (row.get("candidates") or []):
                if isinstance(item, dict) and isinstance(item.get("source"), str):
                    if item["source"] not in manifest_doc_ids:
                        raise ValueError(
                            f"Document source {item['source']!r} in {case_id} does not belong "
                            "to the runtime manifest."
                        )

    return {
        "all_questions_verified": bool(queries) and not question_unverified_cases,
        "question_verified_cases": question_verified_cases,
        "question_unverified_cases": question_unverified_cases,
        "question_sources_by_case": question_sources_by_case,
    }


def _apply_question_verification(
    dataset_identity: dict[str, Any],
    question_verification: dict[str, Any] | None,
) -> dict[str, Any]:
    """Combine independent manifest, document, and question verification states."""
    manifest_hash_verified = bool(dataset_identity.get("manifest_hash_verified"))
    documents_verified = bool(dataset_identity.get("documents_verified"))
    questions_verified = bool(
        question_verification and question_verification.get("all_questions_verified")
    )
    verified_via = list(dataset_identity.get("verified_via") or [])
    if questions_verified and "query_questions" not in verified_via:
        verified_via.append("query_questions")

    if manifest_hash_verified:
        status = "verified_manifest_hash"
    elif documents_verified and questions_verified:
        status = "verified_documents_and_questions"
    elif documents_verified:
        status = "verified_documents_only"
    else:
        status = "unverified"

    return {
        **dataset_identity,
        "status": status,
        "verified_via": verified_via,
        "manifest_hash_verified": manifest_hash_verified,
        "documents_verified": documents_verified,
        "questions_verified": questions_verified,
        "question_verified_cases": list(
            question_verification.get("question_verified_cases", [])
            if question_verification
            else []
        ),
        "question_unverified_cases": list(
            question_verification.get("question_unverified_cases", [])
            if question_verification
            else []
        ),
    }


def _validate_dataset_identity(
    *,
    responses_path: Path,
    responses_sha256: str,
    index_record: dict[str, Any],
    manifest: dict[str, Any],
    manifest_sha256: str,
    suite: str,
    explicit_manifest: bool,
    run_json_path: Path | None,
    question_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind saved responses to the runtime manifest and sibling run metadata."""
    verified_via: list[str] = []

    index_manifest_sha = index_record.get("manifest_sha256")
    if index_manifest_sha is not None:
        if index_manifest_sha != manifest_sha256:
            raise ValueError(
                "Manifest SHA-256 mismatch between responses index and runtime manifest."
            )
        verified_via.append("index_manifest_sha256")

    candidate_run_json = run_json_path or (responses_path.parent / "run.json")
    if run_json_path is not None and not candidate_run_json.is_file():
        raise FileNotFoundError(f"Requested run metadata file not found: {candidate_run_json}")
    source_run_json_sha: str | None = None
    if candidate_run_json.is_file():
        source_run_json_sha = sha256(candidate_run_json)
        run_info = json.loads(candidate_run_json.read_bytes())
        if isinstance(run_info, dict):
            run_manifest_sha = run_info.get("manifest_sha256")
            if run_manifest_sha is not None:
                if run_manifest_sha != manifest_sha256:
                    raise ValueError(
                        "Manifest SHA-256 mismatch between run.json and runtime manifest."
                    )
                verified_via.append("run_json_manifest_sha256")
            run_resp_sha = run_info.get("responses_sha256")
            if run_resp_sha is not None and run_resp_sha != responses_sha256:
                raise ValueError("Responses SHA-256 mismatch against sibling run.json.")
            run_suite = run_info.get("suite")
            if run_suite is not None and not explicit_manifest and run_suite != suite:
                raise ValueError(
                    f"Suite mismatch between run.json ({run_suite!r}) and requested {suite!r}."
                )

    index_docs = index_record.get("documents")
    documents_matched = False
    if isinstance(index_docs, list) and index_docs:
        manifest_doc_ids = {doc["id"] for doc in manifest["documents"]}
        seen_sources: list[str] = []
        for entry in index_docs:
            if not isinstance(entry, dict) or not isinstance(entry.get("source"), str):
                raise ValueError("Invalid document entry in responses index record.")
            seen_sources.append(entry["source"])
        if len(seen_sources) != len(set(seen_sources)):
            raise ValueError("Duplicate document IDs in responses index record.")
        if set(seen_sources) != manifest_doc_ids:
            raise ValueError("Indexed documents do not match runtime manifest documents.")
        expected_total = manifest.get("expected_total_pages")
        if expected_total is not None and all(
            isinstance(entry.get("pages"), dict) for entry in index_docs
        ):
            actual_total = sum(sum(entry["pages"].values()) for entry in index_docs)
            if actual_total != expected_total:
                raise ValueError(
                    f"Indexed page total ({actual_total}) does not match runtime manifest "
                    f"({expected_total})."
                )
        documents_matched = True
        verified_via.append("index_documents")

    manifest_hash_verified = (
        "index_manifest_sha256" in verified_via or "run_json_manifest_sha256" in verified_via
    )
    base_identity = {
        "status": "unverified",
        "verified_via": verified_via,
        "manifest_hash_verified": manifest_hash_verified,
        "documents_verified": documents_matched,
        "questions_verified": False,
        "suite": suite,
        "manifest_sha256": manifest_sha256,
        "expected_total_pages": manifest.get("expected_total_pages"),
        "document_ids": [doc["id"] for doc in manifest["documents"]],
        "source_run_json_sha256": source_run_json_sha,
    }
    return _apply_question_verification(base_identity, question_verification)


def run_e6_verification(
    *,
    responses_path: Path,
    suite: str = "capstone",
    manifest_path: Path | None = None,
    manifest_sha256: str | None = None,
    run_json_path: Path | None = None,
    input_dir: Path | None = None,
    cases: list[str] | None = None,
    use_llm: bool = True,
    require_commit: str | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Run E6 two-stage citation-ID and claim-support checks on saved responses."""
    git_info = collect_git_provenance()
    if require_commit is not None:
        require_clean_commit(require_commit, git_info)

    resolved_manifest, computed_manifest_sha, manifest = load_runtime_manifest(
        suite=suite,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        suites_dir=SUITES_DIR,
    )
    questions_by_id = {item["id"]: item["question"] for item in manifest["questions"]}
    manifest_doc_ids = {doc["id"] for doc in manifest["documents"]}

    responses_sha = sha256(responses_path)
    rows = [
        json.loads(line)
        for line in responses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows or rows[0].get("type") != "index":
        raise ValueError("responses.jsonl must start with an index record.")

    index_record = rows[0]
    dataset_identity = _validate_dataset_identity(
        responses_path=responses_path,
        responses_sha256=responses_sha,
        index_record=index_record,
        manifest=manifest,
        manifest_sha256=computed_manifest_sha,
        suite=suite,
        explicit_manifest=manifest_path is not None,
        run_json_path=run_json_path,
    )

    raw_queries = rows[1:]
    if any(not isinstance(row, dict) or row.get("type") != "query" for row in raw_queries):
        raise ValueError("Expected only query records after the index record.")

    seen_case_ids: set[str] = set()
    for row in raw_queries:
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("Query record is missing a valid string case_id.")
        if case_id in seen_case_ids:
            raise ValueError(f"Duplicate case_id in responses.jsonl: {case_id}")
        if case_id not in questions_by_id:
            raise ValueError(f"Unexpected case_id not in runtime manifest: {case_id}")
        seen_case_ids.add(case_id)

    if cases:
        requested = list(dict.fromkeys(cases))
        unknown_requested = [cid for cid in requested if cid not in questions_by_id]
        if unknown_requested:
            raise ValueError(
                f"Unknown requested case ID(s) not in runtime manifest: {unknown_requested}"
            )
        missing_requested = [cid for cid in requested if cid not in seen_case_ids]
        if missing_requested:
            raise ValueError(
                f"Requested case ID(s) missing from responses.jsonl: {missing_requested}"
            )
        allowed = set(requested)
        queries = [row for row in raw_queries if row["case_id"] in allowed]
    else:
        queries = raw_queries

    if not queries:
        raise ValueError("No matching query records found to verify.")

    # Validate question identity & document membership before verifying or calling Ollama.
    question_verification = _validate_query_identities(
        queries, questions_by_id, manifest_doc_ids
    )
    dataset_identity = _apply_question_verification(dataset_identity, question_verification)

    corpus_pages: dict[tuple[str, int], dict[str, Any]] = {}
    input_hashes: dict[str, str] | None = None
    if input_dir is not None:
        corpus_pages, input_hashes = _load_corpus_pages(manifest, input_dir)

    verifier_model_info = (
        lookup_ollama_model_info(VERIFIER_MODEL) if use_llm else None
    )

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
    execution_failure_ids: list[str] = []
    missing_raw_ids: list[str] = []
    invalid_verifier_ids: list[str] = []

    for row in queries:
        case_id = row["case_id"]
        question = questions_by_id[case_id]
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

        exec_error = _extract_execution_error(row)
        if exec_error is not None:
            execution_failure_ids.append(case_id)
            verdict = _non_model_verdict(
                stage1_status="execution_failure",
                stage1_reason=f"runner_execution_failure:{exec_error}",
                disposition="execution_failure",
                needs_human_review=True,
                review_reasons=["runner_execution_failure"],
            )
        else:
            raw_kind, raw_content = _extract_raw_model_reply(row)
            if raw_kind == "missing":
                missing_raw_ids.append(case_id)
                runner_reason = row.get("reason")
                stage1_reason = (
                    f"missing_raw_model_response:{runner_reason}"
                    if runner_reason
                    else "missing_raw_model_response"
                )
                verdict = _non_model_verdict(
                    stage1_status="missing_raw_response",
                    stage1_reason=stage1_reason,
                    disposition="unverifiable_missing_response",
                    needs_human_review=True,
                    review_reasons=["missing_raw_model_response"],
                )
            elif raw_kind == "malformed":
                verdict = _non_model_verdict(
                    stage1_status="invalid_response",
                    stage1_reason="malformed_raw_response_envelope",
                    disposition="rejected_citation_protocol",
                    needs_human_review=False,
                    review_reasons=[],
                )
            else:
                verdict = verify_response(
                    question,
                    raw_content,
                    evidence_map,
                    use_llm=use_llm,
                    model=VERIFIER_MODEL,
                    num_ctx=VERIFIER_NUM_CTX,
                )
                llm_info = verdict["claim_support"].get("llm_assessment")
                if isinstance(llm_info, dict) and llm_info.get("status") != "ok":
                    invalid_verifier_ids.append(case_id)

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
                "original_runner_reason": row.get("reason"),
                "original_runner_error": exec_error,
                "answer_mode": row.get("answer_mode"),
                **verdict,
            }
        )

    out_jsonl = run_dir / "verification.jsonl"
    out_sha = _write_jsonl(out_jsonl, verified_rows)
    verified_case_ids = [row["case_id"] for row in verified_rows]
    missing_suite_case_ids = [
        item["id"] for item in manifest["questions"] if item["id"] not in set(verified_case_ids)
    ]
    summary = {
        "experiment": "E6_citation_and_claim_verification",
        "suite": suite,
        "git": git_info,
        "dataset_identity": {
            **dataset_identity,
            "manifest_file": resolved_manifest.name,
            "input_sha256": input_hashes,
        },
        "source_responses_path": str(responses_path.resolve()),
        "source_responses_sha256": responses_sha,
        "manifest_sha256": computed_manifest_sha,
        "input_sha256": input_hashes,
        "runner_sha256": {
            "e6_experiment.py": sha256(Path(__file__).resolve()),
            "claim_verifier.py": sha256(Path(claim_verifier_module.__file__).resolve()),
        },
        "configuration": {
            "use_llm": use_llm,
            "verifier_model": VERIFIER_MODEL if use_llm else None,
            "verifier_num_ctx": VERIFIER_NUM_CTX if use_llm else None,
            "cases_requested": list(dict.fromkeys(cases)) if cases else None,
        },
        "use_llm": use_llm,
        "verifier_model": VERIFIER_MODEL if use_llm else None,
        "verifier_model_info": verifier_model_info,
        "verifier_num_ctx": VERIFIER_NUM_CTX if use_llm else None,
        "cases_verified": len(verified_rows),
        "case_ids": verified_case_ids,
        "is_full_suite": len(missing_suite_case_ids) == 0,
        "missing_suite_case_ids": missing_suite_case_ids,
        "disposition_counts": dict(disposition_counts),
        "citation_id_validity_counts": dict(stage1_counts),
        "claim_support_counts": dict(stage2_counts),
        "needs_human_review_count": review_count,
        "failures": {
            "execution_failure_case_ids": execution_failure_ids,
            "missing_raw_response_case_ids": missing_raw_ids,
            "verifier_error_or_invalid_case_ids": invalid_verifier_ids,
        },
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
    parser.add_argument("--suite", choices=(*SUITES, "external"), default="capstone")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Runtime manifest JSON path (required for --suite external).",
    )
    parser.add_argument(
        "--manifest-sha256",
        help="Expected 64-character SHA-256 hex digest of the runtime manifest.",
    )
    parser.add_argument(
        "--run-json",
        type=Path,
        help="Optional explicit path to the run.json metadata file for responses.jsonl.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Optional PDF/OCR input directory to load fixed page bodies for image runs.",
    )
    parser.add_argument("--case", action="append", help="Optional question ID filter.")
    parser.add_argument(
        "--commit",
        help="Optional 40-character commit SHA; enforces clean checkout at that exact commit.",
    )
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
        manifest_path=args.manifest,
        manifest_sha256=args.manifest_sha256,
        run_json_path=args.run_json,
        input_dir=args.input_dir,
        cases=args.case,
        use_llm=not args.no_llm,
        require_commit=args.commit,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
