"""Shared Phase 4 provenance, manifest-identity, and offline key-validation helpers.

Designed to stay compatible with both the original built-in suites
(``pilot``, ``regression``, ``capstone``) and external private runtime packs
(``--suite external --manifest ... --manifest-sha256 ...`` from PR #25) without
modifying shared benchmark or evaluation modules.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from src.core.config import ROOT, SUITES, SUITES_DIR

LEAKED_RUNTIME_KEYS = frozenset({"expected_answer", "expected_page_ids", "category"})


def collect_git_provenance(root: Path = ROOT) -> dict[str, Any]:
    """Capture current Git commit SHA, branch, and working-tree cleanliness."""
    provenance: dict[str, Any] = {
        "commit": None,
        "branch": None,
        "dirty": None,
        "status_lines": [],
    }
    try:
        provenance["commit"] = subprocess.check_output(
            ("git", "rev-parse", "HEAD"),
            cwd=root,
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
        provenance["branch"] = subprocess.check_output(
            ("git", "rev-parse", "--abbrev-ref", "HEAD"),
            cwd=root,
            text=True,
            stderr=subprocess.PIPE,
        ).strip()
    except (OSError, subprocess.SubprocessError) as error:
        provenance["git_error"] = str(error)
        return provenance

    try:
        status_output = subprocess.check_output(
            ("git", "status", "--porcelain", "--untracked-files=all"),
            cwd=root,
            text=True,
            stderr=subprocess.PIPE,
        )
        lines = [line for line in status_output.splitlines() if line.strip()]
        provenance["dirty"] = bool(lines)
        provenance["status_lines"] = lines
    except (OSError, subprocess.SubprocessError) as error:
        provenance["dirty"] = None
        provenance["status_error"] = str(error)
    return provenance


def require_clean_commit(expected_commit: str, provenance: dict[str, Any]) -> None:
    """Enforce a clean checkout at an exact 40-character commit SHA."""
    if not re.fullmatch(r"[0-9a-f]{40}", expected_commit):
        raise ValueError("Expected commit must be a 40-character lowercase hex SHA.")
    if provenance.get("commit") != expected_commit:
        raise ValueError(
            f"HEAD commit mismatch: expected {expected_commit}, found {provenance.get('commit')!r}."
        )
    if provenance.get("dirty") is not False:
        raise ValueError("Clean git checkout required when --commit is specified.")


def load_runtime_manifest(
    *,
    suite: str = "capstone",
    manifest_path: Path | None = None,
    manifest_sha256: str | None = None,
    suites_dir: Path = SUITES_DIR,
) -> tuple[Path, str, dict[str, Any]]:
    """Load and validate a runtime manifest without reading any scoring key."""
    if manifest_path is not None:
        resolved = manifest_path.resolve()
    elif suite == "external":
        raise ValueError("External suite requires --manifest and --manifest-sha256.")
    elif suite in SUITES:
        resolved = (suites_dir / SUITES[suite]).resolve()
    else:
        raise ValueError(f"Unknown suite {suite!r}.")

    raw = resolved.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if manifest_sha256 is not None:
        expected = manifest_sha256.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("manifest_sha256 must be a 64-character hex digest.")
        if actual_sha != expected:
            raise ValueError(
                f"Manifest SHA-256 mismatch: expected {expected}, found {actual_sha}."
            )
    elif suite == "external":
        raise ValueError("External suite requires --manifest-sha256.")

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Runtime manifest must be a JSON object.")
    documents = data.get("documents")
    questions = data.get("questions")
    if not isinstance(documents, list) or not isinstance(questions, list) or not questions:
        raise ValueError("Runtime manifest must contain documents and non-empty questions lists.")

    seen_doc_ids: set[str] = set()
    for doc in documents:
        if not isinstance(doc, dict) or not isinstance(doc.get("id"), str) or not doc["id"].strip():
            raise ValueError("Invalid document entry in runtime manifest.")
        if doc["id"] in seen_doc_ids:
            raise ValueError(f"Duplicate document ID in runtime manifest: {doc['id']}")
        seen_doc_ids.add(doc["id"])

    seen_q_ids: set[str] = set()
    for question in questions:
        if (
            not isinstance(question, dict)
            or not isinstance(question.get("id"), str)
            or not question["id"].strip()
            or not isinstance(question.get("question"), str)
            or not question["question"].strip()
        ):
            raise ValueError("Invalid question entry in runtime manifest.")
        if LEAKED_RUNTIME_KEYS.intersection(question):
            raise ValueError("Runtime manifest must not contain scoring key fields.")
        if question["id"] in seen_q_ids:
            raise ValueError(f"Duplicate question ID in runtime manifest: {question['id']}")
        seen_q_ids.add(question["id"])

    return resolved, actual_sha, data


def validate_offline_reference(
    manifest: dict[str, Any],
    ref_questions: list[dict[str, Any]],
    index_documents: list[dict[str, Any]],
) -> None:
    """Validate an offline scoring key against the runtime manifest and indexed pages.

    Mirrors ``src.evaluation.external.validate_key`` on ``main`` so changed
    question text, mismatched IDs, mismatched documents, or out-of-range target
    pages block offline scoring.
    """
    if not isinstance(ref_questions, list) or not ref_questions:
        raise ValueError("Offline reference questions must be a non-empty list.")

    expected_questions = {q["id"]: q["question"] for q in manifest["questions"]}
    actual_questions: dict[str, str] = {}
    for item in ref_questions:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not isinstance(item.get("question"), str)
        ):
            raise ValueError(
                "Offline reference entries must contain string id and question fields."
            )
        if item["id"] in actual_questions:
            raise ValueError(f"Duplicate question ID in offline reference: {item['id']}")
        actual_questions[item["id"]] = item["question"]

    if len(actual_questions) != len(expected_questions) or actual_questions != expected_questions:
        raise ValueError(
            "Offline reference questions do not match the runtime manifest question IDs or text."
        )

    counts = {doc["source"]: sum(doc["pages"].values()) for doc in index_documents}
    expected_doc_ids = {doc["id"] for doc in manifest["documents"]}
    expected_total = manifest.get("expected_total_pages")
    if (
        set(counts) != expected_doc_ids
        or len(counts) != len(index_documents)
        or (expected_total is not None and sum(counts.values()) != expected_total)
    ):
        raise ValueError("Indexed documents do not match the runtime manifest.")

    for item in ref_questions:
        pages = item.get("expected_page_ids")
        if not isinstance(pages, list):
            raise ValueError(f"Invalid expected_page_ids for {item['id']}.")
        category = item.get("category")
        if category is not None and (not pages) != (category == "out_of_scope"):
            raise ValueError(f"Invalid scoring targets for category on {item['id']}.")
        for page in pages:
            if not isinstance(page, str):
                raise ValueError(f"Invalid target page entry on {item['id']}.")
            source, sep, number = page.rpartition("::p")
            if not sep or not number.isdecimal() or not 1 <= int(number) <= counts.get(source, 0):
                raise ValueError(f"Scoring page outside indexed documents: {page}")


def lookup_ollama_model_info(
    model: str,
    base_url: str = "http://127.0.0.1:11434",
    timeout: int = 2,
) -> dict[str, Any]:
    """Best-effort lookup of local Ollama model digest/ID for provenance records."""
    try:
        request = Request(
            f"{base_url.rstrip('/')}/api/tags",
            headers={"Accept": "application/json"},
        )
        with urlopen(request, timeout=timeout) as response:
            tags = json.load(response)
        models = tags.get("models") if isinstance(tags, dict) else None
        if not isinstance(models, list):
            return {"model": model, "verified": False, "lookup_error": "invalid_tags_response"}
        accepted = {model}
        if ":" not in model:
            accepted.add(f"{model}:latest")
        matched = next(
            (
                entry
                for entry in models
                if isinstance(entry, dict)
                and (entry.get("name") in accepted or entry.get("model") in accepted)
            ),
            None,
        )
        if matched is None:
            return {"model": model, "verified": False, "lookup_error": "model_not_in_tags"}
        digest = str(matched.get("digest", "")).removeprefix("sha256:").strip().lower()
        return {
            "model": matched.get("name", model),
            "digest": digest or None,
            "model_id": digest[:12] if digest else None,
            "verified": bool(digest),
        }
    except (OSError, ValueError, TypeError) as error:
        return {"model": model, "verified": False, "lookup_error": str(error)}
