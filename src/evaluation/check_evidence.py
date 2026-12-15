"""Check submitted run evidence before a reviewer scores the answers."""

import argparse
import json
import re
import subprocess
from pathlib import Path

from src.core.config import OCR_SHA256, ROOT, SUITES, sha256
from src.evaluation.external import load_external


def approved_file(commit: str, paths: tuple[str, ...]) -> bytes:
    """Read the reviewed version, including paths used before the src migration."""
    for path in paths:
        result = subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=ROOT, capture_output=True, check=False,
        )
        if result.returncode == 0:
            return result.stdout
    raise ValueError(f"Cannot read approved file at {commit}: {paths[0]}")


def check_evidence(
    folder: Path, commit: str, suite: str, case: str | None = None,
    retrieve_only: bool = False, multiple_pages: bool = False,
    top_k: int = 3, answer_mode: str = "auto",
    image_num_ctx: int = 8192, manifest: Path | None = None, manifest_sha256: str | None = None,
) -> None:
    """Raise ValueError for incomplete evidence. Leave submitted files untouched."""
    import hashlib

    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Use the full reviewed commit SHA from the run issue.")
    legacy = {"pilot": "inputs.json", "regression": "regression_inputs.json"}
    if suite == "external":
        if not manifest or not manifest_sha256 or top_k != 5 or not multiple_pages:
            raise ValueError("External checks need a pinned manifest, top five and multiple pages.")
        manifest_bytes, manifest = load_external(manifest, manifest_sha256)
    else:
        if manifest is not None or manifest_sha256 is not None:
            raise ValueError("Only external checks accept manifest overrides.")
        paths = (f"data/suites/{SUITES[suite]}",)
        if suite in legacy:
            paths += (f"poc-visual/holdout/page_retrieval/{legacy[suite]}",)
        manifest_bytes = approved_file(commit, paths)
        manifest = json.loads(manifest_bytes)
    runner_bytes = approved_file(commit, (
        "src/retrieval/page_retrieval.py",
        "poc-visual/holdout/page_retrieval/run_page_check.py",
    ))
    expected_cases = [item["id"] for item in manifest["questions"]]
    if case is not None:
        if case not in expected_cases:
            raise ValueError(f"Unknown case for the reviewed suite: {case}")
        expected_cases = [case]

    for filename in ("run.json", "runner.log", "responses.jsonl"):
        if not (folder / filename).is_file():
            raise ValueError(f"Missing evidence file: {filename}")
    info = json.loads((folder / "run.json").read_bytes())
    expected_inputs = {item["file"]: item["sha256"] for item in manifest["documents"]}
    expected_inputs["tessdata/eng.traineddata"] = OCR_SHA256
    expected_info = {
        "commit": commit, "suite": suite, "case_ids": expected_cases,
        "retrieve_only": retrieve_only, "multiple_pages": multiple_pages,
        "runner_sha256": hashlib.sha256(runner_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "input_sha256": expected_inputs,
        "responses_sha256": sha256(folder / "responses.jsonl"),
    }
    for field, expected in expected_info.items():
        if info.get(field) != expected:
            raise ValueError(f"Run metadata mismatch: {field}")
    for field, expected, default in (
        ("top_k", top_k, 3), ("answer_mode", answer_mode, "auto"),
        ("image_num_ctx", image_num_ctx, 8192),
    ):
        if info.get(field, default) != expected:
            raise ValueError(f"Run metadata mismatch: {field}")
    if type(info.get("exit_code")) is not int or info["exit_code"] != 0:
        raise ValueError("The runner did not finish successfully. Review runner.log.")
    if not info.get("started_utc") or not info.get("finished_utc"):
        raise ValueError("Run timestamps are missing.")

    records = [json.loads(line) for line in (folder / "responses.jsonl").read_text(
        encoding="utf-8"
    ).splitlines() if line.strip()]
    if not records or records[0].get("type") != "index":
        raise ValueError("The first response record must describe the index.")
    if suite == "external" and records[0].get("manifest_sha256") != manifest_sha256:
        raise ValueError("Index manifest mismatch.")
    documents = records[0]["documents"]
    if suite in ("capstone", "external") and records[0].get("retrieve_only") is not retrieve_only:
        raise ValueError("Index mode mismatch: retrieve_only")
    if "expected_total_pages" in manifest:
        total = sum(sum(doc["pages"].values()) for doc in documents)
        if total != manifest["expected_total_pages"]:
            raise ValueError("Index page count does not match the approved corpus.")
    if sorted(item["source"] for item in documents) != sorted(
        item["id"] for item in manifest["documents"]
    ):
        raise ValueError("The index does not contain exactly the approved documents.")
    queries = records[1:]
    if any(item.get("type") != "query" for item in queries):
        raise ValueError("Expected only query records after the index.")
    if sorted(item["case_id"] for item in queries) != sorted(expected_cases):
        raise ValueError("Query records have missing, extra, or duplicate case IDs.")
    statuses = {"retrieved", "NOT_COVERED"} if retrieve_only else {
        "answered", "NOT_COVERED", "invalid_response", "invalid_citation",
        "incomplete_scan", "scan_amount_mismatch",
    }
    for item in queries:
        label = item["case_id"]
        if suite in ("capstone", "external") and not isinstance(item.get("candidates"), list):
            raise ValueError(f"{label} is missing a valid candidates list.")
        for field, expected, default in (
            ("top_k", top_k, 3), ("answer_mode", answer_mode, "auto"),
            ("image_num_ctx", image_num_ctx, 8192),
        ):
            if item.get(field, default) != expected or records[0].get(field, default) != expected:
                raise ValueError(f"{label} response mode mismatch: {field}")
        if answer_mode == "image" and not retrieve_only and item.get("candidates"):
            options = item.get("request_options")
            if options is not None or image_num_ctx != 8192:
                if not isinstance(options, dict) or options.get("num_ctx") != image_num_ctx:
                    raise ValueError(f"{label} request context does not match image_num_ctx.")
        if item.get("status") == "blocked":
            raise ValueError(f"{label} is blocked. Report the error before any retry.")
        if item.get("status") not in statuses:
            raise ValueError(f"{label} has a missing or unexpected status.")
        attempts = item.get("attempts", [])
        replies = [item, *attempts]
        if any(reply.get("status") == "blocked" or reply.get("error") for reply in replies):
            raise ValueError(f"{label} contains an execution error. Report it before any retry.")
        needs_raw = item.get("status") != "NOT_COVERED" or (
            suite in ("capstone", "external") and answer_mode != "auto"
            and bool(item.get("candidates"))
        )
        if not retrieve_only and needs_raw and not any(
            isinstance(reply.get("raw_response"), dict) and reply["raw_response"]
            for reply in replies
        ):
            raise ValueError(f"{label} is missing its raw model response.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Run folder or submitted evidence folder.")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--suite", choices=(*SUITES, "external"), required=True)
    parser.add_argument("--manifest", type=Path, help="External runtime JSON only.")
    parser.add_argument("--manifest-sha256", help="Independently reviewed manifest digest.")
    parser.add_argument("--case")
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--multiple-pages", action="store_true")
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--answer-mode", choices=("auto", "text", "image"), default="auto")
    parser.add_argument("--image-num-ctx", type=int, default=8192,
                        help="Must match the run's explicit image context (default 8192).")
    args = parser.parse_args()
    try:
        check_evidence(
            args.folder, args.commit, args.suite, args.case,
            args.retrieve_only, args.multiple_pages,
            args.top_k, args.answer_mode,
            args.image_num_ctx, args.manifest, args.manifest_sha256,
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"Evidence check failed: {error}")
        return 1
    print("Evidence is complete for review. Answer and citation scoring is still pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
