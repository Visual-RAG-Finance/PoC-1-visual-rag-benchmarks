"""Run a page-retrieval suite from a clean checkout of a reviewed commit."""

import argparse
import json
import platform
import re
import sqlite3
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp

from src.core.config import (
    OCR_SHA256,
    RESULTS_DIR,
    ROOT,
    SUITES,
    SUITES_DIR,
    sha256,
)
from src.core.config import (
    PAGE_RETRIEVAL_RUNNER as RUNNER,
)
from src.evaluation.external import load_external


def git(*args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=ROOT, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Full SHA of the reviewed commit.")
    parser.add_argument("--suite", choices=(*SUITES, "external"), required=True)
    parser.add_argument("--manifest", type=Path, help="External runtime JSON only.")
    parser.add_argument("--manifest-sha256", help="Independently reviewed manifest digest.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--case", help="Run one question against the entire suite corpus.")
    parser.add_argument("--multiple-pages", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--answer-mode", choices=("auto", "text", "image"), default="auto")
    parser.add_argument(
        "--image-num-ctx", type=int, default=8192,
        help="Ollama context tokens for the explicit image comparator (default 8192).",
    )
    args = parser.parse_args()

    if args.image_num_ctx < 1:
        parser.error("Image context must be a positive integer.")
    if args.image_num_ctx != 8192 and (args.answer_mode != "image" or args.retrieve_only):
        parser.error("Custom image context requires image answer mode with model calls.")

    if args.suite in ("capstone", "external") and (args.top_k != 5 or not args.multiple_pages):
        parser.error(f"{args.suite.capitalize()} requires --top-k 5 --multiple-pages.")

    if not re.fullmatch(r"[0-9a-f]{40}", args.commit) or git("rev-parse", "HEAD") != args.commit:
        parser.error("Check out the reviewed commit and pass its full SHA.")
    if git("status", "--porcelain", "--untracked-files=all"):
        parser.error("Use a clean checkout. Review changes in a separate branch.")

    if args.suite == "external":
        if not args.manifest or not args.manifest_sha256:
            parser.error("External runs require --manifest and --manifest-sha256.")
        manifest_path = args.manifest.resolve()
        try:
            _, manifest = load_external(manifest_path, args.manifest_sha256)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    else:
        if args.manifest is not None or args.manifest_sha256 is not None:
            parser.error("Only external runs accept manifest overrides.")
        manifest_path = SUITES_DIR / SUITES[args.suite]
        manifest = json.loads(manifest_path.read_bytes())
    case_ids = [case["id"] for case in manifest["questions"]]
    if args.case is not None and args.case not in case_ids:
        parser.error(f"Unknown case {args.case!r} for suite {args.suite}.")

    input_dir = args.input_dir.resolve()
    expected_inputs = {
        **{doc["file"]: doc["sha256"] for doc in manifest["documents"]},
        "tessdata/eng.traineddata": OCR_SHA256,
    }
    input_hashes = {}
    for filename, expected_hash in expected_inputs.items():
        try:
            path = (input_dir / filename).resolve()
            if args.suite == "external" and not path.is_relative_to(input_dir):
                parser.error("External input resolves outside the input directory.")
            input_hashes[filename] = sha256(path)
        except OSError as error:
            parser.error(f"Cannot read {filename}: {error}")
        if input_hashes[filename] != expected_hash:
            parser.error(f"SHA-256 mismatch for {filename}. Use the original benchmark input.")

    pymupdf_version = version("PyMuPDF")
    RESULTS_DIR.mkdir(exist_ok=True)
    started = datetime.now(UTC)
    run_dir = Path(mkdtemp(prefix=f"{started:%Y%m%dT%H%M%SZ}-{args.suite}-", dir=RESULTS_DIR))
    print(f"Run folder: {run_dir}", flush=True)
    results = run_dir / "responses.jsonl"
    command = [
        sys.executable,
        str(RUNNER),
        "--manifest",
        str(manifest_path),
        "--input-dir",
        str(input_dir),
        "--output",
        str(results),
        "--top-k", str(args.top_k),
        "--answer-mode", args.answer_mode,
        "--image-num-ctx", str(args.image_num_ctx),
    ]
    if args.suite == "external":
        command.extend(("--manifest-sha256", args.manifest_sha256))
    if args.case is not None:
        command.extend(("--case", args.case))
    if args.multiple_pages:
        command.append("--multiple-pages")
    if args.retrieve_only:
        command.append("--retrieve-only")
    run_info = {
        "commit": args.commit,
        "suite": args.suite,
        "case_ids": [args.case] if args.case is not None else case_ids,
        "retrieve_only": args.retrieve_only,
        "multiple_pages": args.multiple_pages,
        "top_k": args.top_k,
        "answer_mode": args.answer_mode,
        "image_num_ctx": args.image_num_ctx,
        "started_utc": started.isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pymupdf": pymupdf_version,
            "sqlite": sqlite3.sqlite_version,
        },
        "runner_sha256": sha256(RUNNER),
        "manifest_sha256": args.manifest_sha256 or sha256(manifest_path),
        "input_sha256": input_hashes,
    }
    log = run_dir / "runner.log"
    run_file = run_dir / "run.json"
    run_file.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    with log.open("wb") as stream:
        result = subprocess.run(
            command, check=False, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
        )
    run_info.update(
        finished_utc=datetime.now(UTC).isoformat(),
        exit_code=result.returncode,
        responses_sha256=sha256(results) if results.is_file() else None,
    )
    run_file.write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(f"Runner exit code: {result.returncode}. See {log.name} and run.json for details.")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
