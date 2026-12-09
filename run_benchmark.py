"""Run a page-retrieval suite from a clean checkout of a reviewed commit."""

import argparse
import hashlib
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

ROOT = Path(__file__).resolve().parent
PAGE_RETRIEVAL = ROOT / "poc-visual" / "holdout" / "page_retrieval"
SUITES = {"pilot": "inputs.json", "regression": "regression_inputs.json"}
OCR_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"


def git(*args: str) -> str:
    return subprocess.check_output(("git", *args), cwd=ROOT, text=True).strip()


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="Full SHA of the reviewed commit.")
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--case", help="Run one question against the entire suite corpus.")
    parser.add_argument("--multiple-pages", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()

    if not re.fullmatch(r"[0-9a-f]{40}", args.commit) or git("rev-parse", "HEAD") != args.commit:
        parser.error("Check out the reviewed commit and pass its full SHA.")
    if git("status", "--porcelain", "--untracked-files=all"):
        parser.error("Use a clean checkout. Review changes in a separate branch.")

    manifest_path = PAGE_RETRIEVAL / SUITES[args.suite]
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
            input_hashes[filename] = sha256(input_dir / filename)
        except OSError as error:
            parser.error(f"Cannot read {filename}: {error}")
        if input_hashes[filename] != expected_hash:
            parser.error(f"SHA-256 mismatch for {filename}. Use the original benchmark input.")

    pymupdf_version = version("PyMuPDF")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    started = datetime.now(UTC)
    run_dir = Path(mkdtemp(prefix=f"{started:%Y%m%dT%H%M%SZ}-{args.suite}-", dir=runs))
    print(f"Run folder: {run_dir}", flush=True)
    runner = PAGE_RETRIEVAL / "run_page_check.py"
    results = run_dir / "responses.jsonl"
    command = [
        sys.executable,
        str(runner),
        "--manifest",
        str(manifest_path),
        "--input-dir",
        str(input_dir),
        "--output",
        str(results),
    ]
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
        "started_utc": started.isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pymupdf": pymupdf_version,
            "sqlite": sqlite3.sqlite_version,
        },
        "runner_sha256": sha256(runner),
        "manifest_sha256": sha256(manifest_path),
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
