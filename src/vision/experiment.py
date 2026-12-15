"""Standalone Phase 4 CLI for E4 crop comparison and E5 selective routing.

Reuses the shared corpus manifest, SHA-256 verification, indexing, BM25 ranking,
and readers from ``src.core.config`` and ``src.retrieval.page_retrieval`` without
modifying shared benchmark runner files.
"""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from src.core.config import OCR_SHA256, RESULTS_DIR, SUITES, SUITES_DIR, sha256
from src.retrieval.page_retrieval import (
    ask_image_pages,
    index_pdfs,
    rank,
    validate_page_total,
)
from src.vision.cropper import (
    SOURCE_DPI,
    VISION_MODEL,
    VISION_NUM_CTX,
    ask_cropped_image_pages,
)
from src.vision.router import TEXT_MODEL, TEXT_NUM_CTX, route_and_answer


def verify_inputs(manifest: dict, input_dir: Path) -> dict[str, str]:
    """Verify all PDF and OCR SHA-256 checksums before indexing."""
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


def _selected_metadata(selected: list[dict]) -> list[dict]:
    return [
        {
            "id": f"E{i}",
            "source": page["source"],
            "page": page["page"],
            "route": page["route"],
        }
        for i, page in enumerate(selected, start=1)
    ]


def _public_candidates(candidates: list[dict]) -> list[dict]:
    return [
        {key: value for key, value in item.items() if key != "body"}
        for item in candidates
    ]


def run_experiment(
    *,
    mode: str,
    input_dir: Path,
    suite: str = "capstone",
    cases: list[str] | None = None,
    top_k: int = 5,
    image_num_ctx: int = VISION_NUM_CTX,
    disable_crops: bool = False,
    save_images: bool = False,
    output_dir: Path | None = None,
) -> Path:
    """Run E4 full-page vs. auto-crop comparison or E5 selective routing."""
    manifest_path = SUITES_DIR / SUITES[suite]
    manifest = json.loads(manifest_path.read_bytes())
    resolved_input = input_dir.resolve()
    input_hashes = verify_inputs(manifest, resolved_input)

    case_filter = set(cases) if cases else None
    questions = [
        item for item in manifest["questions"]
        if case_filter is None or item["id"] in case_filter
    ]
    if not questions:
        raise ValueError(f"No matching question IDs in suite {suite!r}: {cases}")

    documents = {doc["id"]: resolved_input / doc["file"] for doc in manifest["documents"]}

    started = datetime.now(UTC)
    if output_dir is None:
        RESULTS_DIR.mkdir(exist_ok=True)
        run_dir = Path(
            mkdtemp(prefix=f"{started:%Y%m%dT%H%M%SZ}-{mode}-{suite}-", dir=RESULTS_DIR)
        )
    else:
        run_dir = output_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

    database = sqlite3.connect(":memory:")
    try:
        index_stats = index_pdfs(database, manifest["documents"], resolved_input)
        validate_page_total(manifest, index_stats)
        pending = []
        for case in questions:
            t0 = perf_counter()
            candidates = rank(database, case["question"], top_k)
            retrieval_seconds = round(perf_counter() - t0, 6)
            pending.append((case, candidates, candidates[:3], retrieval_seconds))
    finally:
        database.close()

    run_meta = {
        "mode": mode,
        "suite": suite,
        "case_ids": [case["id"] for case in questions],
        "top_k": top_k,
        "read_top_n": 3,
        "text_model": TEXT_MODEL,
        "text_num_ctx": TEXT_NUM_CTX,
        "vision_model": VISION_MODEL,
        "image_num_ctx": image_num_ctx,
        "image_dpi": SOURCE_DPI,
        "use_crops": not disable_crops,
        "started_utc": started.isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pymupdf": version("PyMuPDF"),
            "sqlite": sqlite3.sqlite_version,
        },
        "manifest_sha256": sha256(manifest_path),
        "input_sha256": input_hashes,
    }

    completed_case_ids: list[str] = []
    blocked_case_id: str | None = None
    responses_path = run_dir / "responses.jsonl"
    with responses_path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(
            json.dumps(
                {
                    "type": "index",
                    "mode": mode,
                    "documents": index_stats,
                    "top_k": top_k,
                    "image_num_ctx": image_num_ctx,
                    "image_dpi": SOURCE_DPI,
                    "use_crops": not disable_crops,
                }
            )
            + "\n"
        )
        out.flush()

        for case, candidates, selected, retrieval_seconds in pending:
            case_images_dir = (run_dir / "images" / case["id"]) if save_images else None
            t0 = perf_counter()
            base_record = {
                "type": "query",
                "mode": mode,
                "case_id": case["id"],
                "top_k": top_k,
                "candidates": _public_candidates(candidates),
                "selected_evidence": _selected_metadata(selected),
                "retrieval_seconds": retrieval_seconds,
            }
            if mode == "e4-compare":
                full_page = ask_image_pages(
                    case["question"], selected, documents, num_ctx=image_num_ctx
                )
                if full_page.get("status") == "blocked":
                    record = {
                        **base_record,
                        "full_page": full_page,
                        "auto_crop": None,
                        "status": "blocked",
                        "blocked_stage": "full_page",
                        "error": full_page.get("error"),
                    }
                else:
                    auto_crop = ask_cropped_image_pages(
                        case["question"],
                        selected,
                        documents,
                        num_ctx=image_num_ctx,
                        dpi=SOURCE_DPI,
                        save_images_dir=case_images_dir,
                    )
                    if auto_crop.get("status") == "blocked":
                        record = {
                            **base_record,
                            "full_page": full_page,
                            "auto_crop": auto_crop,
                            "status": "blocked",
                            "blocked_stage": "auto_crop",
                            "error": auto_crop.get("error"),
                        }
                    else:
                        record = {
                            **base_record,
                            "full_page": full_page,
                            "auto_crop": auto_crop,
                            "status": "compared",
                        }
            elif mode == "e5-route":
                routed = route_and_answer(
                    case["question"],
                    selected,
                    documents,
                    use_crops=not disable_crops,
                    image_num_ctx=image_num_ctx,
                    dpi=SOURCE_DPI,
                    save_images_dir=case_images_dir,
                )
                record = {**base_record, **routed}
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            record["seconds_excluding_index"] = round(
                retrieval_seconds + (perf_counter() - t0), 6
            )
            out.write(json.dumps(record) + "\n")
            out.flush()
            print(case["id"], record["status"], flush=True)
            if record["status"] == "blocked":
                blocked_case_id = case["id"]
                break
            completed_case_ids.append(case["id"])

    exit_code = 1 if blocked_case_id is not None else 0
    run_meta["finished_utc"] = datetime.now(UTC).isoformat()
    run_meta["exit_code"] = exit_code
    run_meta["blocked"] = blocked_case_id is not None
    run_meta["completed_case_ids"] = completed_case_ids
    run_meta["blocked_case_id"] = blocked_case_id
    run_meta["responses_sha256"] = sha256(responses_path)
    (run_dir / "run.json").write_text(
        json.dumps(run_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Run folder: {run_dir}", flush=True)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("e4-compare", "e5-route"),
        required=True,
        help="Run E4 full-page vs. auto-crop comparison or E5 selective routing.",
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, default="capstone")
    parser.add_argument(
        "--case",
        action="append",
        help="Question ID to run (may be repeated). Omit to run the entire suite.",
    )
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=5)
    parser.add_argument("--image-num-ctx", type=int, default=VISION_NUM_CTX)
    parser.add_argument(
        "--disable-crops",
        action="store_true",
        help="Disable automatic cropping in E5 while keeping routing fixed.",
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save rendered crop/fallback PNGs inside the gitignored run folder.",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.image_num_ctx < 1:
        parser.error("Image context must be a positive integer.")

    run_dir = run_experiment(
        mode=args.mode,
        input_dir=args.input_dir,
        suite=args.suite,
        cases=args.case,
        top_k=args.top_k,
        image_num_ctx=args.image_num_ctx,
        disable_crops=args.disable_crops,
        save_images=args.save_images,
        output_dir=args.output_dir,
    )
    run_meta = json.loads((run_dir / "run.json").read_bytes())
    return int(run_meta.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
