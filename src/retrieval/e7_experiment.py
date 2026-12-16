"""Standalone E7 CLI: unchanged BM25 vs. dense BGE-M3 vs. RRF hybrid retrieval.

Reuses ``src.core.config``, ``src.retrieval.page_retrieval``, and
``src.evaluation.capstone_score`` without modifying shared runner, checker, or
scorer files.

- ``bm25`` is the Story 1 baseline (unchanged ``page_retrieval.rank``).
- ``dense_bge_m3`` and ``hybrid_rrf`` are explicitly labelled as
  **Story 2 integration experiments** (no reranker).
- All three arms operate on the exact same PyMuPDF/Tesseract indexed page text
  and canonical ``<source>::p<page>`` IDs. Dense BGE-M3 embeds fixed page
  ``body`` text only (no issuer prepended) using 450-word windows with 64-word
  overlap and max-pooling aggregation.
- RRF fuses all BM25-matched pages and all dense-ranked pages with ``k = 60``,
  1-based ranks, missing pages scoring ``0.0``, and no pre-fusion cutoff.
- Runtime retrieval never reads ``data/questions.json``, expected answers,
  target pages, or categories. Offline evaluation runs strictly after all
  rankings are written to disk and validates exact question IDs, question text,
  documents, and page bounds against the runtime manifest before scoring.
- Supports both built-in suites (``pilot``, ``regression``, ``capstone``) and
  external private runtime packs (``--suite external --manifest ...
  --manifest-sha256 ...``), recording ``manifest_sha256`` in every arm's index
  record and full Git/dataset/model provenance in ``run.json``.
- Output layout: E7 writes a standalone multi-arm experiment directory
  (``bm25.responses.jsonl``, ``dense_bge_m3.responses.jsonl``,
  ``hybrid_rrf.responses.jsonl``, and ``run.json``). It is not a single-arm
  ``src.evaluation.check_evidence`` bundle; each per-arm ``*.responses.jsonl``
  uses ``answer_mode="auto"`` and ``retrieve_only=True`` matching the PR #13
  retrieval-only schema and works directly with
  ``python -m src.evaluation.capstone_score --retrieve-only``.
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
from typing import Any

from src.core.config import DATA_DIR, OCR_SHA256, RESULTS_DIR, SUITES, SUITES_DIR, sha256
from src.evaluation.capstone_score import retrieval_metrics
from src.retrieval import bge_m3_retrieval as bge_m3_module
from src.retrieval.bge_m3_retrieval import (
    ARM_BM25,
    ARM_DENSE_BGE_M3,
    ARM_HYBRID_RRF,
    ARM_LABELS,
    BGE_M3_MODEL,
    DEFAULT_BATCH_SIZE,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TOP_K,
    DEFAULT_WINDOW_WORDS,
    EXPECTED_BGE_M3_ID_PREFIX,
    READ_TOP_N,
    RRF_K,
    DensePageIndex,
    load_indexed_pages,
    public_candidate,
    rank_bm25_all,
    reciprocal_rank_fusion,
    retrieval_strategy_metadata,
    selected_evidence_from_candidates,
    unload_embed_model,
    verify_bge_m3_model,
)
from src.retrieval.experiment_provenance import (
    collect_git_provenance,
    load_runtime_manifest,
    require_clean_commit,
    validate_offline_reference,
)
from src.retrieval.page_retrieval import index_pdfs, validate_page_total


def verify_inputs(manifest: dict[str, Any], input_dir: Path) -> dict[str, str]:
    """Verify all source PDF and Tesseract OCR SHA-256 checksums before indexing."""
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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return sha256(path)


def run_e7_retrieval(
    *,
    input_dir: Path,
    suite: str = "capstone",
    manifest_path: Path | None = None,
    manifest_sha256: str | None = None,
    cases: list[str] | None = None,
    top_k: int = DEFAULT_TOP_K,
    window_words: int = DEFAULT_WINDOW_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rrf_k: int = RRF_K,
    expected_bge_m3_id: str = EXPECTED_BGE_M3_ID_PREFIX,
    require_commit: str | None = None,
    output_dir: Path | None = None,
    score_questions_path: Path | None = None,
) -> Path:
    """Run E7 retrieval-only comparison: unchanged BM25, dense BGE-M3, and RRF hybrid."""
    if suite in {"capstone", "external"} and top_k != 5:
        raise ValueError(f"Suite {suite!r} shared comparison requires top_k=5.")
    if score_questions_path is not None and cases:
        raise ValueError(
            "Offline retrieval metrics (--compute-retrieval-metrics) require the full suite "
            "and cannot be combined with --case."
        )

    git_info = collect_git_provenance()
    if require_commit is not None:
        require_clean_commit(require_commit, git_info)

    resolved_manifest, computed_manifest_sha, manifest = load_runtime_manifest(
        suite=suite,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        suites_dir=SUITES_DIR,
    )
    resolved_input = input_dir.resolve()
    input_hashes = verify_inputs(manifest, resolved_input)

    manifest_question_ids = {item["id"] for item in manifest["questions"]}
    if cases:
        requested = list(dict.fromkeys(cases))
        unknown = [cid for cid in requested if cid not in manifest_question_ids]
        if unknown:
            raise ValueError(f"Unknown requested case ID(s) for suite {suite!r}: {unknown}")
        case_filter: set[str] | None = set(requested)
    else:
        case_filter = None

    questions = [
        item
        for item in manifest["questions"]
        if case_filter is None or item["id"] in case_filter
    ]
    if not questions:
        raise ValueError(f"No matching question IDs in suite {suite!r}: {cases}")

    started = datetime.now(UTC)
    if output_dir is None:
        RESULTS_DIR.mkdir(exist_ok=True)
        run_dir = Path(
            mkdtemp(prefix=f"{started:%Y%m%dT%H%M%SZ}-e7-retrieval-{suite}-", dir=RESULTS_DIR)
        )
    else:
        run_dir = output_dir.resolve()
        run_dir.mkdir(parents=True, exist_ok=False)

    database = sqlite3.connect(":memory:")
    try:
        index_stats = index_pdfs(database, manifest["documents"], resolved_input)
        validate_page_total(manifest, index_stats)
        fixed_pages = load_indexed_pages(database)

        # Verify model ID before loading, embed pages + queries in small batches,
        # and guarantee bge-m3 is unloaded once on both normal and error paths.
        bge_m3_info = verify_bge_m3_model(
            model=BGE_M3_MODEL,
            expected_id_prefix=expected_bge_m3_id,
        )
        embed_queries_entered = False
        bge_m3_unloaded = False
        try:
            dense_index = DensePageIndex.build(
                fixed_pages,
                model=BGE_M3_MODEL,
                expected_id_prefix=expected_bge_m3_id,
                window_words=window_words,
                overlap_words=overlap_words,
                batch_size=batch_size,
                unload_after=False,
                verify_model=False,
            )
            dense_index.model_info = bge_m3_info
            t_qembed = perf_counter()
            embed_queries_entered = True
            query_vectors = dense_index.embed_queries(
                [case["question"] for case in questions],
                batch_size=batch_size,
                unload_after=True,
            )
            bge_m3_unloaded = True
            query_embed_seconds = round(perf_counter() - t_qembed, 6)
        finally:
            if not bge_m3_unloaded and not embed_queries_entered:
                try:
                    unload_embed_model(model=BGE_M3_MODEL)
                except (OSError, ValueError):
                    pass

        arm_queries: dict[str, list[dict[str, Any]]] = {
            ARM_BM25: [],
            ARM_DENSE_BGE_M3: [],
            ARM_HYBRID_RRF: [],
        }

        total_pages = len(fixed_pages)
        for case, query_vector in zip(questions, query_vectors, strict=True):
            t0 = perf_counter()
            bm25_full = rank_bm25_all(database, case["question"], total_pages=total_pages)
            bm25_seconds = round(perf_counter() - t0, 6)

            t1 = perf_counter()
            dense_full = dense_index.rank_from_query_vector(query_vector, top_k=None)
            dense_seconds = round(perf_counter() - t1, 6)

            t2 = perf_counter()
            hybrid_top = reciprocal_rank_fusion(
                bm25_full,
                dense_full,
                k=rrf_k,
                top_k=top_k,
            )
            hybrid_seconds = round(perf_counter() - t2, 6)

            per_arm = {
                ARM_BM25: (bm25_full[:top_k], bm25_seconds),
                ARM_DENSE_BGE_M3: (dense_full[:top_k], dense_seconds),
                ARM_HYBRID_RRF: (
                    hybrid_top,
                    round(bm25_seconds + dense_seconds + hybrid_seconds, 6),
                ),
            }
            for arm_name, (arm_top, elapsed) in per_arm.items():
                arm_queries[arm_name].append(
                    {
                        "type": "query",
                        "case_id": case["id"],
                        "question": case["question"],
                        "arm": arm_name,
                        "experiment_scope": ARM_LABELS[arm_name]["experiment_scope"],
                        "top_k": top_k,
                        "answer_mode": "auto",
                        "status": "retrieved" if arm_top else "NOT_COVERED",
                        "candidates": [public_candidate(item) for item in arm_top],
                        "selected_evidence": selected_evidence_from_candidates(
                            arm_top, limit=READ_TOP_N
                        ),
                        "retrieval_seconds": elapsed,
                        "seconds_excluding_index": elapsed,
                    }
                )
    finally:
        database.close()

    strategy = retrieval_strategy_metadata(
        window_words=window_words,
        overlap_words=overlap_words,
        batch_size=batch_size,
        rrf_k=rrf_k,
        top_k=top_k,
        read_top_n=READ_TOP_N,
        bge_m3_info=dense_index.model_info,
    )

    arm_files: dict[str, dict[str, str]] = {}
    for arm_name, query_rows in arm_queries.items():
        index_record = {
            "type": "index",
            "manifest_sha256": computed_manifest_sha,
            "arm": arm_name,
            "experiment_scope": ARM_LABELS[arm_name]["experiment_scope"],
            "arm_label": ARM_LABELS[arm_name]["label"],
            "documents": index_stats,
            "top_k": top_k,
            "answer_mode": "auto",
            "retrieve_only": True,
            "indexed_page_count": len(fixed_pages),
            "dense_segment_count": len(dense_index.segments),
            "dense_page_embed_seconds": dense_index.embed_seconds,
            "dense_query_embed_seconds": query_embed_seconds,
            "strategy": strategy[arm_name],
        }
        filename = f"{arm_name}.responses.jsonl"
        digest = _write_jsonl(run_dir / filename, [index_record, *query_rows])
        arm_files[arm_name] = {"file": filename, "sha256": digest}

    run_meta: dict[str, Any] = {
        "experiment": "E7_retrieval_comparison",
        "suite": suite,
        "git": git_info,
        "dataset_identity": {
            "suite": suite,
            "manifest_file": resolved_manifest.name,
            "manifest_sha256": computed_manifest_sha,
            "expected_total_pages": manifest.get("expected_total_pages"),
            "document_ids": [doc["id"] for doc in manifest["documents"]],
        },
        "runner_sha256": {
            "e7_experiment.py": sha256(Path(__file__).resolve()),
            "bge_m3_retrieval.py": sha256(Path(bge_m3_module.__file__).resolve()),
        },
        "case_ids": [case["id"] for case in questions],
        "is_full_suite": len(questions) == len(manifest["questions"]),
        "top_k": top_k,
        "read_top_n": READ_TOP_N,
        "answer_mode": "auto",
        "retrieve_only": True,
        "bundle_format": "standalone_multi_arm_e7_not_check_evidence_bundle",
        "models": {"embedding": dense_index.model_info},
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pymupdf": version("PyMuPDF"),
            "sqlite": sqlite3.sqlite_version,
        },
        "manifest_sha256": computed_manifest_sha,
        "input_sha256": input_hashes,
        "indexed_page_count": len(fixed_pages),
        "dense_segment_count": len(dense_index.segments),
        "timings": {
            "sum_document_index_seconds": round(
                sum(doc["index_seconds"] for doc in index_stats), 6
            ),
            "dense_page_embed_seconds": dense_index.embed_seconds,
            "dense_query_embed_seconds": query_embed_seconds,
            "mean_query_ranking_seconds": {
                arm_name: round(
                    sum(row["retrieval_seconds"] for row in query_rows) / len(query_rows), 6
                )
                for arm_name, query_rows in arm_queries.items()
            },
        },
        "failures": {
            arm_name: [
                row["case_id"] for row in query_rows if row["status"] != "retrieved"
            ]
            for arm_name, query_rows in arm_queries.items()
        },
        "strategy": strategy,
        "arm_outputs": arm_files,
    }

    # Strictly offline retrieval scoring pass after all runtime outputs are written.
    if score_questions_path is not None:
        ref_questions = json.loads(score_questions_path.read_bytes())
        validate_offline_reference(manifest, ref_questions, index_stats)
        comparison = {
            "manifest_sha256": computed_manifest_sha,
            "reference_sha256": sha256(score_questions_path),
            "qa_accuracy": "separate_not_measured_here",
            "arms": {},
        }
        for arm_name, query_rows in arm_queries.items():
            comparison["arms"][arm_name] = {
                **ARM_LABELS[arm_name],
                "responses_sha256": arm_files[arm_name]["sha256"],
                "metrics": retrieval_metrics(ref_questions, query_rows),
            }
        metrics_path = run_dir / "retrieval-comparison.json"
        metrics_path.write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        run_meta["offline_retrieval_comparison"] = {
            "file": metrics_path.name,
            "sha256": sha256(metrics_path),
        }

    (run_dir / "run.json").write_text(
        json.dumps(run_meta, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"E7 run folder: {run_dir}", flush=True)
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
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
    parser.add_argument("--case", action="append", help="Optional question ID filter.")
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=DEFAULT_TOP_K)
    parser.add_argument("--window-words", type=int, default=DEFAULT_WINDOW_WORDS)
    parser.add_argument("--overlap-words", type=int, default=DEFAULT_OVERLAP_WORDS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--rrf-k", type=int, default=RRF_K)
    parser.add_argument("--expected-bge-m3-id", default=EXPECTED_BGE_M3_ID_PREFIX)
    parser.add_argument(
        "--commit",
        help="Optional 40-character commit SHA; enforces clean checkout at that exact commit.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--compute-retrieval-metrics",
        action="store_true",
        help="Run offline retrieval metrics after saving rankings (uses reference questions JSON).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DATA_DIR / "questions.json",
        help="Reference questions JSON for offline retrieval metrics only.",
    )
    args = parser.parse_args()
    if args.case and args.compute_retrieval_metrics:
        parser.error(
            "--compute-retrieval-metrics cannot be combined with --case; "
            "run the full suite to compute offline retrieval metrics."
        )

    run_e7_retrieval(
        input_dir=args.input_dir,
        suite=args.suite,
        manifest_path=args.manifest,
        manifest_sha256=args.manifest_sha256,
        cases=args.case,
        top_k=args.top_k,
        window_words=args.window_words,
        overlap_words=args.overlap_words,
        batch_size=args.batch_size,
        rrf_k=args.rrf_k,
        expected_bge_m3_id=args.expected_bge_m3_id,
        require_commit=args.commit,
        output_dir=args.output_dir,
        score_questions_path=args.questions if args.compute_retrieval_metrics else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
