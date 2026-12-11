"""Run a dynamic, multi-PDF dual-route financial visual RAG benchmark."""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.config import (
    DOCLING_MODELS_DIR,
    PDFS_DIR,
    QUESTIONS_PATH,
    RESULTS_DIR,
    TESSDATA_DIR,
)
from src.core.telemetry import HardwareTracker
from src.evaluation.metrics import (
    compute_avg_latency,
    compute_refusal_metrics,
    compute_retrieval_metrics,
    render_report_md,
)
from src.indexing.extractors import DoclingPageExtractor
from src.indexing.pdf_index import build_index, load_index_meta
from src.qa.text_qa import answer_text_question
from src.qa.visual_qa import ask_vlm_model
from src.retrieval.evidence import prepare_text_evidence, prepare_visual_crops
from src.retrieval.fts_retriever import check_out_of_scope, retrieve_top_k
from src.retrieval.router import choose_route


def _prepare_index(args: argparse.Namespace, index_path: Path) -> dict[str, Any]:
    """Build a fresh SQLite FTS5 index or reuse an existing one."""
    if not args.reuse_index:
        return build_index(args.pdfs_dir, args.tessdata_dir, index_path)
    src_idx = args.reuse_index.resolve()
    if not src_idx.is_file():
        raise FileNotFoundError(f"Index not found: {src_idx}")
    if src_idx != index_path.resolve():
        index_path.write_bytes(src_idx.read_bytes())
    return load_index_meta(index_path)


def run_benchmark(args: argparse.Namespace) -> Path:
    """Execute the multi-PDF dual-route benchmark and write artifacts."""
    questions = json.loads(args.questions.read_bytes())
    if args.question:
        questions = [q for q in questions if q["id"] == args.question]
        if not questions:
            raise ValueError(f"Unknown question ID: {args.question}")

    started = datetime.now(UTC)
    run_dir = args.output_dir or (RESULTS_DIR / f"{started:%Y%m%dT%H%M%SZ}-capstone-450p")
    run_dir.mkdir(parents=True, exist_ok=True)
    index_path = run_dir / "index.sqlite"

    hw = HardwareTracker()
    index_meta = _prepare_index(args, index_path)
    hw.sample()

    docling = (
        DoclingPageExtractor(
            cache_dir=run_dir / "docling_cache",
            enabled=True,
            artifacts_path=args.docling_artifacts_path,
        )
        if (args.use_docling and not args.retrieve_only)
        else None
    )

    records: list[dict[str, Any]] = []
    total_docling_seconds = 0.0
    total_crop_bytes = 0
    text_tasks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    visual_tasks: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    with sqlite3.connect(index_path) as database:
        for q in questions:
            ret_start = perf_counter()
            oos, oos_reason = check_out_of_scope(database, q["question"])
            candidates = retrieve_top_k(database, q["question"], k=5)
            ret_seconds = round(perf_counter() - ret_start, 6)
            chosen_route = choose_route(q["question"], candidates)

            rec: dict[str, Any] = {
                "id": q["id"],
                "category": q["category"],
                "question": q["question"],
                "expected_page_ids": q["expected_page_ids"],
                "expected_answer": q["expected_answer"],
                "out_of_scope_gate": {"blocked": oos, "reason": oos_reason},
                "chosen_route": chosen_route,
                "retrieval_seconds": ret_seconds,
                "candidates": [
                    {k: v for k, v in cand.items() if k not in {"body", "heading", "doc_profile"}}
                    for cand in candidates
                ],
            }
            records.append(rec)

            if args.retrieve_only:
                continue
            if oos or not candidates:
                reason = oos_reason if oos else "no_candidates"
                blocked_res = {"status": "NOT_COVERED", "reason": reason, "latency_s": 0.0}
                rec["text_result"] = dict(blocked_res)
                rec["visual_result"] = dict(blocked_res)
                continue

            text_ev, d_secs = prepare_text_evidence(candidates, args.pdfs_dir, docling)
            total_docling_seconds += d_secs
            text_tasks.append((rec, text_ev))

            crop_max_pages = 1 if chosen_route == "visual" else 2
            crop_ev, crop_bytes = prepare_visual_crops(
                candidates,
                args.pdfs_dir,
                run_dir / "crops",
                q["id"],
                max_pages=crop_max_pages,
            )
            total_crop_bytes += crop_bytes
            visual_tasks.append((rec, crop_ev))
            hw.sample()

    if not args.retrieve_only:
        # Batch Text route calls first, then Visual route calls, to avoid GPU model swaps.
        for idx, (rec, text_ev) in enumerate(text_tasks):
            ka: int | str = 0 if idx == len(text_tasks) - 1 else "2m"
            tag, res = answer_text_question(
                rec["question"],
                text_ev,
                model=args.text_model,
                keep_alive=ka,
                enable_thinking=args.enable_thinking,
            )
            print(f"[{tag} {args.text_model}] {rec['id']} ...", flush=True)
            rec["text_result"] = res
            hw.record_track_vram("text", int(res.get("peak_vram_mb") or 0))

        for idx, (rec, crop_ev) in enumerate(visual_tasks):
            ka = 0 if idx == len(visual_tasks) - 1 else "2m"
            print(f"[VLM  {args.vlm_model}] {rec['id']} ...", flush=True)
            res = ask_vlm_model(rec["question"], crop_ev, model=args.vlm_model, keep_alive=ka)
            rec["visual_result"] = res
            hw.record_track_vram("visual", int(res.get("peak_vram_mb") or 0))

        for rec in records:
            route_key = "visual_result" if rec["chosen_route"] == "visual" else "text_result"
            rec["routed_result"] = rec.get(route_key, {})

    with (run_dir / "responses.jsonl").open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(UTC).isoformat(),
        "retrieve_only": args.retrieve_only,
        "text_model": args.text_model,
        "vlm_model": args.vlm_model,
        "docling_enabled": bool(docling and docling.enabled),
        "docling_seconds": round(total_docling_seconds, 3),
        "crops_disk_bytes": total_crop_bytes,
        "index": index_meta,
        "retrieval": compute_retrieval_metrics(records),
        "refusal": {
            "text": compute_refusal_metrics(records, "text_result"),
            "visual": compute_refusal_metrics(records, "visual_result"),
            "routed": compute_refusal_metrics(records, "routed_result"),
        },
        "latency_avg_s": {
            "retrieval": round(
                sum(r["retrieval_seconds"] for r in records) / max(1, len(records)), 4
            ),
            "text": compute_avg_latency(records, "text_result"),
            "visual": compute_avg_latency(records, "visual_result"),
            "routed": compute_avg_latency(records, "routed_result"),
        },
        "hardware": hw.to_summary_dict(),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "report.md").write_text(
        render_report_md(records, summary), encoding="utf-8"
    )
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdfs-dir", type=Path, default=PDFS_DIR)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--tessdata-dir", type=Path, default=TESSDATA_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reuse-index", type=Path)
    parser.add_argument("--text-model", default="qwen3:4b")
    parser.add_argument("--vlm-model", default="qwen2.5vl:3b")
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Enable qwen3 thinking mode on complex/calculation queries (recommended >=6 GB VRAM)",
    )
    parser.add_argument(
        "--use-docling",
        action="store_true",
        help="Opt-in to Docling TableFormer extraction on digital pages (requires cached weights)",
    )
    parser.add_argument(
        "--docling-artifacts-path",
        type=Path,
        default=DOCLING_MODELS_DIR if DOCLING_MODELS_DIR.is_dir() else None,
        help="Local offline Docling artifacts directory (default: models/docling if present)",
    )
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--question", help="Run only one question ID from the questions file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    run_dir = run_benchmark(parse_args(argv))
    print(f"Capstone benchmark complete: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
