"""Phase 5.6 baseline equivalence checker: legacy replay vs all-off coordinator control.

Implements the deterministic equivalence checks defined in Phase 5.2 Design Section 6:
- Distinguishes historical E0 (frozen at 6f98361), legacy-path replay, and
  all-off coordinator control (execution_path='coordinator', E1-E7 disabled).
- Compares actual extraction fingerprints captured by each path (never re-indexing
  coordinator pages through the legacy extractor).
- Explicitly records replay source (``recorded_replies`` vs
  ``canned_synthetic_fixtures``) and requires complete case coverage when
  recorded replies are supplied.
- Tracks ``deterministic_parity``, ``full_suite_complete``, and
  ``phase5_6_pass`` separately so matching partial/blocked runs cannot pass Phase 5.6.
- Emits sanitized aggregate reports only (no PDF text, questions, or scoring keys).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path
from time import perf_counter
from typing import Any

import src.retrieval.page_retrieval as pr
from src.core.config import OCR_SHA256, RESULTS_DIR, SUITES, SUITES_DIR
from src.core.experiment_config import ExperimentConfig
from src.evaluation.coordinator import CoordinatorDependencies, run_experiment
from src.evaluation.external import load_external
from src.retrieval.bge_m3_retrieval import canonical_page_id

HISTORICAL_E0_COMMIT = "6f9836108c5da5d0377d557ae691f83956d62b50"


def _sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_manifest(
    suite: str,
    manifest_path: Path | None,
    manifest_sha256: str | None,
) -> tuple[Path, str, dict[str, Any]]:
    if suite == "external":
        if manifest_path is None or not manifest_sha256:
            raise ValueError("External suite requires --manifest and --manifest-sha256.")
        raw, data = load_external(manifest_path.resolve(), manifest_sha256)
        return manifest_path.resolve(), hashlib.sha256(raw).hexdigest(), data
    resolved = (SUITES_DIR / SUITES[suite]).resolve()
    raw = resolved.read_bytes()
    return resolved, hashlib.sha256(raw).hexdigest(), json.loads(raw)


def load_recorded_replies_jsonl(path: Path) -> dict[str, Any]:
    """Load private recorded ``raw_response`` entries keyed by ``case_id`` from JSONL."""
    replies: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") != "query":
            continue
        cid = rec.get("case_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError("Recorded query record missing valid case_id.")
        if cid in replies:
            raise ValueError(f"Duplicate case_id {cid!r} in recorded replies.")
        if "raw_response" not in rec or rec["raw_response"] is None:
            raise ValueError(f"Recorded query {cid!r} missing raw_response.")
        replies[cid] = rec["raw_response"]
    return replies


def _default_saved_reply(case_id: str) -> dict[str, Any]:
    return {
        "message": {
            "content": json.dumps(
                {"answer": f"Deterministic replay answer for {case_id}.", "evidence_ids": ["E1"]}
            )
        }
    }


def _run_legacy_replay(
    manifest: dict[str, Any],
    input_dir: Path,
    *,
    reader_mode: str,
    saved_replies: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run unchanged page_retrieval.py pipeline with saved-response replay."""
    resolved_input = input_dir.resolve()
    documents = {doc["id"]: resolved_input / doc["file"] for doc in manifest["documents"]}
    timings: dict[str, float] = {}
    t_wall = perf_counter()

    db = sqlite3.connect(":memory:")
    original_post_chat = pr.post_chat
    try:
        t0 = perf_counter()
        stats = pr.index_pdfs(db, manifest["documents"], resolved_input)
        pr.validate_page_total(manifest, stats)
        timings["extraction_seconds"] = round(perf_counter() - t0, 6)

        rows = db.execute(
            "SELECT source, page, route, body FROM pages ORDER BY source, page"
        ).fetchall()
        pages = [
            {
                "page_id": canonical_page_id(source, page),
                "route": route,
                "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            }
            for source, page, route, body in rows
        ]

        queries_out: dict[str, dict[str, Any]] = {}
        invocation_order: list[str] = []
        completed_ids: list[str] = []
        blocked_id: str | None = None
        retrieval_total = 0.0
        reader_total = 0.0

        current_case_id: list[str] = [""]
        captured_payloads: dict[str, list[dict[str, Any]]] = {}

        def _replay_post_chat(payload: dict[str, Any]) -> dict[str, Any]:
            cid = current_case_id[0]
            invocation_order.append(cid)
            captured_payloads.setdefault(cid, []).append(payload)
            reply = saved_replies.get(cid, _default_saved_reply(cid))
            if isinstance(reply, BaseException):
                raise reply
            return reply

        pr.post_chat = _replay_post_chat

        for case in manifest["questions"]:
            cid = case["id"]
            current_case_id[0] = cid
            t_r = perf_counter()
            ranked = pr.rank(db, case["question"], top_k=5)
            retrieval_total += perf_counter() - t_r
            selected = ranked[:3]

            t_rd = perf_counter()
            if not selected:
                res = {"status": "NOT_COVERED", "answer": "NOT_COVERED", "citations": []}
            elif reader_mode == "text":
                res = pr.ask_text_pages(case["question"], selected)
            elif reader_mode == "image":
                res = pr.ask_image_pages(case["question"], selected, documents, num_ctx=16384)
            else:
                raise ValueError(f"Unsupported reader_mode: {reader_mode!r}")
            reader_total += perf_counter() - t_rd

            is_blocked = res.get("status") == "blocked"
            payloads = captured_payloads.get(cid, [])
            req_hashes = [_sha256_json(p) for p in payloads]

            queries_out[cid] = {
                "ranks": [
                    {"page_id": canonical_page_id(c["source"], int(c["page"])), "score": float(c["score"])}
                    for c in ranked
                ],
                "evidence_map": {
                    f"E{i}": canonical_page_id(c["source"], int(c["page"]))
                    for i, c in enumerate(selected, start=1)
                },
                "request_payload_sha256": req_hashes,
                "execution_status": "blocked" if is_blocked else "ok",
                "answer_status": None if is_blocked else res.get("status"),
                "answer": None if is_blocked else res.get("answer"),
                "citations": list(res.get("citations") or []),
            }
            if is_blocked:
                blocked_id = cid
                break
            completed_ids.append(cid)

        timings["retrieval_seconds"] = round(retrieval_total, 6)
        timings["reader_seconds"] = round(reader_total, 6)
        timings["total_wall_seconds"] = round(perf_counter() - t_wall, 6)
    finally:
        pr.post_chat = original_post_chat
        db.close()

    return (
        {
            "pages": pages,
            "queries": queries_out,
            "invocation_order": invocation_order,
            "completed_case_ids": completed_ids,
            "blocked_case_id": blocked_id,
        },
        timings,
    )


def _run_coordinator_control_replay(
    *,
    suite: str,
    input_dir: Path,
    manifest_path: Path | None,
    manifest_sha256: str | None,
    reader_mode: str,
    saved_replies: dict[str, Any],
    expected_ocr_sha256: str,
    require_clean_git: bool,
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run all-off coordinator control and read extraction fingerprints from its own run."""
    config = ExperimentConfig(
        execution_path="coordinator",
        run_kind="diagnostic",
        reader=reader_mode,
    )
    original_post_chat = pr.post_chat
    invocation_order: list[str] = []
    captured_payloads: dict[str, list[dict[str, Any]]] = {}
    current_case_id: list[str] = [""]

    def _replay_post_chat(payload: dict[str, Any]) -> dict[str, Any]:
        cid = current_case_id[0]
        invocation_order.append(cid)
        captured_payloads.setdefault(cid, []).append(payload)
        reply = saved_replies.get(cid, _default_saved_reply(cid))
        if isinstance(reply, BaseException):
            raise reply
        return reply

    question_to_id: dict[str, str] = {}
    _, _, manifest = _load_manifest(suite, manifest_path, manifest_sha256)
    for q in manifest["questions"]:
        question_to_id[q["question"]] = q["id"]

    def _tracked_text_reader(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        current_case_id[0] = question_to_id[question]
        return pr.ask_text_pages(question, candidates)

    def _tracked_image_reader(
        question: str,
        candidates: list[dict[str, Any]],
        documents: dict[str, Path],
        *,
        num_ctx: int = 16384,
    ) -> dict[str, Any]:
        current_case_id[0] = question_to_id[question]
        return pr.ask_image_pages(question, candidates, documents, num_ctx=num_ctx)

    t_wall = perf_counter()
    try:
        pr.post_chat = _replay_post_chat
        outcome = run_experiment(
            config=config,
            suite=suite,
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            output_root=output_root,
            deps=CoordinatorDependencies(
                text_reader=_tracked_text_reader,
                image_reader=_tracked_image_reader,
                expected_ocr_sha256=expected_ocr_sha256,
                require_clean_git=require_clean_git,
            ),
        )
    finally:
        pr.post_chat = original_post_chat

    total_wall = round(perf_counter() - t_wall, 6)
    run_dir = Path(outcome["run_dir"])
    lines = (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    index_rec = next(r for r in records if r["type"] == "index")
    query_recs = [r for r in records if r["type"] == "query"]

    # Read actual Stage 1 extraction fingerprints emitted by the coordinator run itself.
    pages = list(index_rec["page_fingerprints"])

    queries_out: dict[str, dict[str, Any]] = {}
    retrieval_total = 0.0
    reader_total = 0.0
    for rec in query_recs:
        cid = rec["case_id"]
        retrieval_total += float(rec["stage_timings"].get("retrieve", 0.0))
        reader_total += float(rec["stage_timings"].get("read", 0.0))
        payloads = captured_payloads.get(cid, [])
        queries_out[cid] = {
            "ranks": [
                {"page_id": r["canonical_page_id"], "score": float(r["score"])}
                for r in rec["ranks"]
            ],
            "evidence_map": dict(rec["evidence_set"]["id_map"]),
            "request_payload_sha256": [_sha256_json(p) for p in payloads],
            "execution_status": rec["execution_status"],
            "answer_status": rec["answer_status"],
            "answer": rec["final_answer"],
            "citations": list(rec["final_citations"]),
        }

    timings = {
        "extraction_seconds": float(index_rec.get("extraction_seconds", 0.0)),
        "retrieval_seconds": round(retrieval_total, 6),
        "reader_seconds": round(reader_total, 6),
        "total_wall_seconds": total_wall,
    }
    return (
        {
            "pages": pages,
            "queries": queries_out,
            "invocation_order": invocation_order,
            "completed_case_ids": list(outcome["completed_case_ids"]),
            "blocked_case_id": outcome["blocked_case_id"],
        },
        timings,
    )


def compare_deterministic_records(
    legacy: dict[str, Any],
    coordinator: dict[str, Any],
) -> dict[str, Any]:
    """Compare deterministic fields between legacy replay and coordinator control."""
    mismatches: list[str] = []

    extracted_equal = legacy["pages"] == coordinator["pages"]
    if not extracted_equal:
        mismatches.append("extracted_pages_mismatch")

    zero_extra_calls = legacy["invocation_order"] == coordinator["invocation_order"]
    if not zero_extra_calls:
        mismatches.append(
            f"invocation_order_mismatch: legacy={legacy['invocation_order']} "
            f"coordinator={coordinator['invocation_order']}"
        )

    legacy_q = legacy["queries"]
    coord_q = coordinator["queries"]
    if set(legacy_q) != set(coord_q):
        mismatches.append(
            f"case_id_set_mismatch: legacy={sorted(legacy_q)} coordinator={sorted(coord_q)}"
        )

    ranks_equal = True
    selection_equal = True
    requests_equal = True
    parsing_equal = True

    for cid in sorted(set(legacy_q) & set(coord_q)):
        lq = legacy_q[cid]
        cq = coord_q[cid]
        if lq["ranks"] != cq["ranks"]:
            ranks_equal = False
            mismatches.append(f"{cid}:ranks_mismatch")
        if lq["evidence_map"] != cq["evidence_map"]:
            selection_equal = False
            mismatches.append(f"{cid}:evidence_map_mismatch")
        req_key = "request_payload_sha256" if "request_payload_sha256" in lq else "request_payload"
        if lq.get(req_key) != cq.get(req_key):
            requests_equal = False
            mismatches.append(f"{cid}:request_payload_mismatch")
        for field in ("execution_status", "answer_status", "answer", "citations"):
            if lq.get(field) != cq.get(field):
                parsing_equal = False
                mismatches.append(f"{cid}:{field}_mismatch")

    return {
        "deterministic_parity": not mismatches,
        "mismatches": mismatches,
        "checks": {
            "extracted_pages_equal": extracted_equal,
            "ranks_and_scores_equal": ranks_equal,
            "evidence_selection_equal": selection_equal,
            "requests_equal": requests_equal,
            "parsing_and_refusal_equal": parsing_equal,
            "zero_extra_calls": zero_extra_calls,
        },
    }


def run_equivalence_check(
    *,
    suite: str,
    input_dir: Path,
    manifest_path: Path | None = None,
    manifest_sha256: str | None = None,
    reader_mode: str = "text",
    saved_replies: dict[str, Any] | None = None,
    expected_ocr_sha256: str = OCR_SHA256,
    require_clean_git: bool = False,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Run legacy replay and all-off coordinator control and return sanitized equivalence report."""
    _, verified_manifest_sha, manifest = _load_manifest(suite, manifest_path, manifest_sha256)
    expected_case_ids = [q["id"] for q in manifest["questions"]]

    if saved_replies is not None:
        missing = [cid for cid in expected_case_ids if cid not in saved_replies]
        if missing:
            raise ValueError(
                f"Recorded replies must cover every manifest case; missing {missing}."
            )
        reply_source = "recorded_replies"
        replies = saved_replies
    else:
        reply_source = "canned_synthetic_fixtures"
        replies = {}

    out_dir = output_root or (RESULTS_DIR / "_equivalence")

    legacy_rec, legacy_timings = _run_legacy_replay(
        manifest,
        input_dir,
        reader_mode=reader_mode,
        saved_replies=replies,
    )
    coord_rec, coord_timings = _run_coordinator_control_replay(
        suite=suite,
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        reader_mode=reader_mode,
        saved_replies=replies,
        expected_ocr_sha256=expected_ocr_sha256,
        require_clean_git=require_clean_git,
        output_root=out_dir,
    )
    comparison = compare_deterministic_records(legacy_rec, coord_rec)
    full_suite_complete = (
        legacy_rec["completed_case_ids"] == expected_case_ids
        and coord_rec["completed_case_ids"] == expected_case_ids
        and legacy_rec["blocked_case_id"] is None
        and coord_rec["blocked_case_id"] is None
    )
    phase5_6_pass = bool(comparison["deterministic_parity"] and full_suite_complete)

    return {
        "historical_e0_reference_commit": HISTORICAL_E0_COMMIT,
        "suite": suite,
        "manifest_sha256": verified_manifest_sha,
        "reader_mode": reader_mode,
        "reply_source": reply_source,
        "page_count": len(legacy_rec["pages"]),
        "query_count": len(expected_case_ids),
        "completed_case_ids_legacy": legacy_rec["completed_case_ids"],
        "completed_case_ids_coordinator": coord_rec["completed_case_ids"],
        "blocked_case_id_legacy": legacy_rec["blocked_case_id"],
        "blocked_case_id_coordinator": coord_rec["blocked_case_id"],
        "full_suite_complete": full_suite_complete,
        "phase5_6_pass": phase5_6_pass,
        **comparison,
        "timing_overhead": {
            "legacy_extraction_seconds": legacy_timings["extraction_seconds"],
            "coordinator_extraction_seconds": coord_timings["extraction_seconds"],
            "legacy_retrieval_seconds": legacy_timings["retrieval_seconds"],
            "coordinator_retrieval_seconds": coord_timings["retrieval_seconds"],
            "legacy_reader_seconds": legacy_timings["reader_seconds"],
            "coordinator_reader_seconds": coord_timings["reader_seconds"],
            "legacy_total_seconds": legacy_timings["total_wall_seconds"],
            "coordinator_total_seconds": coord_timings["total_wall_seconds"],
            "coordinator_wall_delta_seconds": round(
                coord_timings["total_wall_seconds"] - legacy_timings["total_wall_seconds"], 6
            ),
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Phase 5.6 deterministic equivalence verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=(*SUITES, "external"), required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--reader-mode", choices=("text", "image"), default="text")
    parser.add_argument(
        "--recorded-replies-jsonl",
        type=Path,
        help="Optional private JSONL of recorded query replies (must cover all manifest cases).",
    )
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)

    saved_replies = (
        load_recorded_replies_jsonl(args.recorded_replies_jsonl)
        if args.recorded_replies_jsonl is not None
        else None
    )
    report = run_equivalence_check(
        suite=args.suite,
        input_dir=args.input_dir,
        manifest_path=args.manifest,
        manifest_sha256=args.manifest_sha256,
        reader_mode=args.reader_mode,
        saved_replies=saved_replies,
        output_root=args.output_root,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["phase5_6_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
