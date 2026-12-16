"""Phase 5.6 CPU-only tests for legacy-replay vs coordinator-control equivalence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pymupdf

from src.evaluation.baseline_equivalence import (
    compare_deterministic_records,
    run_equivalence_check,
)


def _make_pdf(path: Path, pages_text: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page(width=612, height=792)
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_pack(tmp_path: Path) -> tuple[Path, Path, str, str]:
    input_dir = tmp_path / "pack"
    tessdata_dir = input_dir / "tessdata"
    tessdata_dir.mkdir(parents=True, exist_ok=True)
    ocr_bytes = b"equiv-mock-ocr"
    (tessdata_dir / "eng.traineddata").write_bytes(ocr_bytes)
    ocr_sha = hashlib.sha256(ocr_bytes).hexdigest()

    pages_by_doc = {
        "doc_alpha": [
            "Alpha Corp Consolidated Revenue 2024: $120 million in North America.",
            "Alpha Corp Balance Sheet Total Assets 2024: $500 million.",
            "Alpha Corp Cash Flow Operating Activities 2024: $45 million.",
        ],
        "doc_beta": [
            "Beta Corp Annual Report Revenue 2024: $250 million.",
            "Beta Corp Appendix Supplemental Notes and Disclosures.",
            "Beta Corp Risk Factors and Governance Overview.",
        ],
    }
    documents = []
    total_pages = 0
    for doc_id, texts in pages_by_doc.items():
        rel = f"pdfs/{doc_id}.pdf"
        digest = _make_pdf(input_dir / rel, texts)
        documents.append(
            {
                "id": doc_id,
                "issuer": doc_id.split("_")[1].title(),
                "file": rel,
                "sha256": digest,
            }
        )
        total_pages += len(texts)

    questions = [
        {"id": "Q01", "question": "What was Alpha Corp's revenue in 2024?"},
        {"id": "Q02", "question": "What was Tesla's revenue in 2024?"},
        {"id": "Q03", "question": "What was Beta Corp's revenue in 2024?"},
    ]
    manifest = {
        "expected_total_pages": total_pages,
        "documents": documents,
        "questions": questions,
    }
    manifest_path = input_dir / "manifest.json"
    raw = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_path.write_bytes(raw)
    return input_dir, manifest_path, hashlib.sha256(raw).hexdigest(), ocr_sha


def test_text_and_image_equivalence_pass_with_saved_response_replay_including_refusal(tmp_path):
    """Legacy replay and all-off coordinator control must match deterministically on text and image."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _make_pack(tmp_path)

    # Saved-response replay covers normal answer (Q01, Q03) and exact NOT_COVERED refusal (Q02).
    saved_replies = {
        "Q01": {"message": {"content": json.dumps({"answer": "$120 million", "evidence_ids": ["E1"]})}},
        "Q02": {"message": {"content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": []})}},
        "Q03": {"message": {"content": json.dumps({"answer": "$250 million", "evidence_ids": ["E1"]})}},
    }

    for mode in ("text", "image"):
        report = run_equivalence_check(
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            reader_mode=mode,
            saved_replies=saved_replies,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
            output_root=tmp_path / f"out_{mode}",
        )
        assert report["deterministic_equivalent"] is True, report["mismatches"]
        assert report["mismatches"] == []
        assert report["checks"]["extracted_pages_equal"] is True
        assert report["checks"]["ranks_and_scores_equal"] is True
        assert report["checks"]["evidence_selection_equal"] is True
        assert report["checks"]["requests_equal"] is True
        assert report["checks"]["parsing_and_refusal_equal"] is True
        assert report["checks"]["zero_extra_calls"] is True
        assert report["timing_overhead"]["legacy_total_seconds"] >= 0.0
        assert report["timing_overhead"]["coordinator_total_seconds"] >= 0.0


def test_blocked_error_equivalence_matches_between_legacy_and_coordinator(tmp_path):
    """Transport failure on Q02 must block identically in both legacy replay and coordinator control."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _make_pack(tmp_path)
    saved_replies: dict[str, Any] = {
        "Q01": {"message": {"content": json.dumps({"answer": "$120 million", "evidence_ids": ["E1"]})}},
        "Q02": OSError("Simulated Ollama timeout"),
        "Q03": {"message": {"content": json.dumps({"answer": "$250 million", "evidence_ids": ["E1"]})}},
    }

    report = run_equivalence_check(
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        reader_mode="text",
        saved_replies=saved_replies,
        expected_ocr_sha256=ocr_sha,
        require_clean_git=False,
        output_root=tmp_path / "out_blocked",
    )
    assert report["deterministic_equivalent"] is True, report["mismatches"]
    assert report["completed_case_ids_legacy"] == ["Q01"]
    assert report["completed_case_ids_coordinator"] == ["Q01"]
    assert report["blocked_case_id_legacy"] == "Q02"
    assert report["blocked_case_id_coordinator"] == "Q02"


def test_compare_deterministic_records_detects_rank_prompt_or_parse_mismatch():
    """Never normalize away a semantic difference: mismatches must block equivalence."""
    legacy = {
        "pages": [{"page_id": "a::p1", "route": "text", "body_sha256": "h1"}],
        "queries": {
            "Q01": {
                "ranks": [{"page_id": "a::p1", "score": -1.5}],
                "evidence_map": {"E1": "a::p1"},
                "request_payload": {"model": "qwen3:4b", "prompt": "P1", "options": {"num_ctx": 8192}},
                "answer_status": "answered",
                "answer": "$120M",
                "citations": [{"source": "a", "page": 1}],
                "execution_status": "ok",
            }
        },
        "invocation_order": ["Q01"],
    }
    mutated = json.loads(json.dumps(legacy))
    mutated["queries"]["Q01"]["request_payload"]["prompt"] = "P1 CHANGED"

    result = compare_deterministic_records(legacy, mutated)
    assert result["deterministic_equivalent"] is False
    assert any("request_payload" in m for m in result["mismatches"])


def test_baseline_equivalence_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "src.evaluation.baseline_equivalence", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
