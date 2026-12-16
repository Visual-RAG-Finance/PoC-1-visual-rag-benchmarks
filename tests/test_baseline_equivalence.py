"""Phase 5.6 CPU-only tests for legacy-replay vs coordinator-control equivalence."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.evaluation.baseline_equivalence import (
    compare_deterministic_records,
    load_recorded_replies_jsonl,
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


def test_text_and_image_equivalence_pass_with_recorded_replies_including_refusal(tmp_path):
    """Legacy replay and all-off coordinator control match deterministically on text and image."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _make_pack(tmp_path)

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
        assert report["deterministic_parity"] is True, report["mismatches"]
        assert report["full_suite_complete"] is True
        assert report["phase5_6_pass"] is True
        assert report["reply_source"] == "recorded_replies"
        assert report["mismatches"] == []
        assert report["checks"]["extracted_pages_equal"] is True
        assert report["checks"]["ranks_and_scores_equal"] is True
        assert report["checks"]["evidence_selection_equal"] is True
        assert report["checks"]["requests_equal"] is True
        assert report["checks"]["parsing_and_refusal_equal"] is True
        assert report["checks"]["zero_extra_calls"] is True


def test_canned_fixture_replay_records_reply_source_and_rejects_incomplete_recorded_replies(tmp_path):
    """Finding 2 regression: record reply_source and reject missing case IDs in recorded replies."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _make_pack(tmp_path)

    # No saved_replies -> canned synthetic fixtures explicitly labelled.
    canned_report = run_equivalence_check(
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        reader_mode="text",
        saved_replies=None,
        expected_ocr_sha256=ocr_sha,
        require_clean_git=False,
        output_root=tmp_path / "out_canned",
    )
    assert canned_report["reply_source"] == "canned_synthetic_fixtures"
    assert canned_report["phase5_6_pass"] is True

    # Incomplete recorded replies (missing Q03) must fail explicitly before execution.
    incomplete = {
        "Q01": {"message": {"content": json.dumps({"answer": "$120 million", "evidence_ids": ["E1"]})}},
        "Q02": {"message": {"content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": []})}},
    }
    with pytest.raises(ValueError, match="missing.*Q03"):
        run_equivalence_check(
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            reader_mode="text",
            saved_replies=incomplete,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
            output_root=tmp_path / "out_incomplete",
        )

    # JSONL loader parses recorded replies and rejects missing cases.
    rec_jsonl = tmp_path / "recorded.jsonl"
    rec_jsonl.write_text(
        json.dumps({"type": "index"}) + "\n"
        + json.dumps({"type": "query", "case_id": "Q01", "raw_response": incomplete["Q01"]}) + "\n",
        encoding="utf-8",
    )
    loaded = load_recorded_replies_jsonl(rec_jsonl)
    assert list(loaded) == ["Q01"]


def test_changed_coordinator_page_body_fails_equivalence_even_when_ranks_match(tmp_path, monkeypatch):
    """Finding 1 regression: real coordinator extraction fingerprints must detect a changed body."""
    import src.evaluation.coordinator as coord_mod
    from src.evaluation.coordinator_adapters import extract_pages_baseline
    from src.evaluation.coordinator_types import PageEvidence

    input_dir, manifest_path, manifest_sha, ocr_sha = _make_pack(tmp_path)

    def altered_coordinator_extract(database, manifest, root):
        pages, stats = extract_pages_baseline(database, manifest, root)
        # Mutate body_sha256 of the last (unranked/appendix) page so ranks stay identical!
        mutated = list(pages)
        last = mutated[-1]
        altered_body = last.body + " [ALTERED]"
        mutated[-1] = PageEvidence(
            canonical_page_id=last.canonical_page_id,
            source=last.source,
            page=last.page,
            extraction_method=last.extraction_method,
            extraction_version=last.extraction_version,
            route_hint=last.route_hint,
            body=altered_body,
            body_sha256=hashlib.sha256(altered_body.encode("utf-8")).hexdigest(),
            pdf_sha256=last.pdf_sha256,
            usable_text=last.usable_text,
            extraction_limitation=last.extraction_limitation,
        )
        return mutated, stats

    monkeypatch.setattr(coord_mod, "extract_pages_baseline", altered_coordinator_extract)

    report = run_equivalence_check(
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        reader_mode="text",
        expected_ocr_sha256=ocr_sha,
        require_clean_git=False,
        output_root=tmp_path / "out_mutated",
    )
    assert report["checks"]["ranks_and_scores_equal"] is True
    assert report["checks"]["extracted_pages_equal"] is False
    assert report["deterministic_parity"] is False
    assert report["phase5_6_pass"] is False
    assert "extracted_pages_mismatch" in report["mismatches"]


def test_matching_blocked_partial_runs_have_parity_but_cannot_pass_phase5_6(tmp_path):
    """Finding 3 regression: matching partial/blocked runs keep parity=True but phase5_6_pass=False."""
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
    assert report["deterministic_parity"] is True, report["mismatches"]
    assert report["full_suite_complete"] is False
    assert report["phase5_6_pass"] is False
    assert report["completed_case_ids_legacy"] == ["Q01"]
    assert report["completed_case_ids_coordinator"] == ["Q01"]
    assert report["blocked_case_id_legacy"] == "Q02"
    assert report["blocked_case_id_coordinator"] == "Q02"


def test_compare_deterministic_records_detects_rank_prompt_or_parse_mismatch():
    """Never normalize away a semantic difference: mismatches must block parity."""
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
    assert result["deterministic_parity"] is False
    assert any("request_payload" in m for m in result["mismatches"])


def test_baseline_equivalence_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "src.evaluation.baseline_equivalence", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
