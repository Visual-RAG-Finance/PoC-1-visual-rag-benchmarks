"""CPU-only TDD tests for Phase 5.4 experiment coordinator and E1-E7 adapters."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.core.config import OCR_SHA256
from src.core.experiment_config import ExperimentConfig
from src.evaluation.coordinator import (
    CoordinatorDependencies,
    build_legacy_benchmark_command,
    run_experiment,
)
from src.evaluation.coordinator_adapters import (
    extract_pages_docling,
    observe_e1,
    observe_e6,
    run_e2_calculator,
    select_evidence,
)
from src.evaluation.coordinator_types import EvidenceSet, PageEvidence, RankedPage


def _make_pdf(path: Path, pages_text: list[str]) -> str:
    """Create a real minimal multi-page PDF on disk and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page(width=612, height=792)
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_external_pack(
    tmp_path: Path,
    *,
    pages_by_doc: dict[str, list[str]] | None = None,
    questions: list[dict[str, str]] | None = None,
    leak_scoring_key: bool = False,
) -> tuple[Path, Path, str]:
    """Build a self-contained external runtime pack with verified PDF and OCR hashes."""
    input_dir = tmp_path / "pack"
    pdfs_dir = input_dir / "pdfs"
    tessdata_dir = input_dir / "tessdata"
    tessdata_dir.mkdir(parents=True, exist_ok=True)

    # Create a fake eng.traineddata only when testing hash mismatch; for valid tests we
    # inject expected_ocr_sha256 or match a real digest via CoordinatorDependencies.
    ocr_file = tessdata_dir / "eng.traineddata"
    ocr_file.write_bytes(b"mock-traineddata-bytes")

    if pages_by_doc is None:
        pages_by_doc = {
            "alpha_fy2024": [
                "Alpha Corp Consolidated Income Statement (in USD millions)\n"
                "Revenue 2023: 100\nRevenue 2024: 120\nNet Income 2024: 30",
                "Alpha Corp Balance Sheet (in USD millions)\n"
                "Total Assets 2024: 500\nCash 2024: 80",
                "Alpha Corp Cash Flow Statement (in USD millions)\n"
                "Operating Cash Flow 2024: 45\nCapex 2024: (15)",
                "Alpha Corp Notes\nSegment summary and accounting policies.",
            ],
            "beta_fy2024": [
                "Beta Corp Annual Report (in USD millions)\n"
                "Revenue 2024: 250\nOperating Income 2024: 50",
                "Beta Corp Appendix\nSupplemental schedules and footnotes.",
            ],
        }

    documents = []
    total_pages = 0
    for doc_id, page_texts in pages_by_doc.items():
        rel_file = f"pdfs/{doc_id}.pdf"
        digest = _make_pdf(input_dir / rel_file, page_texts)
        documents.append(
            {
                "id": doc_id,
                "issuer": doc_id.split("_")[0].title(),
                "file": rel_file,
                "sha256": digest,
            }
        )
        total_pages += len(page_texts)

    if questions is None:
        questions = [
            {
                "id": "Q01",
                "question": "What was Alpha Corp's revenue in 2024 and 2023?",
            },
            {
                "id": "Q02",
                "question": "What was Beta Corp's revenue in 2024?",
            },
        ]
    if leak_scoring_key:
        questions = [{**questions[0], "expected_answer": "$120 million"}]

    manifest = {
        "expected_total_pages": total_pages,
        "documents": documents,
        "questions": questions,
    }
    manifest_path = input_dir / "manifest.json"
    raw = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_path.write_bytes(raw)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    return input_dir, manifest_path, manifest_sha


def _mock_ocr_sha(input_dir: Path) -> str:
    return hashlib.sha256((input_dir / "tessdata" / "eng.traineddata").read_bytes()).hexdigest()


def _ok_text_reader(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "qwen3:4b",
        "prompt": f"TEXT PROMPT: {question}",
        "evidence_sha256": {f"E{i}": "abc" for i, _ in enumerate(candidates, start=1)},
        "raw_response": {
            "message": {
                "content": json.dumps(
                    {"answer": "Revenue was $120 million in 2024.", "evidence_ids": ["E1"]}
                )
            }
        },
        "status": "answered",
        "answer": "Revenue was $120 million in 2024.",
        "evidence_ids": ["E1"],
        "citations": [{"source": candidates[0]["source"], "page": candidates[0]["page"]}],
        "request_seconds": 0.01,
    }


def _ok_image_reader(
    question: str,
    candidates: list[dict[str, Any]],
    documents: dict[str, Path],
    *,
    num_ctx: int = 16384,
) -> dict[str, Any]:
    return {
        "model": "qwen2.5vl:3b",
        "prompt": f"IMAGE PROMPT: {question}",
        "evidence_sha256": {f"E{i}": f"img{i}" for i, _ in enumerate(candidates, start=1)},
        "request_options": {"temperature": 0, "num_ctx": num_ctx},
        "raw_response": {
            "message": {
                "content": json.dumps(
                    {"answer": "Revenue was $120 million in 2024.", "evidence_ids": ["E1"]}
                )
            }
        },
        "status": "answered",
        "answer": "Revenue was $120 million in 2024.",
        "evidence_ids": ["E1"],
        "citations": [{"source": candidates[0]["source"], "page": candidates[0]["page"]}],
        "request_seconds": 0.02,
    }


def _ok_crop_reader(
    question: str,
    candidates: list[dict[str, Any]],
    documents: dict[str, Path],
    *,
    num_ctx: int = 16384,
    dpi: int = 160,
    save_images_dir: Path | None = None,
) -> dict[str, Any]:
    return {
        **_ok_image_reader(question, candidates, documents, num_ctx=num_ctx),
        "evidence_kind": "auto_crop",
        "image_dpi": dpi,
        "crop_metadata": [
            {
                "evidence_id": f"E{i}",
                "source": c["source"],
                "page": c["page"],
                "page_size_pts": [612.0, 792.0],
                "page_rotation": 0,
                "mode": "auto_crop",
                "crop_rect_pts": [50.0, 50.0, 500.0, 400.0],
                "image_dpi": dpi,
                "image_sha256": f"crop{i}",
                "fallback_reason": None,
            }
            for i, c in enumerate(candidates, start=1)
        ],
    }


# --- 1. Execution path dispatch: legacy bypass vs coordinator control ---


def test_legacy_execution_path_dispatches_to_legacy_bypass_without_coordinator_stages(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path)
    legacy_calls: list[dict[str, Any]] = []
    reader_called = False

    def fake_legacy_dispatcher(request: dict[str, Any]) -> dict[str, Any]:
        legacy_calls.append(request)
        return {"exit_code": 0, "run_dir": str(tmp_path / "legacy-out")}

    def fail_if_called(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal reader_called
        reader_called = True
        raise AssertionError("Coordinator reader must not run for execution_path='legacy'")

    config = ExperimentConfig()  # execution_path="legacy"
    result = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            legacy_dispatcher=fake_legacy_dispatcher,
            text_reader=fail_if_called,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )

    assert len(legacy_calls) == 1
    assert not reader_called
    assert result["execution_path"] == "legacy"
    assert result["exit_code"] == 0


def test_coordinator_all_off_control_traverses_coordinator_without_legacy_or_e1_to_e7(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path)
    legacy_called = False

    def fail_legacy(_request: dict[str, Any]) -> dict[str, Any]:
        nonlocal legacy_called
        legacy_called = True
        raise AssertionError("Coordinator control must not dispatch to legacy bypass")

    config = ExperimentConfig(execution_path="coordinator", reader="text")
    result = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            legacy_dispatcher=fail_legacy,
            text_reader=_ok_text_reader,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )

    assert not legacy_called
    assert result["exit_code"] == 0
    assert result["execution_path"] == "coordinator"
    assert result["run_kind"] == "formal"
    assert Path(result["run_dir"]).parent == tmp_path / "out" / "formal"

    run_json = json.loads((Path(result["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json["configuration_sha256"] == config.record()["configuration_sha256"]
    assert run_json["completed_case_ids"] == ["Q01", "Q02"]

    lines = (Path(result["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    queries = [r for r in records if r["type"] == "query"]
    assert len(queries) == 2
    for query in queries:
        assert len(query["ranks"]) <= 5
        assert len(query["evidence_set"]["pages"]) <= 3
        assert query["calculation_result"]["calculation_status"] == "disabled"
        assert query["observations"] == []
        assert query["final_answer_source"] == "reader"
        assert query["reader_result"]["e4_exercised"] is False


# --- 2. Stage 0 preflight checks ---


def test_preflight_rejects_leaked_scoring_keys_and_bad_hashes_before_model_calls(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path, leak_scoring_key=True)
    config = ExperimentConfig(execution_path="coordinator", reader="text")

    with pytest.raises(ValueError, match="Invalid runtime fields|scoring"):
        run_experiment(
            config=config,
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            output_root=tmp_path / "out",
            deps=CoordinatorDependencies(
                text_reader=_ok_text_reader,
                expected_ocr_sha256=_mock_ocr_sha(input_dir),
                require_clean_git=False,
            ),
        )

    # Also verify bad OCR hash fails preflight cleanly.
    input_dir2, manifest_path2, manifest_sha2 = _make_external_pack(tmp_path / "pack2")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_experiment(
            config=config,
            suite="external",
            input_dir=input_dir2,
            manifest_path=manifest_path2,
            manifest_sha256=manifest_sha2,
            output_root=tmp_path / "out",
            deps=CoordinatorDependencies(
                text_reader=_ok_text_reader,
                expected_ocr_sha256=OCR_SHA256,  # real hash != mock bytes
                require_clean_git=False,
            ),
        )


def test_e3_preflight_fails_explicitly_when_docling_unavailable_never_reverts(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path)
    config = ExperimentConfig(execution_path="coordinator", reader="text", e3="native_docling")

    def missing_docling(_artifacts_path: Path | None = None) -> tuple[Any, str]:
        raise RuntimeError("Docling is missing. Install docling==2.156.0.")

    with pytest.raises(RuntimeError, match="Docling is missing"):
        run_experiment(
            config=config,
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            output_root=tmp_path / "out",
            deps=CoordinatorDependencies(
                text_reader=_ok_text_reader,
                docling_converter_factory=missing_docling,
                expected_ocr_sha256=_mock_ocr_sha(input_dir),
                require_clean_git=False,
            ),
        )


# --- 3. Stage 1 E3 Option A: cached native Docling + scanned-page limitation ---


def test_e3_option_a_caches_extraction_and_records_unusable_scanned_pages(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        pages_by_doc={"doc1": ["Digital table page", ""]},
        questions=[{"id": "Q01", "question": "What is in the digital table?"}],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    calls: list[tuple[str, int]] = []

    def fake_converter_factory(_artifacts_path: Path | None = None) -> tuple[Any, str]:
        return object(), "2.156.0"

    def fake_docling_extractor(
        pdf_path: Path,
        page_number: int,
        *,
        artifacts_path: Path | None = None,
        converter: Any = None,
        docling_version: str | None = None,
    ) -> dict[str, Any]:
        calls.append((pdf_path.name, page_number))
        text = "| Item | 2024 |\n| --- | --- |\n| Revenue | 120 |" if page_number == 1 else "<!-- image -->"
        return {
            "extractor": "docling_tableformer_accurate",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "seconds": 0.05,
            "docling_version": docling_version or "2.156.0",
            "tableformer_mode": "accurate",
            "device": "cpu",
        }

    cache_dir = tmp_path / "e3_cache"
    first_pages, first_meta = extract_pages_docling(
        manifest["documents"],
        input_dir,
        cache_dir=cache_dir,
        converter_factory=fake_converter_factory,
        page_extractor=fake_docling_extractor,
    )
    assert len(calls) == 2
    assert first_meta["cache_hits"] == 0
    assert first_pages[0].usable_text is True
    assert first_pages[0].extraction_limitation is None
    assert first_pages[1].usable_text is False
    assert first_pages[1].extraction_limitation == "docling_no_ocr_unusable_scanned_page"

    # Second call with same PDF hashes hits cache and does NOT re-invoke Docling.
    second_pages, second_meta = extract_pages_docling(
        manifest["documents"],
        input_dir,
        cache_dir=cache_dir,
        converter_factory=fake_converter_factory,
        page_extractor=fake_docling_extractor,
    )
    assert len(calls) == 2  # unchanged
    assert second_meta["cache_hits"] == 2
    assert [p.body_sha256 for p in second_pages] == [p.body_sha256 for p in first_pages]


# --- 4. Stage 2 E7 dense/hybrid retrieval + bge-m3 unload ---


def test_e7_hybrid_rrf_saves_five_ranks_unloads_bge_m3_before_reader(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path)
    events: list[str] = []

    def fake_verify_bge_m3() -> dict[str, Any]:
        events.append("verify_bge_m3")
        return {"model": "bge-m3:latest", "model_id": "790764642607", "verified": True}

    def fake_embed_texts(texts: list[str], *, unload_after: bool = False) -> list[list[float]]:
        events.append(f"embed:{len(texts)}:unload={unload_after}")
        return [[1.0, 0.0] if "Alpha" in t or "Revenue" in t else [0.0, 1.0] for t in texts]

    def fake_unload_bge_m3() -> None:
        events.append("unload_bge_m3")

    def tracking_reader(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        events.append("reader")
        return _ok_text_reader(question, candidates)

    config = ExperimentConfig(execution_path="coordinator", reader="text", e7="hybrid_rrf")
    result = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=tracking_reader,
            bge_m3_verifier=fake_verify_bge_m3,
            bge_m3_embedder=fake_embed_texts,
            bge_m3_unloader=fake_unload_bge_m3,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )

    assert result["exit_code"] == 0
    # Verify bge-m3 is unloaded strictly before any reader call.
    first_reader_idx = events.index("reader")
    assert "unload_bge_m3" in events[:first_reader_idx]

    lines = (Path(result["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    queries = [json.loads(line) for line in lines if json.loads(line)["type"] == "query"]
    for query in queries:
        assert len(query["ranks"]) == 5
        ids = [(r["source"], r["page"]) for r in query["ranks"]]
        assert len(set(ids)) == len(ids)  # no duplicate source/page
        assert [p["evidence_id"] for p in query["evidence_set"]["pages"]] == ["E1", "E2", "E3"]


# --- 5. Stage 4 E4/E5 readers + CropRecord normalization + blocked stop ---


def test_e4_crop_and_e5_routing_record_e4_exercised_and_crop_records(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path)

    # Case A: Forced image + E4 crop_replacement -> e4_exercised=True
    config_crop = ExperimentConfig(
        execution_path="coordinator", reader="image", e4="crop_replacement"
    )
    res_crop = run_experiment(
        config=config_crop,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_crop",
        deps=CoordinatorDependencies(
            crop_reader=_ok_crop_reader,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )
    assert res_crop["exit_code"] == 0
    crop_queries = [
        json.loads(line)
        for line in (Path(res_crop["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ]
    assert crop_queries[0]["reader_result"]["e4_exercised"] is True
    assert crop_queries[0]["reader_result"]["crops"][0]["coordinate_space"] == "visual_page_pts"

    # Case B: E5 selective routing stays on text -> e4_exercised=False even when e4=crop_replacement
    def text_staying_router(
        question: str,
        candidates: list[dict[str, Any]],
        documents: dict[str, Path],
        *,
        use_crops: bool = True,
        image_num_ctx: int = 16384,
        dpi: int = 160,
        save_images_dir: Path | None = None,
    ) -> dict[str, Any]:
        return {
            **_ok_text_reader(question, candidates),
            "routing_decision": {
                "initial_route": "text",
                "pre_read_route": "text",
                "final_route": "text",
                "escalated_after_text": False,
                "execution_failed": False,
                "final_vision_strategy": None,
                "reasons": ["start_with_text", "readable_text_sufficient"],
            },
        }

    config_e5 = ExperimentConfig(
        execution_path="coordinator",
        reader="auto",
        e4="crop_replacement",
        e5="selective_text_first",
    )
    res_e5 = run_experiment(
        config=config_e5,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_e5",
        deps=CoordinatorDependencies(
            router=text_staying_router,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )
    assert res_e5["exit_code"] == 0
    e5_queries = [
        json.loads(line)
        for line in (Path(res_e5["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ]
    assert e5_queries[0]["reader_result"]["e4_exercised"] is False


def test_blocked_reader_preserves_partial_evidence_and_stops_run(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path)
    call_count = 0

    def flaky_reader(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _ok_text_reader(question, candidates)
        return {
            "model": "qwen3:4b",
            "prompt": f"TEXT PROMPT: {question}",
            "evidence_sha256": {"E1": "abc"},
            "status": "blocked",
            "error": "Ollama timeout",
            "request_seconds": 0.1,
        }

    config = ExperimentConfig(execution_path="coordinator", reader="text")
    result = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=flaky_reader,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )

    assert result["exit_code"] == 1
    run_json = json.loads((Path(result["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json["completed_case_ids"] == ["Q01"]
    assert run_json["blocked_case_id"] == "Q02"
    queries = [
        json.loads(line)
        for line in (Path(result["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ]
    assert queries[1]["execution_status"] == "blocked"
    assert queries[1]["answer_status"] is None


# --- 6. Stage 5 E2 automatic calculator: valid, non-calc, and ungrounded abstention ---


def _sample_evidence_set() -> EvidenceSet:
    body = "Alpha Corp (in USD millions)\nRevenue 2023: 100\nRevenue 2024: 120\n"
    page = PageEvidence(
        canonical_page_id="alpha::p1",
        source="alpha",
        page=1,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body=body,
        body_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        pdf_sha256="a" * 64,
        usable_text=True,
    )
    ranked = [
        RankedPage(
            canonical_page_id="alpha::p1",
            source="alpha",
            page=1,
            rank=1,
            strategy="bm25",
            score=-1.5,
            retrieval_seconds=0.001,
        )
    ]
    return select_evidence(ranked, {"alpha::p1": page}, limit=3)


def test_e2_calculator_valid_grounded_proposal_computes_exact_decimal_and_preserves_reader():
    evidence_set = _sample_evidence_set()

    def valid_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "pct_change",
                        "operands": [
                            {
                                "role": "current",
                                "name": "Revenue 2024",
                                "raw_value": "120",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2024: 120",
                            },
                            {
                                "role": "baseline",
                                "name": "Revenue 2023",
                                "raw_value": "100",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2023",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2023: 100",
                            },
                        ],
                    }
                )
            }
        }

    calc = run_e2_calculator(
        "Calculate Alpha Corp's revenue percentage change from 2023 to 2024.",
        evidence_set,
        proposal_caller=valid_proposal,
    )
    assert calc.execution_status == "ok"
    assert calc.calculation_status == "computed"
    assert calc.result == "20.00"
    assert calc.result_unit == "%"
    assert all(op["span_verified"] for op in calc.proposal.operands)
    assert calc.citations == [{"evidence_id": "E1", "source": "alpha", "page": 1}]


def test_e2_calculator_abstains_on_ungrounded_quoted_span_never_accepts_hallucinated_number():
    evidence_set = _sample_evidence_set()

    def ungrounded_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "difference",
                        "operands": [
                            {
                                "role": "current",
                                "name": "Revenue 2024",
                                "raw_value": "999",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2024: 999",
                            },
                            {
                                "role": "baseline",
                                "name": "Revenue 2023",
                                "raw_value": "100",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2023",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2023: 100",
                            },
                        ],
                    }
                )
            }
        }

    calc = run_e2_calculator(
        "Calculate Alpha Corp's revenue difference from 2023 to 2024.",
        evidence_set,
        proposal_caller=ungrounded_proposal,
    )
    assert calc.execution_status == "ok"
    assert calc.calculation_status == "abstention"
    assert "ungrounded" in (calc.eligibility_reason or "").lower()


# --- 7. Stage 6 E1 & E6 observers: dual subjects, modality unassessable, formal vs diagnostic ---


def test_e1_and_e6_observe_both_reader_and_e2_candidate_without_mutating_answers(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "Calculate Alpha Corp revenue growth 2023 to 2024."}],
    )

    def valid_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "pct_change",
                        "operands": [
                            {
                                "role": "current",
                                "name": "Revenue 2024",
                                "raw_value": "120",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2024: 120",
                            },
                            {
                                "role": "baseline",
                                "name": "Revenue 2023",
                                "raw_value": "100",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2023",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2023: 100",
                            },
                        ],
                    }
                )
            }
        }

    def ok_e6_verifier(
        question: str,
        reply: str | dict[str, Any],
        evidence: dict[str, dict[str, Any]],
        *,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        return {
            "disposition": "supported",
            "citation_id_validity": {"status": "valid", "citations": []},
            "claim_support": {
                "status": "supported",
                "needs_human_review": False,
                "review_reasons": [],
                "signals": {"visual_evidence_present": False, "has_empty_or_sparse_text": False},
                "llm_assessment": {"status": "ok", "verdict": "supported"} if use_llm else None,
            },
            "needs_human_review": False,
        }

    config = ExperimentConfig(
        execution_path="coordinator",
        reader="text",
        e1="observe",
        e2="automatic",
        e6="observe",
    )
    result = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e2_proposal_caller=valid_proposal,
            e6_verifier_fn=ok_e6_verifier,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )

    assert result["exit_code"] == 0
    queries = [
        json.loads(line)
        for line in (Path(result["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ]
    q = queries[0]
    assert q["reader_result"]["answer"] == "Revenue was $120 million in 2024."
    assert q["final_answer_source"] == "e2"
    assert "20.00%" in q["final_answer"]

    pairs = {(obs["subject_id"], obs["checker"]) for obs in q["observations"]}
    assert pairs == {
        ("reader", "e1"),
        ("reader", "e6"),
        ("e2_candidate", "e1"),
        ("e2_candidate", "e6"),
    }


def test_e6_maps_llm_transport_failure_to_blocked_and_visual_gap_to_unassessable():
    evidence_set = _sample_evidence_set()

    def failing_llm_verifier(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "disposition": "needs_human_review",
            "citation_id_validity": {"status": "valid", "citations": []},
            "claim_support": {
                "status": "uncertain_needs_review",
                "needs_human_review": True,
                "review_reasons": ["llm_verifier_blocked"],
                "signals": {"visual_evidence_present": False, "has_empty_or_sparse_text": False},
                "llm_assessment": {"status": "blocked", "error": "connection refused"},
            },
            "needs_human_review": True,
        }

    obs_blocked = observe_e6(
        "reader",
        "What was revenue?",
        {"answer": "Revenue was $120 million.", "evidence_ids": ["E1"]},
        evidence_set,
        e6_verifier="local_llm",
        verifier_fn=failing_llm_verifier,
    )
    assert obs_blocked.verification_status == "blocked"
    assert obs_blocked.verdict is None
    assert "connection refused" in (obs_blocked.error or "")

    def visual_gap_verifier(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "disposition": "needs_human_review",
            "citation_id_validity": {"status": "valid", "citations": []},
            "claim_support": {
                "status": "uncertain_needs_review",
                "needs_human_review": True,
                "review_reasons": ["llm_unsupported_on_visual_page_needs_visual_review"],
                "signals": {"visual_evidence_present": True, "has_empty_or_sparse_text": True},
                "llm_assessment": {"status": "ok", "verdict": "unsupported"},
            },
            "needs_human_review": True,
        }

    obs_unassessable = observe_e6(
        "reader",
        "What does the donut chart show?",
        {"answer": "40% capital return.", "evidence_ids": ["E1"]},
        evidence_set,
        e6_verifier="local_llm",
        verifier_fn=visual_gap_verifier,
    )
    assert obs_unassessable.verification_status == "assessed"
    assert obs_unassessable.verdict == "unassessable"
    assert obs_unassessable.assessable is False


def test_observer_failure_stops_formal_run_but_continues_in_diagnostic_continue_mode(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(tmp_path)

    def crashing_e6(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "disposition": "needs_human_review",
            "citation_id_validity": {"status": "valid", "citations": []},
            "claim_support": {
                "status": "uncertain_needs_review",
                "needs_human_review": True,
                "review_reasons": ["llm_verifier_blocked"],
                "signals": {},
                "llm_assessment": {"status": "blocked", "error": "OOM"},
            },
            "needs_human_review": True,
        }

    # Formal mode MUST stop on Q01 and NOT run Q02.
    formal_cfg = ExperimentConfig(
        execution_path="coordinator", reader="text", e6="observe", run_kind="formal"
    )
    formal_res = run_experiment(
        config=formal_cfg,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_formal",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e6_verifier_fn=crashing_e6,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )
    assert formal_res["exit_code"] == 1
    formal_run = json.loads((Path(formal_res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert formal_run["completed_case_ids"] == []
    assert formal_run["blocked_case_id"] == "Q01"

    # Diagnostic mode with continue_observers retains error and completes both Q01 and Q02.
    diag_cfg = ExperimentConfig(
        execution_path="coordinator",
        reader="text",
        e6="observe",
        run_kind="diagnostic",
        observer_failure_policy="continue_observers",
    )
    diag_res = run_experiment(
        config=diag_cfg,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_diag",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e6_verifier_fn=crashing_e6,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )
    assert diag_res["exit_code"] == 0
    assert Path(diag_res["run_dir"]).parent == tmp_path / "out_diag" / "diagnostic"
    diag_run = json.loads((Path(diag_res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert diag_run["completed_case_ids"] == ["Q01", "Q02"]
    assert diag_run["observer_failure_count"] == 2


def test_e1_marks_unusable_empty_evidence_as_unassessable():
    empty_page = PageEvidence(
        canonical_page_id="scan::p1",
        source="scan",
        page=1,
        extraction_method="docling_tableformer_accurate",
        extraction_version="2.156.0",
        route_hint="image",
        body="<!-- image -->",
        body_sha256=hashlib.sha256(b"<!-- image -->").hexdigest(),
        pdf_sha256="b" * 64,
        usable_text=False,
        extraction_limitation="docling_no_ocr_unusable_scanned_page",
    )
    ranked = [
        RankedPage(
            canonical_page_id="scan::p1",
            source="scan",
            page=1,
            rank=1,
            strategy="bm25",
            score=-0.5,
            retrieval_seconds=0.001,
        )
    ]
    ev_set = select_evidence(ranked, {"scan::p1": empty_page}, limit=3)
    obs = observe_e1("reader", "What was cash?", "$50 million", ["E1"], ev_set)
    assert obs.verification_status == "assessed"
    assert obs.verdict == "unassessable"
    assert obs.assessable is False


def test_e2_non_calculation_retains_reader_and_calc_rejection_abstains_without_fallback(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        pages_by_doc={
            "alpha_fy2024": [
                "Alpha Corp Consolidated Income Statement (in USD millions)\n"
                "Revenue 2024: 120\nOther Income 2024: 0",
            ],
            "beta_fy2024": [
                "Beta Corp Annual Report (in USD millions)\n"
                "Revenue 2024: 250\nBaseline Debt 2024: 0",
            ],
        },
        questions=[
            {"id": "Q01", "question": "What was Alpha Corp's revenue in 2024?"},
            {"id": "Q02", "question": "Calculate Beta revenue ratio."},
        ],
    )
    calls = 0

    def proposal_caller(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "message": {
                    "content": json.dumps(
                        {"is_calculation": False, "operation": None, "operands": []}
                    )
                }
            }
        # Valid grounded spans (including actual "0" on page), but zero denominator -> calculator rejects -> e2_abstention
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "ratio",
                        "operands": [
                            {
                                "role": "numerator",
                                "name": "Revenue 2024",
                                "raw_value": "250",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2024: 250",
                            },
                            {
                                "role": "denominator",
                                "name": "Baseline Debt 2024",
                                "raw_value": "0",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Baseline Debt 2024: 0",
                            },
                        ],
                    }
                )
            }
        }

    config = ExperimentConfig(execution_path="coordinator", reader="text", e2="automatic")
    res = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e2_proposal_caller=proposal_caller,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )
    assert res["exit_code"] == 0
    queries = [
        json.loads(line)
        for line in (Path(res["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ]
    assert queries[0]["calculation_status"] == "non_calculation"
    assert queries[0]["final_answer_source"] == "reader"
    assert queries[0]["final_answer"] == "Revenue was $120 million in 2024."

    assert queries[1]["calculation_status"] == "abstention"
    assert queries[1]["final_answer_source"] == "e2_abstention"
    assert queries[1]["final_answer"] is None
    assert queries[1]["reader_result"]["answer"] == "Revenue was $120 million in 2024."


def test_e3_end_to_end_records_unusable_scanned_pages_in_run_context(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        pages_by_doc={"doc1": ["Digital revenue table 120", ""]},
        questions=[{"id": "Q01", "question": "What is revenue?"}],
    )

    def fake_converter(_artifacts: Path | None = None) -> tuple[Any, str]:
        return object(), "2.156.0"

    def fake_extractor(pdf_path: Path, page_number: int, **kwargs: Any) -> dict[str, Any]:
        text = "| Metric | 2024 |\n| --- | --- |\n| Revenue | 120 |" if page_number == 1 else "<!-- image -->"
        return {
            "extractor": "docling_tableformer_accurate",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "seconds": 0.01,
            "docling_version": "2.156.0",
            "tableformer_mode": "accurate",
            "device": "cpu",
        }

    config = ExperimentConfig(execution_path="coordinator", reader="text", e3="native_docling")
    res = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        cache_dir=tmp_path / "cache",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            docling_converter_factory=fake_converter,
            docling_page_extractor=fake_extractor,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )
    assert res["exit_code"] == 0
    run_json = json.loads((Path(res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json["extraction"]["unusable_scanned_pages"] == ["doc1::p2"]
    assert run_json["extraction"]["do_ocr"] is False


def test_diagnostic_e6_deterministic_only_passes_use_llm_false():
    evidence_set = _sample_evidence_set()
    seen_use_llm: list[bool] = []

    def spy_verifier(
        question: str,
        reply: str | dict[str, Any],
        evidence: dict[str, dict[str, Any]],
        *,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        seen_use_llm.append(use_llm)
        return {
            "disposition": "needs_human_review",
            "citation_id_validity": {"status": "valid", "citations": []},
            "claim_support": {
                "status": "uncertain_needs_review",
                "needs_human_review": True,
                "review_reasons": ["deterministic_signals_not_proof_llm_required"],
                "signals": {},
                "llm_assessment": None,
            },
            "needs_human_review": True,
        }

    obs = observe_e6(
        "reader",
        "What was revenue?",
        {"answer": "Revenue was $120 million.", "evidence_ids": ["E1"]},
        evidence_set,
        e6_verifier="deterministic_only",
        verifier_fn=spy_verifier,
    )
    assert seen_use_llm == [False]
    assert obs.checker_settings["e6_verifier"] == "deterministic_only"
    assert obs.checker_settings["use_llm"] is False


def test_e2_abstains_when_real_quote_differs_from_raw_value_and_preserves_reader(tmp_path):
    """Finding 1 regression: a real quote must not validate a different model-supplied raw_value."""
    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "Calculate Alpha Corp revenue difference 2023 to 2024."}],
    )

    def mismatched_value_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "difference",
                        "operands": [
                            {
                                "role": "current",
                                "name": "Revenue 2024",
                                "raw_value": "999",  # differs from quoted_span "120"!
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2024: 120",
                            },
                            {
                                "role": "baseline",
                                "name": "Revenue 2023",
                                "raw_value": "100",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2023",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2023: 100",
                            },
                        ],
                    }
                )
            }
        }

    config = ExperimentConfig(execution_path="coordinator", reader="text", e2="automatic")
    res = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e2_proposal_caller=mismatched_value_proposal,
            expected_ocr_sha256=_mock_ocr_sha(input_dir),
            require_clean_git=False,
        ),
    )
    assert res["exit_code"] == 0
    queries = [
        json.loads(line)
        for line in (Path(res["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ]
    q = queries[0]
    assert q["calculation_status"] == "abstention"
    assert q["final_answer_source"] == "e2_abstention"
    assert q["final_answer"] is None
    assert q["reader_result"]["answer"] == "Revenue was $120 million in 2024."
    assert q["calculation_result"]["proposal"]["operands"][0]["span_verified"] is True
    assert q["calculation_result"]["proposal"]["operands"][0]["value_verified"] is False


def test_e2_abstains_when_currency_scale_or_period_unverifiable_or_ambiguous():
    """Finding 1 regression: currency, scale, and period must bind to verifiable source context."""
    evidence_set = _sample_evidence_set()  # USD, millions, 2023 & 2024

    def wrong_currency_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "difference",
                        "operands": [
                            {
                                "role": "current",
                                "name": "Revenue 2024",
                                "raw_value": "120",
                                "currency": "EUR",  # page only has USD
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2024: 120",
                            },
                            {
                                "role": "baseline",
                                "name": "Revenue 2023",
                                "raw_value": "100",
                                "currency": "EUR",
                                "scale": "millions",
                                "period": "2023",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 2023: 100",
                            },
                        ],
                    }
                )
            }
        }

    calc = run_e2_calculator("Difference?", evidence_set, proposal_caller=wrong_currency_proposal)
    assert calc.calculation_status == "abstention"
    assert calc.proposal is not None
    assert calc.proposal.operands[0]["currency_verified"] is False

    # Ambiguous multi-period table header where quoted_span omits the period must abstain.
    multi_body = "Alpha Corp (in USD millions)\n2023   2024\nRevenue   100   120\n"
    multi_page = PageEvidence(
        canonical_page_id="alpha::p2",
        source="alpha",
        page=2,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body=multi_body,
        body_sha256=hashlib.sha256(multi_body.encode("utf-8")).hexdigest(),
        pdf_sha256="a" * 64,
        usable_text=True,
    )
    multi_ev = select_evidence(
        [
            RankedPage(
                canonical_page_id="alpha::p2",
                source="alpha",
                page=2,
                rank=1,
                strategy="bm25",
                score=-1.5,
                retrieval_seconds=0.001,
            )
        ],
        {"alpha::p2": multi_page},
        limit=3,
    )

    def ambiguous_period_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "difference",
                        "operands": [
                            {
                                "role": "current",
                                "name": "Revenue 2024",
                                "raw_value": "120",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "120",  # no period in span, header has both 2023 & 2024
                            },
                            {
                                "role": "baseline",
                                "name": "Revenue 2023",
                                "raw_value": "100",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2023",
                                "evidence_id": "E1",
                                "quoted_span": "100",
                            },
                        ],
                    }
                )
            }
        }

    calc_ambig = run_e2_calculator("Difference?", multi_ev, proposal_caller=ambiguous_period_proposal)
    assert calc_ambig.calculation_status == "abstention"
    assert calc_ambig.proposal is not None
    assert calc_ambig.proposal.operands[0]["period_verified"] is False


def test_legacy_e0_bypass_command_forwarding_preserves_defaults_and_e0_modes(tmp_path):
    """Finding 2 regression: verify exact legacy benchmark CLI arguments without launching a model."""
    commit = "a" * 40
    manifest_path = tmp_path / "manifest.json"
    manifest_sha = "b" * 64
    input_dir = tmp_path / "pack"

    # 1. Default legacy replay (no mode/ctx overrides -> preserves benchmark.py defaults)
    cmd_default = build_legacy_benchmark_command(
        {
            "commit": commit,
            "suite": "external",
            "input_dir": input_dir,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha,
        }
    )
    assert "--answer-mode" not in cmd_default
    assert "--image-num-ctx" not in cmd_default
    assert "--retrieve-only" not in cmd_default
    assert "--top-k" in cmd_default and cmd_default[cmd_default.index("--top-k") + 1] == "5"
    assert "--multiple-pages" in cmd_default

    # 2. E0 retrieval-only replay
    cmd_ret = build_legacy_benchmark_command(
        {
            "commit": commit,
            "suite": "external",
            "input_dir": input_dir,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha,
            "legacy_retrieve_only": True,
        }
    )
    assert "--retrieve-only" in cmd_ret
    assert "--top-k" in cmd_ret and cmd_ret[cmd_ret.index("--top-k") + 1] == "5"
    assert "--multiple-pages" in cmd_ret

    # 3. E0 explicit text replay
    cmd_text = build_legacy_benchmark_command(
        {
            "commit": commit,
            "suite": "external",
            "input_dir": input_dir,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha,
            "legacy_answer_mode": "text",
        }
    )
    assert cmd_text[cmd_text.index("--answer-mode") + 1] == "text"
    assert "--image-num-ctx" not in cmd_text

    # 4. E0 explicit image replay with 16384 context
    cmd_img = build_legacy_benchmark_command(
        {
            "commit": commit,
            "suite": "external",
            "input_dir": input_dir,
            "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha,
            "legacy_answer_mode": "image",
            "legacy_image_num_ctx": 16384,
        }
    )
    assert cmd_img[cmd_img.index("--answer-mode") + 1] == "image"
    assert cmd_img[cmd_img.index("--image-num-ctx") + 1] == "16384"

    # 5. Legacy-only forwarding options must be rejected when execution_path="coordinator"
    input_dir_real, manifest_real, manifest_sha_real = _make_external_pack(tmp_path / "real")
    with pytest.raises(ValueError, match="legacy"):
        run_experiment(
            config=ExperimentConfig(execution_path="coordinator", reader="text"),
            suite="external",
            input_dir=input_dir_real,
            manifest_path=manifest_real,
            manifest_sha256=manifest_sha_real,
            legacy_answer_mode="text",
            deps=CoordinatorDependencies(
                text_reader=_ok_text_reader,
                expected_ocr_sha256=_mock_ocr_sha(input_dir_real),
                require_clean_git=False,
            ),
        )


def test_e6_separates_citation_protocol_failure_from_semantic_support_and_preserves_mixed_claims():
    """Finding 3 regression: invalid citation ID != unsupported claim; mixed claims keep counts."""
    evidence_set = _sample_evidence_set()

    # Case 1: Citation protocol failure (invalid citation ID E9)
    def invalid_citation_verifier(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "disposition": "rejected_citation_protocol",
            "citation_id_validity": {
                "status": "invalid_citation",
                "citations": [],
                "reason": "Unknown evidence_id E9",
            },
            "claim_support": {
                "status": "not_applicable",
                "needs_human_review": False,
                "review_reasons": [],
                "signals": {},
                "llm_assessment": None,
            },
            "needs_human_review": False,
        }

    obs_proto = observe_e6(
        "reader",
        "What was revenue?",
        {"answer": "Revenue was $120 million.", "evidence_ids": ["E9"]},
        evidence_set,
        verifier_fn=invalid_citation_verifier,
    )
    assert obs_proto.verification_status == "assessed"
    assert obs_proto.citation_protocol_status == "invalid_citation"
    assert obs_proto.verdict == "not_applicable"
    assert obs_proto.verdict != "unsupported"
    assert obs_proto.assessable is False
    assert "citation_protocol" in (obs_proto.assessability_reason or "")

    # Case 2: Mixed-claim response (1 supported + 1 unassessable -> cannot be labelled supported)
    def mixed_claim_verifier(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "disposition": "needs_human_review",
            "citation_id_validity": {"status": "valid", "citations": [{"source": "alpha", "page": 1}]},
            "claim_support": {
                "status": "uncertain_needs_review",
                "needs_human_review": True,
                "review_reasons": ["insufficient_text_for_chart_claim"],
                "signals": {"visual_evidence_present": True, "has_empty_or_sparse_text": False},
                "claim_verdicts": [
                    {"claim": "Revenue was $120 million in 2024.", "verdict": "supported", "reason": "text matches"},
                    {"claim": "The donut chart slice is 40%.", "verdict": "unassessable", "reason": "chart pixels not supplied to text verifier"},
                ],
                "llm_assessment": {"status": "ok", "verdict": "uncertain", "unsupported_claims": []},
            },
            "needs_human_review": True,
        }

    obs_mixed = observe_e6(
        "reader",
        "What was revenue and the chart slice?",
        {"answer": "Revenue was $120 million in 2024. The donut chart slice is 40%.", "evidence_ids": ["E1"]},
        evidence_set,
        verifier_fn=mixed_claim_verifier,
    )
    assert obs_mixed.verification_status == "assessed"
    assert obs_mixed.citation_protocol_status == "valid"
    assert obs_mixed.verdict == "unassessable"
    assert obs_mixed.assessable is False
    assert obs_mixed.claim_counts == {"supported": 1, "unsupported": 0, "unassessable": 1}
    assert len(obs_mixed.claim_verdicts or []) == 2
    assert "unassessable" in (obs_mixed.assessability_reason or "").lower()


def test_e2_abstains_when_metadata_belongs_to_another_table_or_paragraph():
    """Gap 1 regression: a single matching label elsewhere on the page must not ground an operand."""
    body = (
        "Table 1 — Revenue Summary (in USD millions, FY2024)\n"
        "Revenue: 120\n"
        "\n"
        "Table 2 — Operational Metrics\n"
        "Active Stores: 50\n"
        "New Stores: 10\n"
    )
    page = PageEvidence(
        canonical_page_id="multi::p1",
        source="multi",
        page=1,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body=body,
        body_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        pdf_sha256="c" * 64,
        usable_text=True,
    )
    ranked = [
        RankedPage(
            canonical_page_id="multi::p1",
            source="multi",
            page=1,
            rank=1,
            strategy="bm25",
            score=-1.0,
            retrieval_seconds=0.001,
        )
    ]
    ev_set = select_evidence(ranked, {"multi::p1": page}, limit=3)

    def cross_table_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "sum",
                        "operands": [
                            {
                                "role": "term_1",
                                "name": "Active Stores",
                                "raw_value": "50",
                                "currency": "USD",  # belongs to Table 1, NOT Table 2!
                                "scale": "millions",  # belongs to Table 1, NOT Table 2!
                                "period": "2024",  # belongs to Table 1, NOT Table 2!
                                "evidence_id": "E1",
                                "quoted_span": "Active Stores: 50",
                            },
                            {
                                "role": "term_2",
                                "name": "New Stores",
                                "raw_value": "10",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "New Stores: 10",
                            },
                        ],
                    }
                )
            }
        }

    calc = run_e2_calculator("Sum active and new stores.", ev_set, proposal_caller=cross_table_proposal)
    assert calc.calculation_status == "abstention"
    assert calc.proposal is not None
    op0 = calc.proposal.operands[0]
    assert op0["span_verified"] is True
    assert op0["value_verified"] is True
    assert op0["currency_verified"] is False
    assert op0["scale_verified"] is False
    assert op0["period_verified"] is False


@pytest.mark.parametrize(
    "body,quoted_span",
    [
        (
            "Revenue Summary (in USD millions, FY2024)\n"
            "Revenue: 120\n"
            "Operational Metrics\n"
            "Active Stores: 50\n"
            "New Stores: 10\n",
            "Active Stores: 50",
        ),
        (
            "Revenue Summary (in USD millions, FY2024)\n"
            "| Metric | 2024 |\n"
            "| --- | --- |\n"
            "| Revenue | 120 |\n"
            "Operational Metrics\n"
            "| Metric | Count |\n"
            "| --- | --- |\n"
            "| Active Stores | 50 |\n"
            "| New Stores | 10 |\n",
            "50",
        ),
    ],
    ids=["adjacent_plain_text_tables", "adjacent_markdown_tables"],
)
def test_e2_abstains_on_adjacent_tables_without_blank_line(body: str, quoted_span: str):
    """Final E2 regression: adjacent tables with no blank line must not borrow Table 1 metadata."""
    page = PageEvidence(
        canonical_page_id="adj::p1",
        source="adj",
        page=1,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body=body,
        body_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        pdf_sha256="d" * 64,
        usable_text=True,
    )
    ranked = [
        RankedPage(
            canonical_page_id="adj::p1",
            source="adj",
            page=1,
            rank=1,
            strategy="bm25",
            score=-1.0,
            retrieval_seconds=0.001,
        )
    ]
    ev_set = select_evidence(ranked, {"adj::p1": page}, limit=3)

    def borrowing_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "sum",
                        "operands": [
                            {
                                "role": "term_1",
                                "name": "Active Stores",
                                "raw_value": "50",
                                "currency": "USD",  # from Table 1!
                                "scale": "millions",  # from Table 1!
                                "period": "2024",  # from Table 1!
                                "evidence_id": "E1",
                                "quoted_span": quoted_span,
                            },
                            {
                                "role": "term_2",
                                "name": "New Stores",
                                "raw_value": "10",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "10",
                            },
                        ],
                    }
                )
            }
        }

    calc = run_e2_calculator("Sum active and new stores.", ev_set, proposal_caller=borrowing_proposal)
    assert calc.calculation_status == "abstention"
    assert calc.proposal is not None
    op0 = calc.proposal.operands[0]
    assert op0["span_verified"] is True
    assert op0["value_verified"] is True
    assert op0["currency_verified"] is False
    assert op0["scale_verified"] is False
    assert op0["period_verified"] is False


def test_e2_plain_text_abstains_across_preceding_numeric_row_without_table_link():
    """Plain-text regression: 'Operating income 120' must not borrow 'Revenue, USD millions, FY2024' across 'Revenue 80'."""
    body = (
        "Revenue, USD millions, FY2024\n"
        "Revenue 80\n"
        "Operating income 120\n"
    )
    page = PageEvidence(
        canonical_page_id="plain::p1",
        source="plain",
        page=1,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body=body,
        body_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        pdf_sha256="e" * 64,
        usable_text=True,
    )
    ev_set = select_evidence(
        [
            RankedPage(
                canonical_page_id="plain::p1",
                source="plain",
                page=1,
                rank=1,
                strategy="bm25",
                score=-1.0,
                retrieval_seconds=0.001,
            )
        ],
        {"plain::p1": page},
        limit=3,
    )

    def borrowing_operating_income_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "message": {
                "content": json.dumps(
                    {
                        "is_calculation": True,
                        "operation": "difference",
                        "operands": [
                            {
                                "role": "current",
                                "name": "Operating income",
                                "raw_value": "120",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Operating income 120",
                            },
                            {
                                "role": "baseline",
                                "name": "Revenue",
                                "raw_value": "80",
                                "currency": "USD",
                                "scale": "millions",
                                "period": "2024",
                                "evidence_id": "E1",
                                "quoted_span": "Revenue 80",
                            },
                        ],
                    }
                )
            }
        }

    calc = run_e2_calculator(
        "Calculate the difference between operating income and revenue.",
        ev_set,
        proposal_caller=borrowing_operating_income_proposal,
    )
    assert calc.calculation_status == "abstention"
    assert calc.proposal is not None
    # Operand 0 ('Operating income 120') has an intervening numeric row ('Revenue 80') -> cannot borrow metadata.
    op0 = calc.proposal.operands[0]
    assert op0["span_verified"] is True
    assert op0["value_verified"] is True
    assert op0["currency_verified"] is False
    assert op0["scale_verified"] is False
    assert op0["period_verified"] is False
    # Operand 1 ('Revenue 80') is directly below the header line -> remains validly linked.
    op1 = calc.proposal.operands[1]
    assert op1["currency_verified"] is True
    assert op1["scale_verified"] is True
    assert op1["period_verified"] is True


def test_e6_against_actual_default_claim_verifier_contract(monkeypatch):
    """Gap 2 regression: exercise real src.retrieval.claim_verifier.verify_response contract."""
    import src.retrieval.claim_verifier as cv

    # Realistic >=30-word digital financial page so claim_verifier does not flag sparse text.
    body = (
        "Alpha Corp Consolidated Statement of Operations for the Fiscal Year Ended December 31, 2024 "
        "(amounts in USD millions). Total consolidated revenue increased from 100 in 2023 to 120 in 2024 "
        "driven by enterprise subscriptions and recurring services across North America and Europe. "
        "Operating income reached 35 and net income was 30 for fiscal year 2024."
    )
    page = PageEvidence(
        canonical_page_id="alpha::p1",
        source="alpha",
        page=1,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body=body,
        body_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        pdf_sha256="a" * 64,
        usable_text=True,
    )
    ranked = [
        RankedPage(
            canonical_page_id="alpha::p1",
            source="alpha",
            page=1,
            rank=1,
            strategy="bm25",
            score=-1.5,
            retrieval_seconds=0.001,
        )
    ]
    evidence_set = select_evidence(ranked, {"alpha::p1": page}, limit=3)

    # 1. Supported answer via real verify_response (mocking only Ollama HTTP call)
    monkeypatch.setattr(
        cv,
        "post_chat",
        lambda _payload: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "Revenue 2024: 120 in USD millions appears on E1.",
                    }
                )
            }
        },
    )
    obs_sup = observe_e6(
        "reader",
        "What was Alpha Corp's revenue in 2024?",
        {"answer": "Alpha Corp revenue was $120 million in 2024.", "evidence_ids": ["E1"]},
        evidence_set,
        e6_verifier="local_llm",
    )
    assert obs_sup.verification_status == "assessed"
    assert obs_sup.citation_protocol_status == "valid"
    assert obs_sup.verdict == "supported"
    assert obs_sup.claim_level_coverage == "unavailable"
    assert obs_sup.claim_counts is None

    # 2. Unsupported answer with partial unsupported_claims list via real verify_response
    monkeypatch.setattr(
        cv,
        "post_chat",
        lambda _payload: {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": ["Revenue was $999 million in 2024."],
                        "reason": "E1 reports 120, not 999.",
                    }
                )
            }
        },
    )
    obs_unsup = observe_e6(
        "reader",
        "What was Alpha Corp's revenue in 2024?",
        {"answer": "Alpha Corp revenue was $999 million in 2024.", "evidence_ids": ["E1"]},
        evidence_set,
        e6_verifier="local_llm",
    )
    assert obs_unsup.verification_status == "assessed"
    assert obs_unsup.citation_protocol_status == "valid"
    assert obs_unsup.verdict == "unsupported"
    assert obs_unsup.claim_level_coverage == "unavailable_partial_unsupported_only"
    assert obs_unsup.claim_counts is None
    assert obs_unsup.claim_verdicts == [
        {
            "claim": "Revenue was $999 million in 2024.",
            "verdict": "unsupported",
            "reason": "E1 reports 120, not 999.",
        }
    ]

    # 3. Citation protocol failure (invalid ID E9) via real verify_response
    obs_proto = observe_e6(
        "reader",
        "What was Alpha Corp's revenue in 2024?",
        {"answer": "Alpha Corp revenue was $120 million in 2024.", "evidence_ids": ["E9"]},
        evidence_set,
        e6_verifier="local_llm",
    )
    assert obs_proto.verification_status == "assessed"
    assert obs_proto.citation_protocol_status == "invalid_citation"
    assert obs_proto.verdict == "not_applicable"
    assert obs_proto.claim_level_coverage == "not_applicable"


def test_coordinator_cli_help_and_invalid_config_rejection():
    help_proc = subprocess.run(
        [sys.executable, "-m", "src.evaluation.coordinator", "--help"],
        capture_output=True,
        text=True,
    )
    assert help_proc.returncode == 0, help_proc.stderr

    bad_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.evaluation.coordinator",
            "--suite",
            "pilot",
            "--input-dir",
            ".",
            "--execution-path",
            "coordinator",
            "--reader",
            "text",
            "--e4",
            "crop_replacement",
        ],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode == 2
    assert "E4" in bad_proc.stderr


def test_live_reader_shape_answered_handoff_to_e1_and_e6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Reproduce Hem's Issue #40 D1/D2 finding: real ask_text_pages omits evidence_ids.

    Validates that recovered request-local citation IDs reach both E1 and E6
    while preserving the original reader answer and metadata citations.
    """
    import src.finance.validator as fv
    import src.retrieval.claim_verifier as cv
    import src.retrieval.page_retrieval as pr

    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "What was Alpha Corp's revenue in 2024 and 2023?"}],
    )

    monkeypatch.setattr(
        pr,
        "post_chat",
        lambda _payload: {
            "message": {
                "content": json.dumps(
                    {
                        "answer": "Alpha Corp revenue was $120 million in 2024 and $100 million in 2023.",
                        "evidence_ids": ["E1", "E2"],
                    }
                )
            }
        },
    )

    e1_seen_cited_ids: list[list[str]] = []
    real_validate = fv.validate_financial_answer

    def spy_e1(question, answer, evidence_refs, *, cited_ids=None, enabled=True):
        e1_seen_cited_ids.append(list(cited_ids or []))
        return real_validate(question, answer, evidence_refs, cited_ids=cited_ids, enabled=enabled)

    e6_llm_calls = 0

    def fake_e6_chat(_payload):
        nonlocal e6_llm_calls
        e6_llm_calls += 1
        return {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "supported",
                        "unsupported_claims": [],
                        "reason": "E1 confirms revenue 120 in 2024 and 100 in 2023 (in USD millions).",
                    }
                )
            }
        }

    monkeypatch.setattr(cv, "post_chat", fake_e6_chat)

    config = ExperimentConfig.from_mapping(
        {
            "execution_path": "coordinator",
            "run_kind": "diagnostic",
            "reader": "text",
            "e1": "observe",
            "e6": "observe",
        }
    )
    deps = CoordinatorDependencies(
        text_reader=pr.ask_text_pages,
        e1_validator_fn=spy_e1,
        e6_verifier_fn=cv.verify_response,
        ollama_model_lookup=lambda m: {"model": m, "digest": "sha256:test", "ollama_version": "0.40.22"},
        expected_ocr_sha256=_mock_ocr_sha(input_dir),
        require_clean_git=False,
    )

    outcome = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=deps,
    )
    assert outcome["exit_code"] == 0
    lines = [
        json.loads(line)
        for line in (Path(outcome["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    query = [r for r in lines if r["type"] == "query"][0]

    # Original answer and metadata citations are preserved verbatim.
    assert query["answer_status"] == "answered"
    assert query["reader_result"]["answer"] == (
        "Alpha Corp revenue was $120 million in 2024 and $100 million in 2023."
    )
    assert query["final_answer"] == query["reader_result"]["answer"]
    assert len(query["reader_result"]["citations"]) == 2
    assert query["reader_result"]["evidence_ids"] == ["E1", "E2"]

    # E1 received the recovered validated citation IDs.
    assert e1_seen_cited_ids == [["E1", "E2"]]
    obs_by_checker = {obs["checker"]: obs for obs in query["observations"]}
    assert obs_by_checker["e1"]["verification_status"] == "assessed"

    # E6 passed Stage 1 citation protocol and invoked live LLM verification.
    assert e6_llm_calls == 1
    assert obs_by_checker["e6"]["verification_status"] == "assessed"
    assert obs_by_checker["e6"]["citation_protocol_status"] == "valid"
    assert obs_by_checker["e6"]["verdict"] == "supported"
    assert obs_by_checker["e6"]["claim_level_coverage"] == "unavailable"


def test_live_reader_shape_exact_not_covered_reaches_e6_protocol_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exact NOT_COVERED refusal from real ask_text_pages must reach E6 protocol check."""
    import src.retrieval.claim_verifier as cv
    import src.retrieval.page_retrieval as pr

    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "What is Gamma Corp's 2025 dividend?"}],
    )

    monkeypatch.setattr(
        pr,
        "post_chat",
        lambda _payload: {
            "message": {
                "content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": []})
            }
        },
    )

    e1_called = False

    def spy_e1(*_args, **_kwargs):
        nonlocal e1_called
        e1_called = True
        raise AssertionError("E1 must not run on NOT_COVERED refusal with answer=None")

    def fail_if_e6_llm_called(_payload):
        raise AssertionError("Exact NOT_COVERED refusal must not call E6 LLM verifier")

    monkeypatch.setattr(cv, "post_chat", fail_if_e6_llm_called)

    config = ExperimentConfig.from_mapping(
        {
            "execution_path": "coordinator",
            "run_kind": "diagnostic",
            "reader": "text",
            "e1": "observe",
            "e6": "observe",
        }
    )
    deps = CoordinatorDependencies(
        text_reader=pr.ask_text_pages,
        e1_validator_fn=spy_e1,
        e6_verifier_fn=cv.verify_response,
        ollama_model_lookup=lambda m: {"model": m, "digest": "sha256:test", "ollama_version": "0.40.22"},
        expected_ocr_sha256=_mock_ocr_sha(input_dir),
        require_clean_git=False,
    )

    outcome = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=deps,
    )
    assert outcome["exit_code"] == 0
    lines = [
        json.loads(line)
        for line in (Path(outcome["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    query = [r for r in lines if r["type"] == "query"][0]

    # Original refusal state preserved; E1 not called.
    assert query["answer_status"] == "NOT_COVERED"
    assert query["reader_result"]["answer"] is None
    assert query["final_answer"] is None
    assert query["reader_result"]["evidence_ids"] == []
    assert query["reader_result"]["citations"] == []
    assert e1_called is False

    # E6 observed the exact NOT_COVERED refusal via Stage 1 protocol check.
    assert query["verification_status"] == "assessed"
    assert len(query["observations"]) == 1
    e6_obs = query["observations"][0]
    assert e6_obs["checker"] == "e6"
    assert e6_obs["subject_id"] == "reader"
    assert e6_obs["verification_status"] == "assessed"
    assert e6_obs["citation_protocol_status"] == "refusal_exact"
    assert e6_obs["verdict"] == "refusal_exact"
    assert e6_obs["needs_human_review"] is False
    assert e6_obs["claim_level_coverage"] == "not_applicable"


def test_live_reader_shape_nonstandard_not_covered_and_invalid_citation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Nonstandard NOT_COVERED with citations is flagged by E6; invalid_citation stays unvalidated."""
    import src.retrieval.claim_verifier as cv
    import src.retrieval.page_retrieval as pr

    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        questions=[
            {"id": "Q01", "question": "What is Gamma Corp's 2025 dividend?"},
            {"id": "Q02", "question": "What was Beta Corp's revenue in 2024?"},
        ],
    )

    replies = iter(
        [
            {"message": {"content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": ["E1"]})}},
            {"message": {"content": json.dumps({"answer": "Revenue was $250 million.", "evidence_ids": ["E9"]})}},
        ]
    )
    monkeypatch.setattr(pr, "post_chat", lambda _payload: next(replies))
    monkeypatch.setattr(
        cv,
        "post_chat",
        lambda _payload: (_ for _ in ()).throw(AssertionError("LLM verifier should not be called")),
    )

    config = ExperimentConfig.from_mapping(
        {
            "execution_path": "coordinator",
            "run_kind": "diagnostic",
            "reader": "text",
            "e6": "observe",
        }
    )
    deps = CoordinatorDependencies(
        text_reader=pr.ask_text_pages,
        e6_verifier_fn=cv.verify_response,
        ollama_model_lookup=lambda m: {"model": m, "digest": "sha256:test", "ollama_version": "0.40.22"},
        expected_ocr_sha256=_mock_ocr_sha(input_dir),
        require_clean_git=False,
    )

    outcome = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=deps,
    )
    assert outcome["exit_code"] == 0
    lines = [
        json.loads(line)
        for line in (Path(outcome["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    queries = [r for r in lines if r["type"] == "query"]

    # Q01: NOT_COVERED with non-empty evidence_ids -> E6 flags refusal_nonstandard.
    q1 = queries[0]
    assert q1["answer_status"] == "NOT_COVERED"
    assert q1["reader_result"]["answer"] is None
    assert len(q1["observations"]) == 1
    assert q1["observations"][0]["citation_protocol_status"] == "refusal_nonstandard"
    assert q1["observations"][0]["verdict"] == "not_applicable"
    assert q1["observations"][0]["needs_human_review"] is True

    # Q02: invalid_citation from verified_page_set -> preserved, no fabricated IDs.
    q2 = queries[1]
    assert q2["answer_status"] == "invalid_citation"
    assert q2["reader_result"]["answer"] is None
    assert q2["reader_result"]["evidence_ids"] == []
    assert q2["reader_result"]["citations"] == []


def test_e3b_cache_isolation_warm_hits_and_provenance_invalidation(tmp_path):
    from src.evaluation.coordinator_adapters import extract_pages_docling_tesseract_ocr

    input_dir, manifest_path, _manifest_sha = _make_external_pack(
        tmp_path,
        pages_by_doc={"doc1": ["Digital revenue table 120", ""]},
        questions=[{"id": "Q01", "question": "What is revenue?"}],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ocr_sha = _mock_ocr_sha(input_dir)
    shared_cache = tmp_path / "shared_cache"

    native_calls: list[int] = []
    ocr_calls: list[int] = []
    state = {"tesseract_version": "tesseract 5.4.0", "ocr_sha": ocr_sha, "docling_version": "2.156.0"}

    def fake_native_converter(_artifacts: Path | None = None) -> tuple[Any, str]:
        return object(), state["docling_version"]

    def fake_native_extractor(pdf_path: Path, page_number: int, **kwargs: Any) -> dict[str, Any]:
        native_calls.append(page_number)
        text = "| Metric | 2024 |\n| --- | --- |\n| Revenue | 120 |" if page_number == 1 else "<!-- image -->"
        return {
            "extractor": "docling_tableformer_accurate",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "seconds": 0.01,
            "docling_version": state["docling_version"],
            "tableformer_mode": "accurate",
            "device": "cpu",
        }

    def fake_ocr_converter(*args: Any, **kwargs: Any) -> tuple[Any, str, dict[str, Any]]:
        return (
            object(),
            state["docling_version"],
            {
                "engine": "tesseract_cli",
                "tesseract_cmd": "tesseract",
                "tesseract_version": state["tesseract_version"],
                "lang": ["eng"],
                "mode": "default",
                "scale": 3.0,
                "dpi": 216,
                "tessdata_dir": str(input_dir / "tessdata"),
                "traineddata_path": str(input_dir / "tessdata" / "eng.traineddata"),
                "traineddata_sha256": state["ocr_sha"],
            },
        )

    def fake_ocr_extractor(pdf_path: Path, page_number: int, **kwargs: Any) -> dict[str, Any]:
        ocr_calls.append(page_number)
        if page_number == 1:
            text = "| Metric | 2024 |\n| --- | --- |\n| Revenue | 120 |"
            ocr_invoked, ocr_cells, nums = False, 0, 1
        else:
            text = "| Item | 2024 |\n| --- | --- |\n| Scanned Cash | 450 |"
            ocr_invoked, ocr_cells, nums = True, 4, 1
        return {
            "extractor": "docling_tableformer_accurate_tesseract_ocr",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "seconds": 0.02,
            "docling_version": state["docling_version"],
            "tableformer_mode": "accurate",
            "device": "cpu",
            "do_ocr": True,
            "ocr_engine": "tesseract_cli",
            "ocr_lang": ["eng"],
            "ocr_mode": "default",
            "ocr_scale": 3.0,
            "ocr_dpi": 216,
            "tesseract_version": state["tesseract_version"],
            "ocr_traineddata_sha256": state["ocr_sha"],
            "ocr_invoked": ocr_invoked,
            "ocr_cell_count": ocr_cells,
            "total_cell_count": ocr_cells + 1,
            "numeric_token_count": nums,
        }

    # Populate native_docling and docling_tesseract_ocr into the exact SAME cache_dir.
    native_pages, native_meta = extract_pages_docling(
        manifest["documents"],
        input_dir,
        cache_dir=shared_cache,
        converter_factory=fake_native_converter,
        page_extractor=fake_native_extractor,
    )
    ocr_pages, ocr_meta = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=shared_cache,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    cache_files = sorted(p.name for p in shared_cache.glob("*.json"))
    assert len(cache_files) == 2
    assert native_calls == [1, 2]
    assert ocr_calls == [1, 2]
    assert native_pages[1].usable_text is False
    assert ocr_pages[1].usable_text is True
    assert ocr_meta["do_ocr"] is True
    assert ocr_meta["ocr_invoked_page_count"] == 1
    assert ocr_meta["usable_pages"] == 2
    assert ocr_meta["empty_or_placeholder_pages"] == []
    assert native_meta["cache_misses"] == 2
    assert ocr_meta["cache_misses"] == 2

    # Warm re-reads hit their own caches without colliding or calling extractors.
    native_warm, native_warm_meta = extract_pages_docling(
        manifest["documents"],
        input_dir,
        cache_dir=shared_cache,
        converter_factory=fake_native_converter,
        page_extractor=fake_native_extractor,
    )
    ocr_warm, ocr_warm_meta = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=shared_cache,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert native_warm_meta["cache_hits"] == 2 and native_warm_meta["cache_misses"] == 0
    assert ocr_warm_meta["cache_hits"] == 2 and ocr_warm_meta["cache_misses"] == 0
    assert native_warm[1].usable_text is False
    assert ocr_warm[1].usable_text is True
    assert len(native_calls) == 2 and len(ocr_calls) == 2

    # Changing Tesseract version, traineddata hash, or Docling version invalidates E3b cache cleanly.
    state["tesseract_version"] = "tesseract 5.5.0"
    _pages_v2, meta_v2 = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=shared_cache,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert meta_v2["cache_misses"] == 2 and meta_v2["cache_hits"] == 0

    state["ocr_sha"] = "f" * 64
    _pages_v3, meta_v3 = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=shared_cache,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert meta_v3["cache_misses"] == 2 and meta_v3["cache_hits"] == 0

    state["docling_version"] = "2.157.0"
    _pages_v4, meta_v4 = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=shared_cache,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert meta_v4["cache_misses"] == 2 and meta_v4["cache_hits"] == 0


def test_e3b_coordinator_preflight_failure_and_end_to_end_formal_run(tmp_path):
    input_dir, manifest_path, manifest_sha = _make_external_pack(
        tmp_path,
        pages_by_doc={"doc1": ["Digital revenue table 120", ""]},
        questions=[{"id": "Q01", "question": "What is revenue?"}],
    )
    ocr_sha = _mock_ocr_sha(input_dir)
    config = ExperimentConfig(
        execution_path="coordinator",
        reader="text",
        e3="docling_tesseract_ocr",
    )

    # 1. Missing Tesseract CLI blocks preflight explicitly without falling back.
    def missing_tesseract(*args: Any, **kwargs: Any) -> tuple[Any, str, dict[str, Any]]:
        raise RuntimeError("Tesseract CLI executable 'tesseract' is missing from PATH.")

    with pytest.raises(RuntimeError, match="Tesseract CLI"):
        run_experiment(
            config=config,
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            output_root=tmp_path / "out_fail",
            cache_dir=tmp_path / "cache_fail",
            deps=CoordinatorDependencies(
                text_reader=_ok_text_reader,
                docling_ocr_converter_factory=missing_tesseract,
                expected_ocr_sha256=ocr_sha,
                require_clean_git=False,
            ),
        )

    # 2. Successful end-to-end formal run records E3b provenance and distinct config hash.
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "tableformer_accurate.safetensors").write_bytes(b"mock-weights-v1")

    def fake_ocr_converter(
        artifacts_path: Path | None = None, *args: Any, **kwargs: Any
    ) -> tuple[Any, str, dict[str, Any]]:
        from src.finance.docling_compare import resolve_docling_artifacts_identity

        art_id = resolve_docling_artifacts_identity(artifacts_path)
        return (
            object(),
            "2.156.0",
            {
                "engine": "tesseract_cli",
                "tesseract_cmd": "tesseract",
                "tesseract_version": "tesseract 5.4.0",
                "lang": ["eng"],
                "mode": "default",
                "scale": 3.0,
                "dpi": 216,
                "tessdata_dir": str(input_dir / "tessdata"),
                "traineddata_path": str(input_dir / "tessdata" / "eng.traineddata"),
                "traineddata_sha256": ocr_sha,
                "docling_artifacts": art_id,
                "docling_artifacts_sha256": art_id["sha256"],
            },
        )

    def fake_ocr_extractor(pdf_path: Path, page_number: int, **kwargs: Any) -> dict[str, Any]:
        text = "| Metric | 2024 |\n| --- | --- |\n| Revenue | 120 |" if page_number == 1 else "| Cash | 80 |"
        return {
            "extractor": "docling_tableformer_accurate_tesseract_ocr",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "seconds": 0.01,
            "docling_version": "2.156.0",
            "tableformer_mode": "accurate",
            "device": "cpu",
            "do_ocr": True,
            "ocr_engine": "tesseract_cli",
            "ocr_lang": ["eng"],
            "ocr_mode": "default",
            "ocr_scale": 3.0,
            "ocr_dpi": 216,
            "tesseract_version": "tesseract 5.4.0",
            "ocr_traineddata_sha256": ocr_sha,
            "ocr_invoked": page_number == 2,
            "ocr_cell_count": 2 if page_number == 2 else 0,
            "total_cell_count": 2,
            "numeric_token_count": 1,
        }

    res = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        artifacts_path=models_dir,
        output_root=tmp_path / "out_ok",
        cache_dir=tmp_path / "cache_ok",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            docling_ocr_converter_factory=fake_ocr_converter,
            docling_ocr_page_extractor=fake_ocr_extractor,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    assert res["exit_code"] == 0
    run_json = json.loads((Path(res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json["extraction"]["extractor"] == "docling_tableformer_accurate_tesseract_ocr"
    assert run_json["extraction"]["do_ocr"] is True
    assert run_json["extraction"]["ocr_engine"] == "tesseract_cli"
    assert run_json["extraction"]["tesseract_version"] == "tesseract 5.4.0"
    assert run_json["extraction"]["ocr_lang"] == ["eng"]
    assert run_json["extraction"]["ocr_invoked_page_count"] == 1
    assert run_json["extraction"]["usable_pages"] == 2
    assert run_json["extraction"]["docling_artifacts"]["fingerprint_kind"] == "sha256_tree_content_v1"
    assert len(run_json["extraction"]["docling_artifacts_sha256"]) == 64
    index_rec = json.loads(
        (Path(res["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert index_rec["extraction"]["docling_artifacts_sha256"] == run_json["extraction"]["docling_artifacts_sha256"]
    assert run_json["configuration_sha256"] != ExperimentConfig(
        execution_path="coordinator", reader="text", e3="native_docling"
    ).record()["configuration_sha256"]

    # 3. Formal failure handling: blocked reader preserves partial evidence and exits 1.
    def blocked_reader(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return {"model": "qwen3:4b", "prompt": question, "status": "blocked", "error": "timeout"}

    blocked = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        artifacts_path=models_dir,
        output_root=tmp_path / "out_blocked",
        cache_dir=tmp_path / "cache_ok",
        deps=CoordinatorDependencies(
            text_reader=blocked_reader,
            docling_ocr_converter_factory=fake_ocr_converter,
            docling_ocr_page_extractor=fake_ocr_extractor,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    assert blocked["exit_code"] == 1
    blocked_run = json.loads((Path(blocked["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert blocked_run["blocked_case_id"] == "Q01"
    assert blocked_run["exit_code"] == 1


def test_e3b_cache_invalidates_when_docling_artifact_content_changes_at_same_path(tmp_path):
    from src.evaluation.coordinator_adapters import extract_pages_docling_tesseract_ocr
    from src.finance.docling_compare import resolve_docling_artifacts_identity

    input_dir, manifest_path, _manifest_sha = _make_external_pack(
        tmp_path,
        pages_by_doc={"doc1": ["Digital revenue table 120", ""]},
        questions=[{"id": "Q01", "question": "What is revenue?"}],
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ocr_sha = _mock_ocr_sha(input_dir)
    cache_dir = tmp_path / "e3b_cache"

    artifacts_dir = tmp_path / "docling_models"
    artifacts_dir.mkdir()
    (artifacts_dir / "config.json").write_text('{"mode":"accurate"}', encoding="utf-8")
    weights_file = artifacts_dir / "tableformer_accurate.safetensors"
    weights_file.write_bytes(b"artifact-bytes-v1")

    extractor_calls: list[int] = []

    def fake_ocr_converter(
        art_path: Path | None = None, *args: Any, **kwargs: Any
    ) -> tuple[Any, str, dict[str, Any]]:
        art_id = resolve_docling_artifacts_identity(art_path)
        return (
            object(),
            "2.156.0",
            {
                "engine": "tesseract_cli",
                "tesseract_cmd": "tesseract",
                "tesseract_version": "tesseract 5.4.0",
                "lang": ["eng"],
                "mode": "default",
                "scale": 3.0,
                "dpi": 216,
                "tessdata_dir": str(input_dir / "tessdata"),
                "traineddata_path": str(input_dir / "tessdata" / "eng.traineddata"),
                "traineddata_sha256": ocr_sha,
                "docling_artifacts": art_id,
                "docling_artifacts_sha256": art_id["sha256"],
            },
        )

    def fake_ocr_extractor(pdf_path: Path, page_number: int, **kwargs: Any) -> dict[str, Any]:
        extractor_calls.append(page_number)
        text = "| Metric | 2024 |\n| --- | --- |\n| Revenue | 120 |" if page_number == 1 else "| Cash | 450 |"
        return {
            "extractor": "docling_tableformer_accurate_tesseract_ocr",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "seconds": 0.01,
            "docling_version": "2.156.0",
            "tableformer_mode": "accurate",
            "device": "cpu",
            "do_ocr": True,
            "ocr_engine": "tesseract_cli",
            "ocr_lang": ["eng"],
            "ocr_mode": "default",
            "ocr_scale": 3.0,
            "ocr_dpi": 216,
            "tesseract_version": "tesseract 5.4.0",
            "ocr_traineddata_sha256": ocr_sha,
            "ocr_invoked": page_number == 2,
            "ocr_cell_count": 2 if page_number == 2 else 0,
            "total_cell_count": 2,
            "numeric_token_count": 1,
        }

    # 1. Cold extraction records content fingerprint for artifacts_dir.
    _pages1, meta1 = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=cache_dir,
        artifacts_path=artifacts_dir,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert meta1["cache_misses"] == 2 and meta1["cache_hits"] == 0
    assert meta1["docling_artifacts"]["fingerprint_kind"] == "sha256_tree_content_v1"
    first_art_sha = meta1["docling_artifacts_sha256"]
    assert len(extractor_calls) == 2

    # 2. Identical inputs + identical artifacts reuse cache.
    _pages2, meta2 = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=cache_dir,
        artifacts_path=artifacts_dir,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert meta2["cache_hits"] == 2 and meta2["cache_misses"] == 0
    assert len(extractor_calls) == 2

    # 3. Mutate 1 byte of the model artifact at the EXACT SAME path -> cache invalidates!
    weights_file.write_bytes(b"artifact-bytes-v2")
    _pages3, meta3 = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=cache_dir,
        artifacts_path=artifacts_dir,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert meta3["cache_misses"] == 2 and meta3["cache_hits"] == 0
    assert meta3["docling_artifacts_sha256"] != first_art_sha
    assert len(extractor_calls) == 4
    assert len(list(cache_dir.glob("*.json"))) == 2

    # 4. Re-running with the updated artifacts reuses the new cache cleanly.
    _pages4, meta4 = extract_pages_docling_tesseract_ocr(
        manifest["documents"],
        input_dir,
        cache_dir=cache_dir,
        artifacts_path=artifacts_dir,
        expected_ocr_sha256=ocr_sha,
        converter_factory=fake_ocr_converter,
        page_extractor=fake_ocr_extractor,
    )
    assert meta4["cache_hits"] == 2 and meta4["cache_misses"] == 0
    assert len(extractor_calls) == 4


def test_coordinator_cli_help_lists_e3b_and_tesseract_cmd():
    proc = subprocess.run(
        [sys.executable, "-m", "src.evaluation.coordinator", "--help"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "docling_tesseract_ocr" in proc.stdout
    assert "--tesseract-cmd" in proc.stdout
