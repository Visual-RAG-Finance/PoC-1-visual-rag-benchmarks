"""Phase 5.5 CPU-only integration tests for the merged Phase 5.4 coordinator.

Covers:
- E1-E7 combinations (full stack, E6+E7 combined, independent E4/E5, independent E1/E2/E6)
- Evidence identity & provenance invariants across all stages
- Invalid inputs, preflight rejections, and formal vs diagnostic failure handling
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from src.core.experiment_config import ExperimentConfig
from src.evaluation.coordinator import CoordinatorDependencies, run_experiment
from src.evaluation.coordinator_types import EvidenceSet, PageEvidence, SelectedEvidencePage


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


def _build_pack(
    tmp_path: Path,
    *,
    pages_by_doc: dict[str, list[str]] | None = None,
    questions: list[dict[str, Any]] | None = None,
) -> tuple[Path, Path, str, str]:
    input_dir = tmp_path / "pack"
    tessdata_dir = input_dir / "tessdata"
    tessdata_dir.mkdir(parents=True, exist_ok=True)
    ocr_bytes = b"phase55-mock-traineddata"
    (tessdata_dir / "eng.traineddata").write_bytes(ocr_bytes)
    ocr_sha = hashlib.sha256(ocr_bytes).hexdigest()

    if pages_by_doc is None:
        pages_by_doc = {
            "alpha_fy2024": [
                (
                    "Alpha Corp Consolidated Statement of Operations (in USD millions)\n"
                    "Total consolidated revenue increased across North America and Europe for fiscal year ended December 31.\n"
                    "Revenue 2023: 100\n"
                    "Revenue 2024: 120\n"
                    "Operating income 2024: 35 and net income 2024: 30 with recurring enterprise subscriptions."
                ),
                (
                    "Alpha Corp Balance Sheet (in USD millions)\n"
                    "Total Assets 2024: 500 and Cash and Equivalents 2024: 80 across operating subsidiaries."
                ),
                (
                    "Alpha Corp Cash Flow Statement (in USD millions)\n"
                    "Operating Cash Flow 2024: 45 and Capital Expenditures 2024: (15) for facility upgrades."
                ),
            ],
            "beta_fy2024": [
                (
                    "Beta Corp Annual Financial Summary (in USD millions)\n"
                    "Consolidated Revenue 2024: 250 and Operating Profit 2024: 50 across global retail channels."
                ),
                (
                    "Beta Corp Supplemental Footnotes and Segment Disclosures\n"
                    "Additional accounting policy notes covering leases, tax contingencies, and debt maturities."
                ),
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
                "issuer": doc_id.split("_")[0].title(),
                "file": rel,
                "sha256": digest,
            }
        )
        total_pages += len(texts)

    if questions is None:
        questions = [
            {"id": "Q01", "question": "Calculate Alpha Corp revenue percentage change from 2023 to 2024."},
            {"id": "Q02", "question": "What was Beta Corp's revenue in 2024?"},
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


def _read_jsonl(run_dir: str | Path) -> list[dict[str, Any]]:
    lines = (Path(run_dir) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _ok_text_reader(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "model": "qwen3:4b",
        "prompt": f"TEXT PROMPT: {question}",
        "evidence_sha256": {f"E{i}": f"txt{i}" for i, _ in enumerate(candidates, start=1)},
        "request_options": {"temperature": 0, "num_ctx": 8192},
        "raw_response": {
            "message": {
                "content": json.dumps(
                    {"answer": "Alpha Corp revenue was $120 million in 2024.", "evidence_ids": ["E1"]}
                )
            }
        },
        "status": "answered",
        "answer": "Alpha Corp revenue was $120 million in 2024.",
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
        "evidence_sha256": {f"E{i}": f"fullimg{i}" for i, _ in enumerate(candidates, start=1)},
        "request_options": {"temperature": 0, "num_ctx": num_ctx},
        "raw_response": {
            "message": {
                "content": json.dumps(
                    {"answer": "Alpha Corp revenue was $120 million in 2024.", "evidence_ids": ["E1"]}
                )
            }
        },
        "status": "answered",
        "answer": "Alpha Corp revenue was $120 million in 2024.",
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
                "crop_rect_pts": [40.0, 40.0, 520.0, 420.0],
                "image_dpi": dpi,
                "image_sha256": f"crop{i}",
                "fallback_reason": None,
            }
            for i, c in enumerate(candidates, start=1)
        ],
    }


def _valid_e2_pct_change_proposal(_payload: dict[str, Any]) -> dict[str, Any]:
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


# ---------------------------------------------------------------------------
# A. E1-E7 Combinations Matrix
# ---------------------------------------------------------------------------


def test_full_stack_e1_through_e7_executes_all_stages_in_order_without_mutating_reader(tmp_path):
    """Full-stack E1+E2+E3+E4+E5+E6+E7(hybrid_rrf) integration through merged coordinator."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "Calculate Alpha Corp revenue percentage change from 2023 to 2024."}],
    )
    stage_order: list[str] = []

    def fake_docling_converter(_artifacts: Path | None = None) -> tuple[Any, str]:
        stage_order.append("e3_converter")
        return object(), "2.156.0"

    def fake_docling_extract(pdf_path: Path, page_number: int, **kwargs: Any) -> dict[str, Any]:
        stage_order.append(f"e3_extract:{pdf_path.stem}:p{page_number}")
        if pdf_path.stem == "alpha_fy2024" and page_number == 1:
            text = (
                "Alpha Corp Consolidated Statement of Operations (in USD millions)\n"
                "Revenue 2023: 100\n"
                "Revenue 2024: 120\n"
            )
        else:
            text = f"Extracted page {pdf_path.stem} p{page_number} supplemental financial data."
        return {
            "extractor": "docling_tableformer_accurate",
            "text": text,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "seconds": 0.01,
            "docling_version": "2.156.0",
            "tableformer_mode": "accurate",
            "device": "cpu",
        }

    def fake_verify_bge() -> dict[str, Any]:
        stage_order.append("e7_verify_bge_m3")
        return {"model": "bge-m3:latest", "model_id": "790764642607", "verified": True}

    def fake_embed(texts: list[str], *, unload_after: bool = False) -> list[list[float]]:
        stage_order.append("e7_embed")
        return [[1.0, 0.0] if "Alpha" in t else [0.0, 1.0] for t in texts]

    def fake_unload() -> None:
        stage_order.append("e7_unload")

    def fake_router(
        question: str,
        candidates: list[dict[str, Any]],
        documents: dict[str, Path],
        *,
        use_crops: bool = True,
        image_num_ctx: int = 16384,
        dpi: int = 160,
        save_images_dir: Path | None = None,
    ) -> dict[str, Any]:
        stage_order.append(f"e5_route:use_crops={use_crops}")
        base = _ok_crop_reader(question, candidates, documents, num_ctx=image_num_ctx, dpi=dpi)
        return {
            **base,
            "routing_decision": {
                "initial_route": "text",
                "pre_read_route": "vision",
                "final_route": "vision",
                "escalated_after_text": False,
                "execution_failed": False,
                "final_vision_strategy": "auto_crop" if use_crops else "full_page_crops_disabled",
                "reasons": ["visual_question_cue", "visual_region_detected"],
            },
        }

    def fake_e2(payload: dict[str, Any]) -> dict[str, Any]:
        stage_order.append("e2_proposal")
        return _valid_e2_pct_change_proposal(payload)

    def fake_e6(
        question: str,
        reply: str | dict[str, Any],
        evidence: dict[str, dict[str, Any]],
        *,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        stage_order.append("e6_verify")
        return {
            "disposition": "supported",
            "citation_id_validity": {"status": "valid", "citations": [{"source": "alpha_fy2024", "page": 1}]},
            "claim_support": {
                "status": "supported",
                "needs_human_review": False,
                "review_reasons": [],
                "signals": {},
                "llm_assessment": {"status": "ok", "verdict": "supported", "unsupported_claims": []},
            },
            "needs_human_review": False,
        }

    config = ExperimentConfig(
        execution_path="coordinator",
        reader="auto",
        e1="observe",
        e2="automatic",
        e3="native_docling",
        e4="crop_replacement",
        e5="selective_text_first",
        e6="observe",
        e7="hybrid_rrf",
    )
    res = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        cache_dir=tmp_path / "e3_cache",
        deps=CoordinatorDependencies(
            docling_converter_factory=fake_docling_converter,
            docling_page_extractor=fake_docling_extract,
            bge_m3_verifier=fake_verify_bge,
            bge_m3_embedder=fake_embed,
            bge_m3_unloader=fake_unload,
            router=fake_router,
            e2_proposal_caller=fake_e2,
            e6_verifier_fn=fake_e6,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )

    assert res["exit_code"] == 0
    # Strict stage ordering: E3 extraction -> E7 embed & unload -> E5/E4 read -> E2 calc -> E6 observe
    assert stage_order.index("e7_unload") < stage_order.index("e5_route:use_crops=True")
    assert stage_order.index("e5_route:use_crops=True") < stage_order.index("e2_proposal")
    assert stage_order.index("e2_proposal") < stage_order.index("e6_verify")

    queries = [r for r in _read_jsonl(res["run_dir"]) if r["type"] == "query"]
    q = queries[0]
    assert q["reader_result"]["e4_exercised"] is True
    assert q["reader_result"]["answer"] == "Alpha Corp revenue was $120 million in 2024."
    assert q["final_answer_source"] == "e2"
    assert q["final_answer"] == "20.00%"
    assert {(o["subject_id"], o["checker"]) for o in q["observations"]} == {
        ("reader", "e1"),
        ("reader", "e6"),
        ("e2_candidate", "e1"),
        ("e2_candidate", "e6"),
    }


@pytest.mark.parametrize("e7_mode", ["dense_bge_m3", "hybrid_rrf"])
def test_combined_e6_and_e7_uses_real_claim_verifier_contract_and_unloads_bge_m3(
    tmp_path, monkeypatch, e7_mode
):
    """Combined E6 + E7 integration using real claim_verifier.verify_response (mocking only Ollama HTTP)."""
    import src.retrieval.claim_verifier as cv

    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "What was Alpha Corp's revenue in 2024?"}],
    )
    events: list[str] = []

    monkeypatch.setattr(
        cv,
        "post_chat",
        lambda _payload: (
            events.append("e6_llm_post_chat")
            or {
                "message": {
                    "content": json.dumps(
                        {
                            "verdict": "supported",
                            "unsupported_claims": [],
                            "reason": "Revenue 2024: 120 in USD millions appears on E1.",
                        }
                    )
                }
            }
        ),
    )

    config = ExperimentConfig(
        execution_path="coordinator",
        reader="text",
        e6="observe",
        e7=e7_mode,
    )
    res = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=lambda q, c: (events.append("reader") or _ok_text_reader(q, c)),
            bge_m3_verifier=lambda: (
                events.append("bge_verify")
                or {"model": "bge-m3:latest", "model_id": "790764642607", "verified": True}
            ),
            bge_m3_embedder=lambda texts, unload_after=False: (
                events.append("bge_embed")
                or [[1.0, 0.0] if "Alpha" in t else [0.0, 1.0] for t in texts]
            ),
            bge_m3_unloader=lambda: events.append("bge_unload"),
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )

    assert res["exit_code"] == 0
    assert events.index("bge_unload") < events.index("reader") < events.index("e6_llm_post_chat")

    queries = [r for r in _read_jsonl(res["run_dir"]) if r["type"] == "query"]
    q = queries[0]
    assert len(q["ranks"]) == 5
    assert [p["evidence_id"] for p in q["evidence_set"]["pages"]] == ["E1", "E2", "E3"]
    assert q["evidence_set"]["pages"][0]["canonical_page_id"] == "alpha_fy2024::p1"
    assert len(q["observations"]) == 1
    e6_obs = q["observations"][0]
    assert e6_obs["checker"] == "e6"
    assert e6_obs["citation_protocol_status"] == "valid"
    assert e6_obs["verdict"] == "supported"
    assert e6_obs["claim_level_coverage"] == "unavailable"
    assert e6_obs["claim_counts"] is None


def test_independent_e1_e2_e4_e5_e6_switches_stay_isolated(tmp_path):
    """Verify independent ablations: E2 without E1/E6, E1 without E6, and E4 independently of E5."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "Calculate Alpha Corp revenue percentage change from 2023 to 2024."}],
    )

    # 1. E2 alone (E1 off, E6 off)
    res_e2 = run_experiment(
        config=ExperimentConfig(execution_path="coordinator", reader="text", e2="automatic"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_e2",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e2_proposal_caller=_valid_e2_pct_change_proposal,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    q_e2 = [r for r in _read_jsonl(res_e2["run_dir"]) if r["type"] == "query"][0]
    assert q_e2["final_answer_source"] == "e2"
    assert q_e2["observations"] == []

    # 2. E1 alone (E6 off)
    res_e1 = run_experiment(
        config=ExperimentConfig(execution_path="coordinator", reader="text", e1="observe"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_e1",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    q_e1 = [r for r in _read_jsonl(res_e1["run_dir"]) if r["type"] == "query"][0]
    assert [o["checker"] for o in q_e1["observations"]] == ["e1"]

    # 3. Forced image full_page (E4 off, E5 off) vs crop_replacement (E4 on, E5 off)
    res_full = run_experiment(
        config=ExperimentConfig(execution_path="coordinator", reader="image", e4="full_page"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_full",
        deps=CoordinatorDependencies(
            image_reader=_ok_image_reader,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    q_full = [r for r in _read_jsonl(res_full["run_dir"]) if r["type"] == "query"][0]
    assert q_full["reader_result"]["e4_exercised"] is False
    assert q_full["reader_result"]["crops"][0]["mode"] == "full_page"

    res_crop = run_experiment(
        config=ExperimentConfig(execution_path="coordinator", reader="image", e4="crop_replacement"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_crop",
        deps=CoordinatorDependencies(
            crop_reader=_ok_crop_reader,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    q_crop = [r for r in _read_jsonl(res_crop["run_dir"]) if r["type"] == "query"][0]
    assert q_crop["reader_result"]["e4_exercised"] is True
    assert q_crop["reader_result"]["crops"][0]["mode"] == "auto_crop"


# ---------------------------------------------------------------------------
# B. Evidence Identity & Provenance Invariants
# ---------------------------------------------------------------------------


def test_evidence_set_rejects_duplicate_ids_and_duplicate_source_pages():
    page_a = PageEvidence(
        canonical_page_id="doc::p1",
        source="doc",
        page=1,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body="hello",
        body_sha256=hashlib.sha256(b"hello").hexdigest(),
        pdf_sha256="a" * 64,
    )
    page_b = PageEvidence(
        canonical_page_id="doc::p2",
        source="doc",
        page=2,
        extraction_method="pymupdf_tesseract",
        extraction_version="2.2",
        route_hint="text",
        body="world",
        body_sha256=hashlib.sha256(b"world").hexdigest(),
        pdf_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="Duplicate evidence_id"):
        EvidenceSet(
            pages=(
                SelectedEvidencePage(evidence_id="E1", page=page_a),
                SelectedEvidencePage(evidence_id="E1", page=page_b),
            )
        )
    with pytest.raises(ValueError, match="Duplicate source/page"):
        EvidenceSet(
            pages=(
                SelectedEvidencePage(evidence_id="E1", page=page_a),
                SelectedEvidencePage(evidence_id="E2", page=page_a),
            )
        )


def test_evidence_identity_and_hashes_preserved_identically_across_all_stages(tmp_path):
    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(
        tmp_path,
        questions=[{"id": "Q01", "question": "Calculate Alpha Corp revenue percentage change from 2023 to 2024."}],
    )
    config = ExperimentConfig(
        execution_path="coordinator",
        reader="text",
        e1="observe",
        e2="automatic",
    )
    res = run_experiment(
        config=config,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e2_proposal_caller=_valid_e2_pct_change_proposal,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )

    run_json = json.loads((Path(res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json["manifest_sha256"] == manifest_sha
    assert run_json["configuration_sha256"] == config.record()["configuration_sha256"]
    assert run_json["responses_sha256"] == hashlib.sha256(
        (Path(res["run_dir"]) / "responses.jsonl").read_bytes()
    ).hexdigest()

    q = [r for r in _read_jsonl(res["run_dir"]) if r["type"] == "query"][0]
    ev_map = q["evidence_set"]["id_map"]
    e1_meta = q["evidence_set"]["pages"][0]
    assert ev_map["E1"] == e1_meta["canonical_page_id"] == "alpha_fy2024::p1"

    # Stage 4, Stage 5, and Stage 6 all resolve to the exact same canonical source/page.
    assert q["reader_result"]["citations"][0] == {"source": "alpha_fy2024", "page": 1}
    assert q["calculation_result"]["citations"][0] == {
        "evidence_id": "E1",
        "source": "alpha_fy2024",
        "page": 1,
    }
    for obs in q["observations"]:
        assert obs["evidence_refs"][0]["canonical_page_id"] == "alpha_fy2024::p1"
        assert obs["evidence_refs"][0]["body_sha256"] == e1_meta["body_sha256"]


# ---------------------------------------------------------------------------
# C. Invalid Inputs & Failure Handling (Phase 5.2 Section 4)
# ---------------------------------------------------------------------------


def test_preflight_blocks_bad_manifest_digest_unknown_case_and_missing_bge_m3(tmp_path):
    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(tmp_path)
    cfg = ExperimentConfig(execution_path="coordinator", reader="text")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_experiment(
            config=cfg,
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256="0" * 64,
            output_root=tmp_path / "out",
            deps=CoordinatorDependencies(expected_ocr_sha256=ocr_sha, require_clean_git=False),
        )

    with pytest.raises(ValueError, match="Unknown case IDs"):
        run_experiment(
            config=cfg,
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            cases=["Q99"],
            output_root=tmp_path / "out",
            deps=CoordinatorDependencies(expected_ocr_sha256=ocr_sha, require_clean_git=False),
        )

    cfg_e7 = ExperimentConfig(execution_path="coordinator", reader="text", e7="dense_bge_m3")
    with pytest.raises(ValueError, match="bge-m3.*not installed"):
        run_experiment(
            config=cfg_e7,
            suite="external",
            input_dir=input_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            output_root=tmp_path / "out",
            deps=CoordinatorDependencies(
                bge_m3_verifier=lambda: (_ for _ in ()).throw(
                    ValueError("Required local Ollama model 'bge-m3' is not installed.")
                ),
                expected_ocr_sha256=ocr_sha,
                require_clean_git=False,
            ),
        )


def test_e2_transport_failure_stops_even_in_diagnostic_continue_observers_mode(tmp_path):
    """Phase 5.2 Section 4: diagnostic continue_observers cannot relax reader/calculator stop rules."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(tmp_path)
    calls = 0

    def failing_e2(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        raise OSError("Ollama connection reset during E2 proposal")

    diag_cfg = ExperimentConfig(
        execution_path="coordinator",
        reader="text",
        e1="observe",
        e2="automatic",
        run_kind="diagnostic",
        observer_failure_policy="continue_observers",
    )
    res = run_experiment(
        config=diag_cfg,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e2_proposal_caller=failing_e2,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )

    assert res["exit_code"] == 1
    assert calls == 1  # Stopped on Q01; Q02 never executed!
    run_json = json.loads((Path(res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert run_json["blocked_case_id"] == "Q01"
    assert run_json["completed_case_ids"] == []
    q = [r for r in _read_jsonl(res["run_dir"]) if r["type"] == "query"][0]
    assert q["execution_status"] == "blocked"
    assert q["calculation_status"] == "blocked"
    assert q["answer_status"] == "answered"  # Reader answer preserved separately!


def test_malformed_e2_proposal_and_not_covered_refusal_preserve_separate_statuses(tmp_path):
    """Distinct execution_status, answer_status, calculation_status, verification_status."""
    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(
        tmp_path,
        questions=[
            {"id": "Q01", "question": "Calculate Alpha Corp revenue change."},
            {"id": "Q02", "question": "What was Tesla's revenue in 2024?"},
        ],
    )
    reader_calls = 0

    def mixed_reader(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal reader_calls
        reader_calls += 1
        if reader_calls == 1:
            return _ok_text_reader(question, candidates)
        return {
            "model": "qwen3:4b",
            "prompt": f"TEXT PROMPT: {question}",
            "evidence_sha256": {"E1": "txt1"},
            "raw_response": {
                "message": {"content": json.dumps({"answer": "NOT_COVERED", "evidence_ids": []})}
            },
            "status": "NOT_COVERED",
            "answer": "NOT_COVERED",
            "evidence_ids": [],
            "citations": [],
            "request_seconds": 0.01,
        }

    e2_calls = 0

    def e2_caller(_payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal e2_calls
        e2_calls += 1
        if e2_calls == 1:
            return {"message": {"content": "not valid json {{"}}
        return {"message": {"content": json.dumps({"is_calculation": False, "operation": None, "operands": []})}}

    cfg = ExperimentConfig(execution_path="coordinator", reader="text", e2="automatic")
    res = run_experiment(
        config=cfg,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out",
        deps=CoordinatorDependencies(
            text_reader=mixed_reader,
            e2_proposal_caller=e2_caller,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )

    assert res["exit_code"] == 0
    queries = [r for r in _read_jsonl(res["run_dir"]) if r["type"] == "query"]

    # Q01: malformed E2 proposal -> execution_status="ok", calculation_status="abstention", NOT NOT_COVERED
    assert queries[0]["execution_status"] == "ok"
    assert queries[0]["answer_status"] == "answered"
    assert queries[0]["calculation_status"] == "abstention"
    assert queries[0]["final_answer_source"] == "e2_abstention"
    assert queries[0]["reader_result"]["answer"] == "Alpha Corp revenue was $120 million in 2024."

    # Q02: genuine NOT_COVERED refusal -> preserved verbatim with exit_code=0
    assert queries[1]["execution_status"] == "ok"
    assert queries[1]["answer_status"] == "NOT_COVERED"
    assert queries[1]["calculation_status"] == "non_calculation"
    assert queries[1]["final_answer_source"] == "reader"
    assert queries[1]["final_answer"] == "NOT_COVERED"


def test_e1_observer_exception_stops_formal_run_but_continues_in_diagnostic_mode(tmp_path):
    input_dir, manifest_path, manifest_sha, ocr_sha = _build_pack(tmp_path)

    def crashing_e1(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Unexpected E1 validator crash")

    formal_res = run_experiment(
        config=ExperimentConfig(execution_path="coordinator", reader="text", e1="observe", run_kind="formal"),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_formal",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e1_validator_fn=crashing_e1,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    assert formal_res["exit_code"] == 1
    formal_run = json.loads((Path(formal_res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert formal_run["blocked_case_id"] == "Q01"
    assert formal_run["completed_case_ids"] == []

    diag_res = run_experiment(
        config=ExperimentConfig(
            execution_path="coordinator",
            reader="text",
            e1="observe",
            run_kind="diagnostic",
            observer_failure_policy="continue_observers",
        ),
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_diag",
        deps=CoordinatorDependencies(
            text_reader=_ok_text_reader,
            e1_validator_fn=crashing_e1,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )
    assert diag_res["exit_code"] == 0
    diag_run = json.loads((Path(diag_res["run_dir"]) / "run.json").read_text(encoding="utf-8"))
    assert diag_run["completed_case_ids"] == ["Q01", "Q02"]
    assert diag_run["observer_failure_count"] == 2
