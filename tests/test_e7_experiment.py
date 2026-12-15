"""CPU-only unit tests for the standalone E7 retrieval experiment CLI."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pymupdf
import pytest

from src.retrieval import bge_m3_retrieval as e7
from src.retrieval import e7_experiment as cli


def _build_fixture(tmp_path):
    pdf_dir = tmp_path / "inputs" / "pdfs"
    tess_dir = tmp_path / "inputs" / "tessdata"
    pdf_dir.mkdir(parents=True)
    tess_dir.mkdir(parents=True)

    pdf_path = pdf_dir / "sample.pdf"
    with pymupdf.open() as pdf:
        for i in range(1, 7):
            text = (
                "BeiGene consolidated results prepared under U.S. GAAP Stock Code 06160. " * 6
                if i == 1
                else f"Operating notes and general disclosures page {i} revenue summary. " * 6
            )
            pdf.new_page().insert_text((30, 30), text)
        pdf.save(pdf_path)

    ocr_path = tess_dir / "eng.traineddata"
    ocr_path.write_bytes(b"ocr-fixture")
    pdf_sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    ocr_sha = hashlib.sha256(ocr_path.read_bytes()).hexdigest()

    suites_dir = tmp_path / "suites"
    suites_dir.mkdir()
    manifest = {
        "expected_total_pages": 6,
        "documents": [
            {
                "id": "sample-doc",
                "issuer": "BeiGene",
                "file": "pdfs/sample.pdf",
                "sha256": pdf_sha,
            }
        ],
        "questions": [
            {"id": "Q01", "question": "Under which accounting standard and stock code?"},
            {"id": "Q21", "question": "What was Tesla automotive revenue?"},
        ],
    }
    (suites_dir / "capstone.json").write_text(json.dumps(manifest), encoding="utf-8")
    ref_questions = tmp_path / "questions.json"
    ref_questions.write_text(
        json.dumps(
            [
                {
                    "id": "Q01",
                    "question": "Under which accounting standard and stock code?",
                    "category": "digital_prose",
                    "expected_page_ids": ["sample-doc::p1"],
                },
                {
                    "id": "Q21",
                    "question": "What was Tesla automotive revenue?",
                    "category": "out_of_scope",
                    "expected_page_ids": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    return suites_dir, ocr_sha, ref_questions


def test_e7_experiment_saves_top5_and_top3_evidence_unloads_bge_and_scores_offline(
    tmp_path, monkeypatch
):
    suites_dir, ocr_sha, ref_questions = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "790764642607" + "0" * 52}]
        },
    )

    embed_calls: list[dict] = []

    def fake_post(url, payload, timeout=300):
        embed_calls.append(payload)
        if payload["input"] == "":
            return {"embeddings": []}
        vectors = []
        for text in payload["input"]:
            if "06160" in text or "accounting standard" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return {"embeddings": vectors}

    monkeypatch.setattr(e7, "post_json", fake_post)

    out_dir = tmp_path / "run_e7"
    cli.run_e7_retrieval(
        input_dir=tmp_path / "inputs",
        suite="capstone",
        top_k=5,
        batch_size=8,
        output_dir=out_dir,
        score_questions_path=ref_questions,
    )

    # Confirm bge-m3 was unloaded exactly once at the end of query embedding (no duplicate unload).
    assert embed_calls[-1]["keep_alive"] == 0
    assert sum(1 for call in embed_calls if call["keep_alive"] == 0) == 1

    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_meta["indexed_page_count"] == 6
    assert run_meta["answer_mode"] == "auto"
    assert run_meta["retrieve_only"] is True
    assert run_meta["strategy"]["dense_bge_m3"]["verified_model"]["model_id"] == "790764642607"
    assert run_meta["strategy"]["dense_bge_m3"]["splitting"]["window_words"] == 450
    assert run_meta["strategy"]["dense_bge_m3"]["splitting"]["overlap_words"] == 64
    assert run_meta["strategy"]["hybrid_rrf"]["k"] == 60
    assert run_meta["strategy"]["hybrid_rrf"]["reranker"] is None
    assert set(run_meta["arm_outputs"]) == {"bm25", "dense_bge_m3", "hybrid_rrf"}

    # Check top-5 candidates, top-3 E1..E3 selected_evidence, and answer_mode="auto".
    for arm_name in ("bm25", "dense_bge_m3", "hybrid_rrf"):
        lines = (out_dir / f"{arm_name}.responses.jsonl").read_text(encoding="utf-8").splitlines()
        index_rec, q01, _ = [json.loads(line) for line in lines]
        assert index_rec["type"] == "index"
        assert index_rec["answer_mode"] == "auto"
        assert index_rec["retrieve_only"] is True
        assert q01["answer_mode"] == "auto"
        assert len(q01["candidates"]) == (1 if arm_name == "bm25" else 5)
        assert [ev["id"] for ev in q01["selected_evidence"]] == (
            ["E1"] if arm_name == "bm25" else ["E1", "E2", "E3"]
        )
        assert q01["candidates"][0]["page_id"] == "sample-doc::p1"
        assert q01["selected_evidence"][0]["page_id"] == "sample-doc::p1"

    comparison = json.loads((out_dir / "retrieval-comparison.json").read_text(encoding="utf-8"))
    assert comparison["qa_accuracy"] == "separate_not_measured_here"
    assert comparison["arms"]["bm25"]["experiment_scope"] == "story1_baseline"
    assert comparison["arms"]["dense_bge_m3"]["experiment_scope"] == "story2_integration_experiment"
    assert comparison["arms"]["hybrid_rrf"]["experiment_scope"] == "story2_integration_experiment"
    for arm_name in ("bm25", "dense_bge_m3", "hybrid_rrf"):
        metrics = comparison["arms"][arm_name]["metrics"]
        assert metrics["answerable_count"] == 1
        assert metrics["hit_at_1"] == 1.0
        assert metrics["hit_at_5"] == 1.0
        assert metrics["mrr_at_5"] == 1.0
        assert metrics["complete_target_set_at_5"] == 1.0


def test_e7_experiment_rejects_bad_checksum(tmp_path, monkeypatch):
    suites_dir, _, _ = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", "0" * 64)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="capstone",
            top_k=5,
            output_dir=tmp_path / "fail_run",
        )


def test_e7_experiment_unloads_bge_m3_when_document_embedding_fails_midway(
    tmp_path, monkeypatch
):
    suites_dir, ocr_sha, _ = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "790764642607" + "0" * 52}]
        },
    )

    calls: list[dict] = []

    def fail_second_doc_batch(url, payload, timeout=300):
        calls.append(payload)
        if payload["input"] == "":
            return {"embeddings": []}
        if len(calls) == 2:
            raise OSError("document batch 2 crashed")
        return {"embeddings": [[1.0, 0.0] for _ in payload["input"]]}

    monkeypatch.setattr(e7, "post_json", fail_second_doc_batch)

    with pytest.raises(OSError, match="document batch 2 crashed"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="capstone",
            top_k=5,
            batch_size=2,
            output_dir=tmp_path / "mid_build_fail",
        )

    unload_calls = [c for c in calls if c["keep_alive"] == 0]
    assert unload_calls == [{"model": "bge-m3", "input": "", "keep_alive": 0}]


def test_e7_experiment_unloads_bge_m3_on_error_between_doc_and_query_embedding(
    tmp_path, monkeypatch
):
    suites_dir, ocr_sha, _ = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "790764642607" + "0" * 52}]
        },
    )

    calls: list[dict] = []

    def fake_post(url, payload, timeout=300):
        calls.append(payload)
        if payload["input"] == "":
            return {"embeddings": []}
        return {"embeddings": [[1.0, 0.0] for _ in payload["input"]]}

    monkeypatch.setattr(e7, "post_json", fake_post)
    monkeypatch.setattr(
        e7.DensePageIndex,
        "embed_queries",
        lambda self, *args, **kwargs: (_ for _ in ()).throw(RuntimeError("pre-query failure")),
    )
    # Simulate an exception right before query embedding runs by raising in perf_counter
    # on the call immediately following DensePageIndex.build().
    real_perf = cli.perf_counter
    perf_calls = 0

    def fail_before_queries():
        nonlocal perf_calls
        perf_calls += 1
        if perf_calls == 1:
            raise RuntimeError("between doc and query embedding")
        return real_perf()

    monkeypatch.setattr(cli, "perf_counter", fail_before_queries)

    with pytest.raises(RuntimeError, match="between doc and query embedding"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="capstone",
            top_k=5,
            batch_size=8,
            output_dir=tmp_path / "between_fail",
        )

    unload_calls = [c for c in calls if c["keep_alive"] == 0]
    assert unload_calls == [{"model": "bge-m3", "input": "", "keep_alive": 0}]


def test_e7_runtime_isolation_never_reads_questions_json_until_offline_scoring(
    tmp_path, monkeypatch
):
    suites_dir, ocr_sha, ref_questions = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "790764642607" + "0" * 52}]
        },
    )
    monkeypatch.setattr(
        e7,
        "post_json",
        lambda url, payload, timeout=300: {
            "embeddings": [] if payload["input"] == "" else [[1.0, 0.0] for _ in payload["input"]]
        },
    )

    events: list[str] = []
    original_read_bytes = Path.read_bytes
    original_write_jsonl = cli._write_jsonl

    def tracked_read_bytes(self):
        if self.name == "questions.json":
            events.append("read_questions")
        return original_read_bytes(self)

    def tracked_write_jsonl(path, rows):
        events.append(f"write:{path.name}")
        return original_write_jsonl(path, rows)

    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)
    monkeypatch.setattr(cli, "_write_jsonl", tracked_write_jsonl)

    # 1. Runtime-only run must NEVER touch questions.json.
    cli.run_e7_retrieval(
        input_dir=tmp_path / "inputs",
        suite="capstone",
        top_k=5,
        output_dir=tmp_path / "runtime_only",
        score_questions_path=None,
    )
    assert "read_questions" not in events

    # 2. Offline scoring run may read questions.json ONLY AFTER all 3 arm JSONLs are written.
    events.clear()
    cli.run_e7_retrieval(
        input_dir=tmp_path / "inputs",
        suite="capstone",
        top_k=5,
        output_dir=tmp_path / "with_offline_metrics",
        score_questions_path=ref_questions,
    )
    assert events == [
        "write:bm25.responses.jsonl",
        "write:dense_bge_m3.responses.jsonl",
        "write:hybrid_rrf.responses.jsonl",
        "read_questions",
    ]


def test_e7_rejects_case_combined_with_compute_retrieval_metrics(tmp_path, monkeypatch, capsys):
    suites_dir, ocr_sha, ref_questions = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)

    with pytest.raises(ValueError, match="cannot be combined with --case"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="capstone",
            cases=["Q01"],
            top_k=5,
            output_dir=tmp_path / "invalid_combo",
            score_questions_path=ref_questions,
        )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "e7_experiment",
            "--input-dir",
            str(tmp_path / "inputs"),
            "--case",
            "Q01",
            "--compute-retrieval-metrics",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "cannot be combined with --case" in capsys.readouterr().err


def test_e7_offline_scoring_rejects_changed_question_text_even_with_same_ids_and_targets(
    tmp_path, monkeypatch
):
    suites_dir, ocr_sha, _ = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "790764642607" + "0" * 52}]
        },
    )
    monkeypatch.setattr(
        e7,
        "post_json",
        lambda url, payload, timeout=300: {
            "embeddings": [] if payload["input"] == "" else [[1.0, 0.0] for _ in payload["input"]]
        },
    )

    # Same IDs (Q01, Q21) and same expected_page_ids, but changed question text!
    changed_ref = tmp_path / "changed_questions.json"
    changed_ref.write_text(
        json.dumps(
            [
                {
                    "id": "Q01",
                    "question": "A completely different question from another dataset?",
                    "category": "digital_prose",
                    "expected_page_ids": ["sample-doc::p1"],
                },
                {
                    "id": "Q21",
                    "question": "What was Tesla automotive revenue?",
                    "category": "out_of_scope",
                    "expected_page_ids": [],
                },
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="question"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="capstone",
            top_k=5,
            output_dir=tmp_path / "bad_ref_text",
            score_questions_path=changed_ref,
        )


def test_e7_rejects_unknown_case_mixed_with_valid_case_and_records_manifest_and_git_provenance(
    tmp_path, monkeypatch
):
    suites_dir, ocr_sha, _ = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "790764642607" + "0" * 52}]
        },
    )
    monkeypatch.setattr(
        e7,
        "post_json",
        lambda url, payload, timeout=300: {
            "embeddings": [] if payload["input"] == "" else [[1.0, 0.0] for _ in payload["input"]]
        },
    )

    # Unknown Q99 mixed with valid Q01 must fail rather than silently dropping Q99.
    with pytest.raises(ValueError, match="Unknown"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="capstone",
            cases=["Q01", "Q99"],
            top_k=5,
            output_dir=tmp_path / "bad_case_mix",
        )

    # Valid run records manifest_sha256 in every arm index and formal provenance in run.json.
    out_dir = tmp_path / "prov_run"
    cli.run_e7_retrieval(
        input_dir=tmp_path / "inputs",
        suite="capstone",
        top_k=5,
        output_dir=out_dir,
    )
    run_meta = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    expected_manifest_sha = hashlib.sha256((suites_dir / "capstone.json").read_bytes()).hexdigest()
    assert run_meta["manifest_sha256"] == expected_manifest_sha
    assert "git" in run_meta and "commit" in run_meta["git"] and "dirty" in run_meta["git"]
    assert "runner_sha256" in run_meta
    assert run_meta["dataset_identity"]["manifest_sha256"] == expected_manifest_sha
    for arm_name in ("bm25", "dense_bge_m3", "hybrid_rrf"):
        index_rec = json.loads(
            (out_dir / f"{arm_name}.responses.jsonl").read_text(encoding="utf-8").splitlines()[0]
        )
        assert index_rec["manifest_sha256"] == expected_manifest_sha


def test_e7_blocks_out_of_range_scoring_pages_and_supports_external_manifest(tmp_path, monkeypatch):
    suites_dir, ocr_sha, _ = _build_fixture(tmp_path)
    monkeypatch.setattr(cli, "OCR_SHA256", ocr_sha)
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "790764642607" + "0" * 52}]
        },
    )
    monkeypatch.setattr(
        e7,
        "post_json",
        lambda url, payload, timeout=300: {
            "embeddings": [] if payload["input"] == "" else [[1.0, 0.0] for _ in payload["input"]]
        },
    )

    manifest_path = suites_dir / "capstone.json"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    # 1. External manifest run succeeds with matching digest.
    out_ext = tmp_path / "ext_ok"
    cli.run_e7_retrieval(
        input_dir=tmp_path / "inputs",
        suite="external",
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        top_k=5,
        output_dir=out_ext,
    )
    run_meta = json.loads((out_ext / "run.json").read_text(encoding="utf-8"))
    assert run_meta["suite"] == "external"
    assert run_meta["manifest_sha256"] == manifest_sha

    # 2. Mismatched manifest_sha256 is rejected immediately.
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="external",
            manifest_path=manifest_path,
            manifest_sha256="0" * 64,
            top_k=5,
            output_dir=tmp_path / "ext_bad",
        )

    # 3. Out-of-range expected_page_ids (sample-doc has 6 pages, p99 is invalid) blocks offline scoring.
    bad_pages_ref = tmp_path / "bad_pages_questions.json"
    bad_pages_ref.write_text(
        json.dumps(
            [
                {
                    "id": "Q01",
                    "question": "Under which accounting standard and stock code?",
                    "category": "digital_prose",
                    "expected_page_ids": ["sample-doc::p99"],
                },
                {
                    "id": "Q21",
                    "question": "What was Tesla automotive revenue?",
                    "category": "out_of_scope",
                    "expected_page_ids": [],
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside indexed documents"):
        cli.run_e7_retrieval(
            input_dir=tmp_path / "inputs",
            suite="external",
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha,
            top_k=5,
            output_dir=tmp_path / "ext_bad_pages",
            score_questions_path=bad_pages_ref,
        )
