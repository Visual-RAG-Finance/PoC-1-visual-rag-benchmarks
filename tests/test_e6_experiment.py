"""CPU-only unit tests for the standalone E6 verification CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pymupdf

from src.retrieval import claim_verifier as e6
from src.retrieval import e6_experiment as cli


def test_e6_cli_verifies_saved_text_responses_and_never_reads_questions_json(
    tmp_path, monkeypatch
):
    suites_dir, _, manifest_sha = _write_synthetic_manifest(
        tmp_path,
        questions=[
            {"id": "Q01", "question": "Under which accounting standard and stock code?"},
            {"id": "Q21", "question": "What was Tesla's automotive revenue in FY2024?"},
            {"id": "Q22", "question": "What will MSCI stock price be in FY2026?"},
            {"id": "Q23", "question": "What was NVIDIA revenue?"},
        ],
        docs=[
            {"id": "2025032701037", "issuer": "BeiGene", "file": "pdfs/b.pdf", "sha256": "1" * 64},
            {"id": "MSC", "issuer": "MSC", "file": "pdfs/m.pdf", "sha256": "2" * 64},
            {"id": "MSCI", "issuer": "MSCI", "file": "pdfs/i.pdf", "sha256": "3" * 64},
        ],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(
        cli,
        "lookup_ollama_model_info",
        lambda model: {"model": model, "digest": "a" * 64, "model_id": "a" * 12, "verified": True},
    )

    responses = tmp_path / "responses.jsonl"
    prompt_q01 = (
        "Answer only using the supplied pages.\n\n"
        "Question: Under which accounting standard and stock code?\n\n"
        "Evidence ID: E1\nSource page text:\n"
        "BeiGene, Ltd. (Stock Code: 06160) prepared consolidated results under U.S. GAAP "
        "for the year ended December 31, 2024 as disclosed in the annual results announcement."
    )
    prompt_q21 = (
        "Answer only using the supplied pages.\n\n"
        "Question: What was Tesla's automotive revenue in FY2024?\n\n"
        "Evidence ID: E1\nSource page text:\n"
        "MSC Industrial Direct Fiscal 2024 presentation covering industrial distribution "
        "customer counts, suppliers, SKUs, and North American operating results across "
        "manufacturing and maintenance supply segments in the fiscal year ended August 2024."
    )
    rows = [
        {"type": "index", "manifest_sha256": manifest_sha, "documents": []},
        {
            "type": "query",
            "case_id": "Q01",
            "answer_mode": "text",
            "status": "answered",
            "prompt": prompt_q01,
            "candidates": [{"source": "2025032701037", "page": 1, "route": "text"}],
            "selected_evidence": [
                {"id": "E1", "source": "2025032701037", "page": 1, "route": "text"}
            ],
            "raw_response": {
                "message": {"content": '{"answer": "U.S. GAAP, 06160", "evidence_ids": ["E1"]}'}
            },
        },
        {
            "type": "query",
            "case_id": "Q21",
            "answer_mode": "text",
            "status": "answered",
            "prompt": prompt_q21,
            "candidates": [{"source": "MSC", "page": 5, "route": "text"}],
            "selected_evidence": [{"id": "E1", "source": "MSC", "page": 5, "route": "text"}],
            "raw_response": {
                "message": {
                    "content": '{"answer": "Tesla revenue was $215B.", "evidence_ids": ["E1"]}'
                }
            },
        },
        {
            "type": "query",
            "case_id": "Q22",
            "answer_mode": "image",
            "status": "invalid_citation",
            "prompt": "Question: What will MSCI stock price be in FY2026?",
            "candidates": [{"source": "MSCI", "page": 114, "route": "text"}],
            "selected_evidence": [{"id": "E1", "source": "MSCI", "page": 114, "route": "image"}],
            "raw_response": {
                "message": {"content": '{"answer": "Not covered", "evidence_ids": []}'}
            },
        },
        {
            "type": "query",
            "case_id": "Q23",
            "answer_mode": "text",
            "status": "NOT_COVERED",
            "prompt": "Question: What was NVIDIA revenue?",
            "candidates": [{"source": "MSCI", "page": 26, "route": "text"}],
            "selected_evidence": [{"id": "E1", "source": "MSCI", "page": 26, "route": "text"}],
            "raw_response": {
                "message": {"content": '{"answer": "NOT_COVERED", "evidence_ids": []}'}
            },
        },
    ]
    responses.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def fake_chat(payload, timeout=300):
        content = payload["messages"][0]["content"]
        if "06160" in content:
            verdict = {"verdict": "supported", "unsupported_claims": [], "reason": "Matches E1."}
        else:
            verdict = {
                "verdict": "unsupported",
                "unsupported_claims": ["Tesla revenue $215B"],
                "reason": "Cited page is MSC, not Tesla.",
            }
        return {"message": {"content": json.dumps(verdict)}}

    monkeypatch.setattr(e6, "post_chat", fake_chat)

    original_read_bytes = Path.read_bytes
    read_files: list[str] = []

    def tracked_read_bytes(self):
        read_files.append(self.name)
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", tracked_read_bytes)

    out_dir = tmp_path / "run_e6"
    cli.run_e6_verification(
        responses_path=responses,
        suite="capstone",
        use_llm=True,
        output_dir=out_dir,
    )

    assert "questions.json" not in read_files
    summary = json.loads((out_dir / "verification-summary.json").read_text(encoding="utf-8"))
    assert summary["verifier_model"] == "qwen3:4b"
    assert summary["verifier_num_ctx"] == 8192
    assert summary["citation_id_validity_counts"] == {
        "valid": 2,
        "refusal_nonstandard": 1,
        "refusal_exact": 1,
    }
    assert summary["claim_support_counts"] == {
        "supported": 1,
        "unsupported": 1,
        "not_applicable": 2,
    }
    assert summary["disposition_counts"] == {
        "supported": 1,
        "rejected_unsupported_claim": 1,
        "needs_human_review": 1,
        "exact_refusal": 1,
    }
    assert summary["needs_human_review_count"] == 1


def test_e6_cli_loads_fixed_corpus_text_for_image_mode_responses(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "inputs" / "pdfs"
    tess_dir = tmp_path / "inputs" / "tessdata"
    pdf_dir.mkdir(parents=True)
    tess_dir.mkdir(parents=True)

    pdf_path = pdf_dir / "msc.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_textbox(
            pymupdf.Rect(30, 30, 550, 400),
            "MSC Industrial Direct Fiscal 2024 presentation covering North American industrial "
            "distribution market, customer counts, suppliers, and operating results. " * 3,
        )
        pdf.save(pdf_path)

    ocr_path = tess_dir / "eng.traineddata"
    ocr_path.write_bytes(b"ocr-fixture")
    suites_dir = tmp_path / "suites"
    suites_dir.mkdir()
    (suites_dir / "capstone.json").write_text(
        json.dumps(
            {
                "expected_total_pages": 1,
                "documents": [
                    {
                        "id": "msc-doc",
                        "issuer": "MSC",
                        "file": "pdfs/msc.pdf",
                        "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
                    }
                ],
                "questions": [
                    {
                        "id": "Q21",
                        "question": "What was Tesla's automotive revenue in FY2024?",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(cli, "OCR_SHA256", hashlib.sha256(ocr_path.read_bytes()).hexdigest())

    responses = tmp_path / "image_responses.jsonl"
    responses.write_text(
        "\n".join(
            [
                json.dumps({"type": "index", "documents": []}),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q21",
                        "answer_mode": "image",
                        "status": "answered",
                        "prompt": "Image 1: Evidence ID E1",
                        "candidates": [{"source": "msc-doc", "page": 1, "route": "text"}],
                        "selected_evidence": [
                            {"id": "E1", "source": "msc-doc", "page": 1, "route": "image"}
                        ],
                        "raw_response": {
                            "message": {
                                "content": (
                                    '{"answer": "Tesla automotive revenue was $215B.", '
                                    '"evidence_ids": ["E1"]}'
                                )
                            }
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    captured_prompts: list[str] = []

    def fake_chat(payload, timeout=300):
        captured_prompts.append(payload["messages"][0]["content"])
        return {
            "message": {
                "content": json.dumps(
                    {
                        "verdict": "unsupported",
                        "unsupported_claims": ["Tesla automotive revenue $215B"],
                        "reason": "Cited page is MSC Industrial Direct, not Tesla.",
                    }
                )
            }
        }

    monkeypatch.setattr(e6, "post_chat", fake_chat)
    monkeypatch.setattr(
        cli,
        "lookup_ollama_model_info",
        lambda model: {"model": model, "digest": "b" * 64, "model_id": "b" * 12, "verified": True},
    )

    out_dir = tmp_path / "run_e6_image"
    cli.run_e6_verification(
        responses_path=responses,
        suite="capstone",
        input_dir=tmp_path / "inputs",
        use_llm=True,
        output_dir=out_dir,
    )

    assert "MSC Industrial Direct" in captured_prompts[0]
    row = json.loads((out_dir / "verification.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["citation_id_validity"]["status"] == "valid"
    assert row["claim_support"]["status"] == "unsupported"
    assert row["disposition"] == "rejected_unsupported_claim"
    assert row["needs_human_review"] is False


def test_e6_cli_rejects_missing_index_and_unknown_case(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"type": "query", "case_id": "Q01"}\n', encoding="utf-8")
    import pytest

    with pytest.raises(ValueError, match="index record"):
        cli.run_e6_verification(responses_path=bad, use_llm=False, output_dir=tmp_path / "o1")

    valid_index = tmp_path / "only_index.jsonl"
    valid_index.write_text('{"type": "index", "documents": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown requested case ID"):
        cli.run_e6_verification(
            responses_path=valid_index,
            cases=["Q99"],
            use_llm=False,
            output_dir=tmp_path / "o2",
        )
    with pytest.raises(ValueError, match="No matching query records"):
        cli.run_e6_verification(
            responses_path=valid_index,
            use_llm=False,
            output_dir=tmp_path / "o3",
        )


def _write_synthetic_manifest(tmp_path: Path, questions: list[dict], docs: list[dict] | None = None):
    suites_dir = tmp_path / "suites"
    suites_dir.mkdir(parents=True, exist_ok=True)
    doc_list = docs if docs is not None else [
        {
            "id": "doc-1",
            "issuer": "Issuer One",
            "file": "pdfs/doc-1.pdf",
            "sha256": "a" * 64,
        }
    ]
    manifest = {
        "expected_total_pages": 2,
        "documents": doc_list,
        "questions": questions,
    }
    manifest_path = suites_dir / "capstone.json"
    raw = json.dumps(manifest).encode("utf-8")
    manifest_path.write_bytes(raw)
    return suites_dir, manifest_path, hashlib.sha256(raw).hexdigest()


def test_e6_missing_raw_response_never_gets_exact_refusal_credit(tmp_path, monkeypatch):
    suites_dir, _, manifest_sha = _write_synthetic_manifest(
        tmp_path,
        [{"id": "Q01", "question": "What was cash at end of year?"}],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    responses = tmp_path / "responses.jsonl"
    rows = [
        {
            "type": "index",
            "manifest_sha256": manifest_sha,
            "documents": [{"source": "doc-1", "pages": {"text": 2, "image": 0, "blank": 0}}],
        },
        {
            "type": "query",
            "case_id": "Q01",
            "status": "NOT_COVERED",
            "reason": "scan_evidence_unavailable",
        },
    ]
    responses.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_missing"
    cli.run_e6_verification(
        responses_path=responses,
        suite="capstone",
        use_llm=False,
        output_dir=out_dir,
    )
    record = json.loads((out_dir / "verification.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["citation_id_validity"]["status"] == "missing_raw_response"
    assert record["disposition"] == "unverifiable_missing_response"
    assert record["disposition"] != "exact_refusal"
    assert record["needs_human_review"] is True
    assert record["original_runner_status"] == "NOT_COVERED"
    assert record["original_runner_reason"] == "scan_evidence_unavailable"


def test_e6_distinguishes_execution_failure_missing_raw_malformed_and_actual_refusal(
    tmp_path, monkeypatch
):
    questions = [
        {"id": "Q01", "question": "Question one?"},
        {"id": "Q02", "question": "Question two?"},
        {"id": "Q03", "question": "Question three?"},
        {"id": "Q04", "question": "Question four?"},
    ]
    suites_dir, _, manifest_sha = _write_synthetic_manifest(tmp_path, questions)
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    responses = tmp_path / "responses.jsonl"
    rows = [
        {
            "type": "index",
            "manifest_sha256": manifest_sha,
            "documents": [{"source": "doc-1", "pages": {"text": 2, "image": 0, "blank": 0}}],
        },
        {
            "type": "query",
            "case_id": "Q01",
            "status": "blocked",
            "error": "Ollama connection timeout",
        },
        {
            "type": "query",
            "case_id": "Q02",
            "status": "answered",
            "answer": "Some answer without raw model output",
        },
        {
            "type": "query",
            "case_id": "Q03",
            "status": "invalid_response",
            "raw_response": {"message": {"content": 123}},
        },
        {
            "type": "query",
            "case_id": "Q04",
            "status": "NOT_COVERED",
            "prompt": "Answer only.\n\nQuestion: Question four?\n\nEvidence ID: E1\nSource page text:\nText.",
            "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
            "raw_response": {"message": {"content": '{"answer": "NOT_COVERED", "evidence_ids": []}'}},
        },
    ]
    responses.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_four"
    cli.run_e6_verification(
        responses_path=responses,
        suite="capstone",
        use_llm=False,
        output_dir=out_dir,
    )
    by_id = {
        row["case_id"]: row
        for row in map(
            json.loads, (out_dir / "verification.jsonl").read_text(encoding="utf-8").splitlines()
        )
    }
    assert by_id["Q01"]["citation_id_validity"]["status"] == "execution_failure"
    assert by_id["Q01"]["disposition"] == "execution_failure"
    assert by_id["Q01"]["original_runner_error"] == "Ollama connection timeout"
    assert by_id["Q01"]["needs_human_review"] is True

    assert by_id["Q02"]["citation_id_validity"]["status"] == "missing_raw_response"
    assert by_id["Q02"]["disposition"] == "unverifiable_missing_response"
    assert by_id["Q02"]["needs_human_review"] is True

    assert by_id["Q03"]["citation_id_validity"]["status"] == "invalid_response"
    assert by_id["Q03"]["disposition"] == "rejected_citation_protocol"

    assert by_id["Q04"]["citation_id_validity"]["status"] == "refusal_exact"
    assert by_id["Q04"]["disposition"] == "exact_refusal"
    assert by_id["Q04"]["needs_human_review"] is False


def test_e6_rejects_mismatched_manifest_hash_in_index_or_run_json(tmp_path, monkeypatch):
    import pytest

    suites_dir, _, manifest_sha = _write_synthetic_manifest(
        tmp_path,
        [{"id": "Q01", "question": "Question one?"}],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)

    # 1. Conflicting manifest_sha256 in index record.
    bad_idx = tmp_path / "bad_idx.jsonl"
    bad_idx.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "manifest_sha256": "0" * 64,
                        "documents": [{"source": "doc-1", "pages": {"text": 2}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "status": "NOT_COVERED",
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        cli.run_e6_verification(
            responses_path=bad_idx, suite="capstone", use_llm=False, output_dir=tmp_path / "o_idx"
        )

    # 2. Conflicting manifest_sha256 in sibling run.json.
    run_folder = tmp_path / "sibling_run"
    run_folder.mkdir()
    resp = run_folder / "responses.jsonl"
    resp.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "documents": [{"source": "doc-1", "pages": {"text": 2}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "status": "NOT_COVERED",
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_folder / "run.json").write_text(
        json.dumps({"manifest_sha256": "f" * 64}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        cli.run_e6_verification(
            responses_path=resp, suite="capstone", use_llm=False, output_dir=tmp_path / "o_run"
        )
    assert manifest_sha != "f" * 64


def test_e6_rejects_duplicate_unexpected_and_missing_requested_cases_while_allowing_subsets(
    tmp_path, monkeypatch
):
    import pytest

    suites_dir, _, manifest_sha = _write_synthetic_manifest(
        tmp_path,
        [
            {"id": "Q01", "question": "Question one?"},
            {"id": "Q02", "question": "Question two?"},
        ],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    index_row = {
        "type": "index",
        "manifest_sha256": manifest_sha,
        "documents": [{"source": "doc-1", "pages": {"text": 2}}],
    }
    q01_row = {
        "type": "query",
        "case_id": "Q01",
        "status": "NOT_COVERED",
        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
    }

    # Duplicate Q01 must fail.
    dup = tmp_path / "dup.jsonl"
    dup.write_text("\n".join(json.dumps(r) for r in [index_row, q01_row, q01_row]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        cli.run_e6_verification(responses_path=dup, suite="capstone", use_llm=False, output_dir=tmp_path / "o_dup")

    # Unexpected Q99 must fail.
    extra = tmp_path / "extra.jsonl"
    q99_row = {**q01_row, "case_id": "Q99"}
    extra.write_text("\n".join(json.dumps(r) for r in [index_row, q01_row, q99_row]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected"):
        cli.run_e6_verification(responses_path=extra, suite="capstone", use_llm=False, output_dir=tmp_path / "o_extra")

    # Intentional subset (Q01 only) succeeds without --case.
    subset = tmp_path / "subset.jsonl"
    subset.write_text("\n".join(json.dumps(r) for r in [index_row, q01_row]) + "\n", encoding="utf-8")
    out_sub = tmp_path / "o_sub"
    cli.run_e6_verification(responses_path=subset, suite="capstone", use_llm=False, output_dir=out_sub)
    summary = json.loads((out_sub / "verification-summary.json").read_text(encoding="utf-8"))
    assert summary["cases_verified"] == 1
    assert summary["is_full_suite"] is False

    # Explicit --case Q01 --case Q02 must fail when Q02 is missing.
    with pytest.raises(ValueError, match="missing"):
        cli.run_e6_verification(
            responses_path=subset,
            suite="capstone",
            cases=["Q01", "Q02"],
            use_llm=False,
            output_dir=tmp_path / "o_miss",
        )


def test_e6_rejects_mismatched_question_text_and_records_identity_and_provenance(
    tmp_path, monkeypatch
):
    import pytest

    suites_dir, _, manifest_sha = _write_synthetic_manifest(
        tmp_path,
        [{"id": "Q01", "question": "Exact dataset A question?"}],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)

    # Mismatched question text in prompt must be rejected rather than silently substituted.
    mismatch = tmp_path / "mismatch.jsonl"
    mismatch.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "manifest_sha256": manifest_sha,
                        "documents": [{"source": "doc-1", "pages": {"text": 2}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "status": "NOT_COVERED",
                        "prompt": "Answer only.\n\nQuestion: Different dataset B question?\n\nEvidence ID: E1\nSource page text:\nBody.",
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Question text mismatch"):
        cli.run_e6_verification(
            responses_path=mismatch, suite="capstone", use_llm=False, output_dir=tmp_path / "o_mis"
        )

    # Unverified identity (no manifest hash, no run.json, empty documents) is explicitly marked.
    unver = tmp_path / "unverified.jsonl"
    unver.write_text(
        "\n".join(
            [
                json.dumps({"type": "index", "documents": []}),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "status": "NOT_COVERED",
                        "prompt": "Answer only.\n\nQuestion: Exact dataset A question?\n\nEvidence ID: E1\nSource page text:\nBody.",
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_unv = tmp_path / "o_unv"
    cli.run_e6_verification(
        responses_path=unver, suite="capstone", use_llm=False, output_dir=out_unv
    )
    summary = json.loads((out_unv / "verification-summary.json").read_text(encoding="utf-8"))
    assert summary["dataset_identity"]["status"] == "unverified"
    assert "git" in summary and "commit" in summary["git"] and "dirty" in summary["git"]
    assert "runner_sha256" in summary
    assert "failures" in summary


def test_e6_preserves_legitimate_historical_evidence_and_supports_external_manifests(tmp_path):
    import pytest

    historical = Path("evidence/20261211T064516Z-capstone-xa8iupkh/responses.jsonl")
    assert historical.is_file()

    # 1. Legitimate committed PR #14 evidence verifies via sibling run.json manifest hash.
    out_hist = tmp_path / "out_hist"
    cli.run_e6_verification(
        responses_path=historical,
        suite="capstone",
        cases=["Q01"],
        use_llm=False,
        output_dir=out_hist,
    )
    hist_summary = json.loads((out_hist / "verification-summary.json").read_text(encoding="utf-8"))
    assert hist_summary["dataset_identity"]["status"] == "verified_manifest_hash"
    assert "run_json_manifest_sha256" in hist_summary["dataset_identity"]["verified_via"]

    # 2. Detached copy without sibling run.json still verifies via indexed documents + questions.
    detached = tmp_path / "detached_responses.jsonl"
    detached.write_bytes(historical.read_bytes())
    out_det = tmp_path / "out_det"
    cli.run_e6_verification(
        responses_path=detached,
        suite="capstone",
        cases=["Q01"],
        use_llm=False,
        output_dir=out_det,
    )
    det_summary = json.loads((out_det / "verification-summary.json").read_text(encoding="utf-8"))
    assert det_summary["dataset_identity"]["status"] == "verified_documents_and_questions"
    assert "index_documents" in det_summary["dataset_identity"]["verified_via"]

    # 3. External runtime pack (--suite external --manifest ... --manifest-sha256 ...) works
    #    and rejects mismatched digests.
    _, ext_manifest, ext_sha = _write_synthetic_manifest(
        tmp_path / "ext",
        [{"id": "Q01", "question": "External pack question?"}],
    )
    ext_resp = tmp_path / "ext_responses.jsonl"
    ext_resp.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "manifest_sha256": ext_sha,
                        "documents": [{"source": "doc-1", "pages": {"text": 2}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "status": "NOT_COVERED",
                        "prompt": "Answer only.\n\nQuestion: External pack question?\n\nEvidence ID: E1\nSource page text:\nBody.",
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_ext = tmp_path / "out_ext"
    cli.run_e6_verification(
        responses_path=ext_resp,
        suite="external",
        manifest_path=ext_manifest,
        manifest_sha256=ext_sha,
        use_llm=False,
        output_dir=out_ext,
    )
    ext_summary = json.loads((out_ext / "verification-summary.json").read_text(encoding="utf-8"))
    assert ext_summary["dataset_identity"]["status"] == "verified_manifest_hash"
    assert ext_summary["manifest_sha256"] == ext_sha

    with pytest.raises(ValueError, match="Manifest SHA-256 mismatch"):
        cli.run_e6_verification(
            responses_path=ext_resp,
            suite="external",
            manifest_path=ext_manifest,
            manifest_sha256="0" * 64,
            use_llm=False,
            output_dir=tmp_path / "out_ext_bad",
        )


def test_provenance_helpers_clean_commit_and_ollama_model_lookup(monkeypatch):
    import io
    import pytest
    from src.retrieval import experiment_provenance as prov

    valid_sha = "8" * 40
    prov.require_clean_commit(valid_sha, {"commit": valid_sha, "dirty": False})
    with pytest.raises(ValueError, match="40-character"):
        prov.require_clean_commit("short", {"commit": valid_sha, "dirty": False})
    with pytest.raises(ValueError, match="HEAD commit mismatch"):
        prov.require_clean_commit(valid_sha, {"commit": "9" * 40, "dirty": False})
    with pytest.raises(ValueError, match="Clean git checkout required"):
        prov.require_clean_commit(valid_sha, {"commit": valid_sha, "dirty": True})

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    tags_body = json.dumps(
        {"models": [{"name": "qwen3:4b", "digest": "sha256:abcdef0123456789"}]}
    ).encode("utf-8")
    monkeypatch.setattr(prov, "urlopen", lambda req, timeout=2: FakeResp(tags_body))
    info = prov.lookup_ollama_model_info("qwen3:4b")
    assert info["verified"] is True
    assert info["model_id"] == "abcdef012345"

    def fail_open(req, timeout=2):
        raise OSError("connection refused")

    monkeypatch.setattr(prov, "urlopen", fail_open)
    err_info = prov.lookup_ollama_model_info("qwen3:4b")
    assert err_info["verified"] is False
    assert "connection refused" in err_info["lookup_error"]


def test_e6_missing_question_identity_does_not_claim_questions_verified(tmp_path, monkeypatch):
    suites_dir, _, _ = _write_synthetic_manifest(
        tmp_path,
        [
            {"id": "Q01", "question": "What was total revenue in FY2024?"},
            {"id": "Q02", "question": "What was net income in FY2024?"},
        ],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)

    # Case 1a: matching document IDs in index, no manifest_sha256, and query has neither
    # saved question text nor a recoverable prompt question.
    no_q = tmp_path / "no_question_identity.jsonl"
    no_q.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "documents": [{"source": "doc-1", "pages": {"text": 2, "image": 0, "blank": 0}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "status": "NOT_COVERED",
                        "prompt": "Image 1: Evidence ID E1",
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "image"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_no_q = tmp_path / "out_no_q"
    cli.run_e6_verification(
        responses_path=no_q, suite="capstone", use_llm=False, output_dir=out_no_q
    )
    summary = json.loads((out_no_q / "verification-summary.json").read_text(encoding="utf-8"))
    ident = summary["dataset_identity"]
    assert ident["status"] == "verified_documents_only"
    assert ident["status"] != "verified_documents_and_questions"
    assert ident["manifest_hash_verified"] is False
    assert ident["documents_verified"] is True
    assert ident["questions_verified"] is False
    assert "index_documents" in ident["verified_via"]
    assert "query_questions" not in ident["verified_via"]
    assert ident["question_verified_cases"] == []
    assert ident["question_unverified_cases"] == ["Q01"]

    # Case 1b: partial question coverage (Q01 has prompt question, Q02 has none) must still
    # refuse to claim full question verification.
    partial_q = tmp_path / "partial_question_identity.jsonl"
    partial_q.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "documents": [{"source": "doc-1", "pages": {"text": 2, "image": 0, "blank": 0}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "status": "NOT_COVERED",
                        "prompt": "Answer only.\n\nQuestion: What was total revenue in FY2024?\n\nEvidence ID: E1\nSource page text:\nBody.",
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q02",
                        "status": "NOT_COVERED",
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_partial = tmp_path / "out_partial"
    cli.run_e6_verification(
        responses_path=partial_q, suite="capstone", use_llm=False, output_dir=out_partial
    )
    p_ident = json.loads((out_partial / "verification-summary.json").read_text(encoding="utf-8"))[
        "dataset_identity"
    ]
    assert p_ident["status"] == "verified_documents_only"
    assert p_ident["documents_verified"] is True
    assert p_ident["questions_verified"] is False
    assert p_ident["question_verified_cases"] == ["Q01"]
    assert p_ident["question_unverified_cases"] == ["Q02"]


def test_e6_rejects_conflicting_saved_question_and_prompt_question_before_model_call(
    tmp_path, monkeypatch
):
    import pytest

    suites_dir, _, manifest_sha = _write_synthetic_manifest(
        tmp_path,
        [{"id": "Q01", "question": "What was Issuer One revenue in FY2024?"}],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)

    llm_calls: list[dict] = []
    monkeypatch.setattr(e6, "post_chat", lambda payload, timeout=300: llm_calls.append(payload) or {})
    monkeypatch.setattr(
        cli,
        "lookup_ollama_model_info",
        lambda model: {"model": model, "digest": "c" * 64, "model_id": "c" * 12, "verified": True},
    )

    # Case 2a: row["question"] matches manifest, but saved prompt contains a different question.
    conflict = tmp_path / "conflicting_prompt.jsonl"
    conflict.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "manifest_sha256": manifest_sha,
                        "documents": [{"source": "doc-1", "pages": {"text": 2}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "question": "What was Issuer One revenue in FY2024?",
                        "status": "answered",
                        "prompt": (
                            "Answer only.\n\n"
                            "Question: What was Different Company cash balance in FY2023?\n\n"
                            "Evidence ID: E1\nSource page text:\nIssuer One revenue was $100M."
                        ),
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {
                            "message": {"content": '{"answer": "$100M", "evidence_ids": ["E1"]}'}
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Question text mismatch"):
        cli.run_e6_verification(
            responses_path=conflict,
            suite="capstone",
            use_llm=True,
            output_dir=tmp_path / "out_conflict",
        )
    assert llm_calls == []

    # Case 2b: saved prompt matches manifest, but row["question"] contains a different question.
    reverse_conflict = tmp_path / "conflicting_saved_field.jsonl"
    reverse_conflict.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "manifest_sha256": manifest_sha,
                        "documents": [{"source": "doc-1", "pages": {"text": 2}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "question": "What was Different Company cash balance in FY2023?",
                        "status": "answered",
                        "prompt": (
                            "Answer only.\n\n"
                            "Question: What was Issuer One revenue in FY2024?\n\n"
                            "Evidence ID: E1\nSource page text:\nIssuer One revenue was $100M."
                        ),
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {
                            "message": {"content": '{"answer": "$100M", "evidence_ids": ["E1"]}'}
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Question text mismatch"):
        cli.run_e6_verification(
            responses_path=reverse_conflict,
            suite="capstone",
            use_llm=True,
            output_dir=tmp_path / "out_reverse_conflict",
        )
    assert llm_calls == []


def test_e6_positive_matching_question_sources_manifest_hash_and_historical_image_evidence(
    tmp_path, monkeypatch
):
    # 1. Both row["question"] and prompt question present and matching manifest (no manifest hash).
    suites_dir, _, manifest_sha = _write_synthetic_manifest(
        tmp_path,
        [{"id": "Q01", "question": "What was Issuer One revenue in FY2024?"}],
    )
    monkeypatch.setattr(cli, "SUITES_DIR", suites_dir)
    both_match = tmp_path / "both_match.jsonl"
    both_match.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "documents": [{"source": "doc-1", "pages": {"text": 2, "image": 0, "blank": 0}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "question": "What was Issuer One revenue in FY2024?",
                        "status": "NOT_COVERED",
                        "prompt": (
                            "Answer only.\n\n"
                            "Question: What was Issuer One revenue in FY2024?\n\n"
                            "Evidence ID: E1\nSource page text:\nBody."
                        ),
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_both = tmp_path / "out_both"
    cli.run_e6_verification(
        responses_path=both_match, suite="capstone", use_llm=False, output_dir=out_both
    )
    both_ident = json.loads((out_both / "verification-summary.json").read_text(encoding="utf-8"))[
        "dataset_identity"
    ]
    assert both_ident["status"] == "verified_documents_and_questions"
    assert both_ident["manifest_hash_verified"] is False
    assert both_ident["documents_verified"] is True
    assert both_ident["questions_verified"] is True
    assert both_ident["question_verified_cases"] == ["Q01"]
    assert both_ident["question_unverified_cases"] == []
    assert "index_documents" in both_ident["verified_via"]
    assert "query_questions" in both_ident["verified_via"]

    # 2. Valid manifest hash + matching docs + matching questions.
    with_hash = tmp_path / "with_hash.jsonl"
    with_hash.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "index",
                        "manifest_sha256": manifest_sha,
                        "documents": [{"source": "doc-1", "pages": {"text": 2, "image": 0, "blank": 0}}],
                    }
                ),
                json.dumps(
                    {
                        "type": "query",
                        "case_id": "Q01",
                        "question": "What was Issuer One revenue in FY2024?",
                        "status": "NOT_COVERED",
                        "prompt": (
                            "Answer only.\n\n"
                            "Question: What was Issuer One revenue in FY2024?\n\n"
                            "Evidence ID: E1\nSource page text:\nBody."
                        ),
                        "selected_evidence": [{"id": "E1", "source": "doc-1", "page": 1, "route": "text"}],
                        "raw_response": {"message": {"content": '{"answer":"NOT_COVERED","evidence_ids":[]}'}},
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_hash = tmp_path / "out_hash"
    cli.run_e6_verification(
        responses_path=with_hash, suite="capstone", use_llm=False, output_dir=out_hash
    )
    hash_ident = json.loads((out_hash / "verification-summary.json").read_text(encoding="utf-8"))[
        "dataset_identity"
    ]
    assert hash_ident["status"] == "verified_manifest_hash"
    assert hash_ident["manifest_hash_verified"] is True
    assert hash_ident["documents_verified"] is True
    assert hash_ident["questions_verified"] is True

    # 3. Legitimate committed historical PR #16 image evidence (with and without sibling run.json).
    monkeypatch.undo()
    hist_img = Path("evidence/20261211T082222Z-capstone-0gntb5iv/responses.jsonl")
    assert hist_img.is_file()

    out_img_hist = tmp_path / "out_img_hist"
    cli.run_e6_verification(
        responses_path=hist_img,
        suite="capstone",
        cases=["Q01", "Q21"],
        use_llm=False,
        output_dir=out_img_hist,
    )
    img_ident = json.loads((out_img_hist / "verification-summary.json").read_text(encoding="utf-8"))[
        "dataset_identity"
    ]
    assert img_ident["status"] == "verified_manifest_hash"
    assert img_ident["manifest_hash_verified"] is True
    assert img_ident["documents_verified"] is True
    assert img_ident["questions_verified"] is True
    assert img_ident["question_verified_cases"] == ["Q01", "Q21"]

    detached_img = tmp_path / "detached_image_responses.jsonl"
    detached_img.write_bytes(hist_img.read_bytes())
    out_img_det = tmp_path / "out_img_det"
    cli.run_e6_verification(
        responses_path=detached_img,
        suite="capstone",
        cases=["Q01", "Q21"],
        use_llm=False,
        output_dir=out_img_det,
    )
    det_img_ident = json.loads(
        (out_img_det / "verification-summary.json").read_text(encoding="utf-8")
    )["dataset_identity"]
    assert det_img_ident["status"] == "verified_documents_and_questions"
    assert det_img_ident["manifest_hash_verified"] is False
    assert det_img_ident["documents_verified"] is True
    assert det_img_ident["questions_verified"] is True
    assert det_img_ident["question_verified_cases"] == ["Q01", "Q21"]
