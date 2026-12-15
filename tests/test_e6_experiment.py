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
        {"type": "index", "documents": []},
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
    with pytest.raises(ValueError, match="No matching query records"):
        cli.run_e6_verification(
            responses_path=valid_index,
            cases=["Q99"],
            use_llm=False,
            output_dir=tmp_path / "o2",
        )
