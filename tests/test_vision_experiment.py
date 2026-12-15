"""CPU-only regression tests for E4/E5 experiment failure handling and CLI exit codes."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pymupdf
import pytest

from src.vision import experiment


def _setup_synthetic_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, questions: list[dict]):
    input_dir = tmp_path / "inputs"
    (input_dir / "pdfs").mkdir(parents=True)
    (input_dir / "tessdata").mkdir(parents=True)

    pdf_path = input_dir / "pdfs" / "sample.pdf"
    with pymupdf.open() as pdf:
        for i in range(1, 4):
            pdf.new_page(width=600, height=800).insert_text(
                (50, 80),
                f"Acme Corp FY2024 Financial Report page {i}. Revenue was 100 million USD under US GAAP.",
                fontsize=11,
            )
        pdf.save(pdf_path)

    ocr_path = input_dir / "tessdata" / "eng.traineddata"
    ocr_path.write_bytes(b"synthetic-ocr-data")

    manifest = {
        "expected_total_pages": 3,
        "documents": [
            {
                "id": "sample",
                "issuer": "Acme Corp",
                "file": "pdfs/sample.pdf",
                "sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
            }
        ],
        "questions": questions,
    }
    suites_dir = tmp_path / "suites"
    suites_dir.mkdir()
    (suites_dir / "capstone.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(experiment, "SUITES_DIR", suites_dir)
    monkeypatch.setattr(experiment, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(
        experiment,
        "OCR_SHA256",
        hashlib.sha256(ocr_path.read_bytes()).hexdigest(),
    )
    return input_dir


def test_e4_full_page_blocked_stops_before_crop_and_subsequent_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    questions = [
        {"id": "Q01", "question": "What was Acme Corp FY2024 revenue?"},
        {"id": "Q02", "question": "Under which standard did Acme Corp report?"},
    ]
    input_dir = _setup_synthetic_suite(tmp_path, monkeypatch, questions)
    out_dir = tmp_path / "e4_full_blocked"

    full_calls = []
    crop_calls = []

    def fake_full(question: str, selected: list[dict], documents: dict, num_ctx: int = 8192) -> dict:
        full_calls.append(question)
        return {
            "model": "qwen2.5vl:3b",
            "status": "blocked",
            "error": "HTTP 500 full-page error",
            "request_options": {"temperature": 0, "num_ctx": num_ctx},
        }

    def fail_crop(*args, **kwargs):
        crop_calls.append((args, kwargs))
        raise AssertionError("Crop request must not run after blocked full-page request")

    monkeypatch.setattr(experiment, "ask_image_pages", fake_full)
    monkeypatch.setattr(experiment, "ask_cropped_image_pages", fail_crop)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment",
            "--mode",
            "e4-compare",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(out_dir),
        ],
    )

    exit_code = experiment.main()
    assert exit_code != 0
    assert len(full_calls) == 1  # Stopped after Q01; Q02 never executed.
    assert len(crop_calls) == 0

    lines = [json.loads(line) for line in (out_dir / "responses.jsonl").read_text().splitlines()]
    assert len(lines) == 2  # index + Q01 blocked record
    q1 = lines[1]
    assert q1["case_id"] == "Q01"
    assert q1["status"] == "blocked"
    assert q1["blocked_stage"] == "full_page"
    assert q1["full_page"]["error"] == "HTTP 500 full-page error"
    assert q1["auto_crop"] is None

    run_info = json.loads((out_dir / "run.json").read_text())
    assert run_info["exit_code"] == exit_code
    assert run_info["blocked"] is True
    assert run_info["blocked_case_id"] == "Q01"
    assert run_info["completed_case_ids"] == []
    assert run_info["responses_sha256"] == hashlib.sha256(
        (out_dir / "responses.jsonl").read_bytes()
    ).hexdigest()


def test_e4_crop_blocked_after_successful_full_page_preserves_partial_evidence_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    questions = [
        {"id": "Q01", "question": "What was Acme Corp FY2024 revenue?"},
        {"id": "Q02", "question": "Under which standard did Acme Corp report?"},
    ]
    input_dir = _setup_synthetic_suite(tmp_path, monkeypatch, questions)
    out_dir = tmp_path / "e4_crop_blocked"

    full_calls = []
    crop_calls = []

    def fake_full(question: str, selected: list[dict], documents: dict, num_ctx: int = 8192) -> dict:
        full_calls.append(question)
        return {
            "model": "qwen2.5vl:3b",
            "status": "answered",
            "answer": "100 million USD",
            "citations": [{"source": "sample", "page": 1}],
        }

    def fake_crop(question: str, selected: list[dict], documents: dict, **kwargs) -> dict:
        crop_calls.append(question)
        return {
            "model": "qwen2.5vl:3b",
            "status": "blocked",
            "error": "Ollama connection lost during crop",
        }

    monkeypatch.setattr(experiment, "ask_image_pages", fake_full)
    monkeypatch.setattr(experiment, "ask_cropped_image_pages", fake_crop)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment",
            "--mode",
            "e4-compare",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(out_dir),
        ],
    )

    exit_code = experiment.main()
    assert exit_code != 0
    assert len(full_calls) == 1
    assert len(crop_calls) == 1

    lines = [json.loads(line) for line in (out_dir / "responses.jsonl").read_text().splitlines()]
    assert len(lines) == 2
    q1 = lines[1]
    assert q1["case_id"] == "Q01"
    assert q1["status"] == "blocked"
    assert q1["blocked_stage"] == "auto_crop"
    assert q1["full_page"]["status"] == "answered"
    assert q1["full_page"]["answer"] == "100 million USD"
    assert q1["auto_crop"]["status"] == "blocked"
    assert q1["auto_crop"]["error"] == "Ollama connection lost during crop"

    run_info = json.loads((out_dir / "run.json").read_text())
    assert run_info["exit_code"] == exit_code
    assert run_info["blocked"] is True
    assert run_info["blocked_case_id"] == "Q01"
    assert run_info["responses_sha256"] == hashlib.sha256(
        (out_dir / "responses.jsonl").read_bytes()
    ).hexdigest()


def test_e5_preserves_completed_cases_and_stops_on_first_blocked_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    questions = [
        {"id": "Q01", "question": "What was Acme Corp FY2024 revenue?"},
        {"id": "Q02", "question": "Under which standard did Acme Corp report?"},
        {"id": "Q03", "question": "What currency did Acme Corp report in?"},
    ]
    input_dir = _setup_synthetic_suite(tmp_path, monkeypatch, questions)
    out_dir = tmp_path / "e5_partial"

    seen = []

    def fake_route(question: str, selected: list[dict], documents: dict, **kwargs) -> dict:
        seen.append(question)
        if len(seen) == 1:
            return {
                "model": "qwen3:4b",
                "status": "answered",
                "answer": "100 million USD",
                "citations": [{"source": "sample", "page": 1}],
                "routing_decision": {
                    "final_route": "text",
                    "execution_failed": False,
                    "reasons": ["start_with_text", "readable_text_sufficient"],
                },
            }
        return {
            "model": "qwen3:4b",
            "status": "blocked",
            "error": "Model runner crashed",
            "routing_decision": {
                "final_route": "text",
                "execution_failed": True,
                "reasons": ["start_with_text", "text_request_blocked"],
            },
        }

    monkeypatch.setattr(experiment, "route_and_answer", fake_route)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment",
            "--mode",
            "e5-route",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(out_dir),
        ],
    )

    exit_code = experiment.main()
    assert exit_code != 0
    assert len(seen) == 2  # Q03 must not be executed after Q02 is blocked.

    lines = [json.loads(line) for line in (out_dir / "responses.jsonl").read_text().splitlines()]
    assert len(lines) == 3  # index + Q01 answered + Q02 blocked
    assert lines[1]["case_id"] == "Q01" and lines[1]["status"] == "answered"
    assert lines[2]["case_id"] == "Q02" and lines[2]["status"] == "blocked"
    assert lines[2]["error"] == "Model runner crashed"

    run_info = json.loads((out_dir / "run.json").read_text())
    assert run_info["exit_code"] == exit_code
    assert run_info["blocked"] is True
    assert run_info["completed_case_ids"] == ["Q01"]
    assert run_info["blocked_case_id"] == "Q02"
    assert run_info["responses_sha256"] == hashlib.sha256(
        (out_dir / "responses.jsonl").read_bytes()
    ).hexdigest()


def test_e5_valid_not_covered_refusals_succeed_with_zero_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    questions = [
        {"id": "Q01", "question": "What was Acme Corp FY2024 revenue?"},
        {"id": "Q02", "question": "What was Tesla's automotive revenue in FY2024?"},
    ]
    input_dir = _setup_synthetic_suite(tmp_path, monkeypatch, questions)
    out_dir = tmp_path / "e5_success"

    calls = []

    def fake_route(question: str, selected: list[dict], documents: dict, **kwargs) -> dict:
        calls.append(question)
        if "Tesla" in question:
            return {
                "model": "qwen3:4b",
                "status": "NOT_COVERED",
                "routing_decision": {
                    "final_route": "text",
                    "execution_failed": False,
                    "reasons": [
                        "start_with_text",
                        "text_refusal_retained_missing_entity_in_evidence",
                    ],
                },
            }
        return {
            "model": "qwen3:4b",
            "status": "answered",
            "answer": "100 million USD",
            "citations": [{"source": "sample", "page": 1}],
            "routing_decision": {
                "final_route": "text",
                "execution_failed": False,
                "reasons": ["start_with_text", "readable_text_sufficient"],
            },
        }

    monkeypatch.setattr(experiment, "route_and_answer", fake_route)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "experiment",
            "--mode",
            "e5-route",
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(out_dir),
        ],
    )

    exit_code = experiment.main()
    assert exit_code == 0
    assert len(calls) == 2

    lines = [json.loads(line) for line in (out_dir / "responses.jsonl").read_text().splitlines()]
    assert len(lines) == 3
    assert lines[1]["status"] == "answered"
    assert lines[2]["status"] == "NOT_COVERED"

    run_info = json.loads((out_dir / "run.json").read_text())
    assert run_info["exit_code"] == 0
    assert run_info["blocked"] is False
    assert run_info["completed_case_ids"] == ["Q01", "Q02"]
    assert run_info["blocked_case_id"] is None
    assert run_info["responses_sha256"] == hashlib.sha256(
        (out_dir / "responses.jsonl").read_bytes()
    ).hexdigest()
