import hashlib
import json

import pytest

from src.core.config import OCR_SHA256
from src.evaluation.check_evidence import approved_file, check_evidence

COMMIT = "4074b86169464f669ef39ded0d9b077adc0dfd4b"
CASE = "cambodia-ending-cash"


@pytest.fixture
def evidence(tmp_path):
    manifest_bytes = approved_file(COMMIT, ("data/suites/pilot.json",))
    manifest = json.loads(manifest_bytes)
    runner = approved_file(COMMIT, ("src/retrieval/page_retrieval.py",))
    inputs = {item["file"]: item["sha256"] for item in manifest["documents"]}
    inputs["tessdata/eng.traineddata"] = OCR_SHA256
    rows = [
        {"type": "index", "documents": [
            {"source": item["id"]} for item in manifest["documents"]
        ]},
        {"type": "query", "case_id": CASE, "status": "answered",
         "raw_response": {"message": {"content": "original model answer"}}},
    ]
    info = {
        "commit": COMMIT, "suite": "pilot", "case_ids": [CASE],
        "retrieve_only": False, "multiple_pages": False, "exit_code": 0,
        "started_utc": "2026-12-10T06:00:00+00:00",
        "finished_utc": "2026-12-10T06:01:00+00:00",
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "runner_sha256": hashlib.sha256(runner).hexdigest(), "input_sha256": inputs,
    }

    def save():
        raw = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
        (tmp_path / "responses.jsonl").write_bytes(raw)
        info["responses_sha256"] = hashlib.sha256(raw).hexdigest()
        (tmp_path / "run.json").write_text(json.dumps(info), encoding="utf-8")
        (tmp_path / "runner.log").write_text("completed\n", encoding="utf-8")

    save()
    return tmp_path, info, rows, save


def test_complete_evidence_is_read_only(evidence):
    folder, _, _, _ = evidence
    original = {file.name: file.read_bytes() for file in folder.iterdir()}
    check_evidence(folder, COMMIT, "pilot", CASE)
    assert original == {file.name: file.read_bytes() for file in folder.iterdir()}


@pytest.mark.parametrize("status", ["invalid_response", "invalid_citation", "incomplete_scan",
                                   "scan_amount_mismatch", "NOT_COVERED"])
def test_model_failures_are_preserved_for_scoring(evidence, status):
    folder, _, rows, save = evidence
    rows[1]["status"] = status
    save()
    check_evidence(folder, COMMIT, "pilot", CASE)


def test_blocked_case_fails_even_with_zero_exit_code(evidence):
    folder, _, rows, save = evidence
    rows[1].update(status="blocked", error="Ollama unavailable")
    save()
    with pytest.raises(ValueError, match="blocked"):
        check_evidence(folder, COMMIT, "pilot", CASE)


@pytest.mark.parametrize("filename", ["run.json", "runner.log", "responses.jsonl"])
def test_missing_file_fails(evidence, filename):
    folder, _, _, _ = evidence
    (folder / filename).unlink()
    with pytest.raises(ValueError, match="Missing evidence file"):
        check_evidence(folder, COMMIT, "pilot", CASE)


@pytest.mark.parametrize("change", ["duplicate", "missing", "extra"])
def test_wrong_case_count_fails(evidence, change):
    folder, _, rows, save = evidence
    if change == "duplicate":
        rows.append(rows[1].copy())
    elif change == "missing":
        rows.pop()
    else:
        rows.append({"type": "query", "case_id": "another-case"})
    save()
    with pytest.raises(ValueError, match="case IDs"):
        check_evidence(folder, COMMIT, "pilot", CASE)


@pytest.mark.parametrize("field", ["commit", "case_ids", "runner_sha256", "manifest_sha256",
                                  "input_sha256", "suite", "multiple_pages"])
def test_metadata_drift_fails(evidence, field):
    folder, info, _, save = evidence
    info[field] = "changed"
    save()
    with pytest.raises(ValueError, match=f"metadata mismatch: {field}"):
        check_evidence(folder, COMMIT, "pilot", CASE)


def test_modified_response_bytes_fail(evidence):
    folder, _, _, _ = evidence
    with (folder / "responses.jsonl").open("a", encoding="utf-8") as output:
        output.write("\n")
    with pytest.raises(ValueError, match="responses_sha256"):
        check_evidence(folder, COMMIT, "pilot", CASE)


def test_attempted_scan_keeps_raw_reply(evidence):
    folder, _, rows, save = evidence
    raw = rows[1].pop("raw_response")
    rows[1]["attempts"] = [{"raw_response": raw}]
    save()
    check_evidence(folder, COMMIT, "pilot", CASE)


def test_missing_raw_reply_fails(evidence):
    folder, _, rows, save = evidence
    rows[1].pop("raw_response")
    save()
    with pytest.raises(ValueError, match="raw model response"):
        check_evidence(folder, COMMIT, "pilot", CASE)


def test_retrieval_evidence_must_match_requested_mode(evidence):
    folder, info, rows, save = evidence
    rows[1] = {"type": "query", "case_id": CASE, "status": "retrieved"}
    info["retrieve_only"] = True
    save()
    with pytest.raises(ValueError, match="retrieve_only"):
        check_evidence(folder, COMMIT, "pilot", CASE)
    check_evidence(folder, COMMIT, "pilot", CASE, retrieve_only=True)


def test_missing_index_document_fails(evidence):
    folder, _, rows, save = evidence
    rows[0]["documents"].pop()
    save()
    with pytest.raises(ValueError, match="approved documents"):
        check_evidence(folder, COMMIT, "pilot", CASE)


def test_error_in_attempt_fails(evidence):
    folder, _, rows, save = evidence
    rows[1]["attempts"] = [{"error": "connection failed"}]
    save()
    with pytest.raises(ValueError, match="execution error"):
        check_evidence(folder, COMMIT, "pilot", CASE)
