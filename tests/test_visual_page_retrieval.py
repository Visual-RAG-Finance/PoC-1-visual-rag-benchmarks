import hashlib
import json
import runpy
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUITES_DIR = ROOT / "data" / "suites"
RUNNER = ROOT / "src" / "retrieval" / "page_retrieval.py"
runner = runpy.run_path(str(RUNNER))
verify = runner["verified_answer"]
verify_set = runner["verified_page_set"]
select_evidence = runner["evidence_for"]


@pytest.mark.parametrize("unavailable_id", ["E2", "page-65", ""])
def test_rejects_citations_to_evidence_not_retrieved(unavailable_id):
    reply = f'{{"answer":"18 million USD","evidence_id":"{unavailable_id}"}}'
    assert verify(reply, {"source": "test-report", "page": 8}) == {"status": "invalid_citation"}


def test_resolves_citations_using_retrieved_metadata():
    reply = '{"answer":"18 million USD","evidence_id":"E1","page":65}'
    assert verify(reply, {"source": "test-report", "page": 8}) == {
        "status": "answered",
        "answer": "18 million USD",
        "citation": {"source": "test-report", "page": 8},
    }


def test_abstention_does_not_emit_a_citation():
    reply = '{"answer":"NOT_COVERED","evidence_id":""}'
    assert verify(reply, {"source": "test-report", "page": 8}) == {"status": "NOT_COVERED"}


def test_validates_and_deduplicates_multiple_retrieved_citations():
    pages = {"E1": {"source": "report", "page": 7}, "E2": {"source": "report", "page": 6}}
    reply = '{"answer":"52,818 thousand USD","evidence_ids":["E2","E1","E2"]}'
    assert verify_set(reply, pages) == {
        "status": "answered",
        "answer": "52,818 thousand USD",
        "citations": [{"source": "report", "page": 6}, {"source": "report", "page": 7}],
    }


@pytest.mark.parametrize("bad_ids", ['["E1","E3"]', '["E1",{}]', '"E1"', "[]"])
def test_rejects_entire_set_if_any_citation_is_invalid(bad_ids):
    reply = f'{{"answer":"52,818 thousand USD","evidence_ids":{bad_ids}}}'
    assert verify_set(reply, {"E1": {"source": "report", "page": 7}}) == {
        "status": "invalid_citation"
    }


def test_multi_page_mode_shares_text_pages_and_renders_the_retrieved_pie_chart():
    pages = [{"route": "text", "page": 7}, {"route": "text", "page": 6}]
    assert select_evidence("Cash flows?", pages, False) == pages[:1]
    assert select_evidence("Cash flows?", pages, True) == pages
    assert select_evidence("What does the pie chart show?", pages, True) == [
        {"route": "image", "page": 7}
    ]
    assert pages[0]["route"] == "text"


def test_continued_statement_adds_matching_page_from_same_document():
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE TABLE pages(source, page, route, body)")
        database.executemany(
            "INSERT INTO pages VALUES (?, ?, ?, ?)",
            [
                ("report", 6, "text", "Cash Flows\nOperating activities"),
                ("other", 6, "text", "Cash Flows\nAnother company's figures"),
            ],
        )
        first = {"source": "report", "page": 7, "route": "text", "body": "Cash Flows (Continued)"}
        previous = runner["previous_section_page"](database, first)
        assert previous["source"] == "report" and previous["page"] == 6
        unrelated = {**first, "body": "Balance Sheet (Continued)"}
        assert runner["previous_section_page"](database, unrelated) is None
    assert select_evidence("Cash flows?", [first, previous], True, previous) == [first, previous]


SCAN_UNITS = next(
    case["scan_units"]
    for case in json.loads((SUITES_DIR / "regression.json").read_bytes())["questions"]
    if case["id"] == "mdf-balance-sheet-cash"
)


def test_missing_scan_currency_triggers_retry_and_preserves_citation(monkeypatch):
    candidate = {"source": "report", "page": 4, "body": "Note  Rupees  Rupecs"}
    responses = iter(
        [
            '{"answer":"36,996,605","evidence_id":"E1"}',
            '{"amount":"36,996,605","currency":"rupees","scale":"units","evidence_id":"E1"}',
        ]
    )
    ask_scan = runner["ask_scan_amount"]
    monkeypatch.setitem(
        ask_scan.__globals__, "post_chat", lambda _: {"message": {"content": next(responses)}}
    )
    record = ask_scan({"messages": [{}]}, candidate, SCAN_UNITS, {"prompt": "Read the amount."})
    assert record["status"] == "answered"
    assert record["answer"] == "36,996,605 Pakistani rupees"
    assert record["citation"] == {"source": "report", "page": 4}
    first, second = record["attempts"]
    assert first["status"] == "incomplete_scan"
    assert "Note  Rupees  Rupecs" in second["prompt"]
    assert "36,996,605" not in second["prompt"]


@pytest.mark.parametrize(
    "currency,scale,status",
    [
        ("USD", "units", "incomplete_scan"),
        ("PKR", "million", "incomplete_scan"),
        ("PKR", "units", "invalid_citation"),
    ],
)
def test_scan_validation_rejects_mismatched_units_and_citations(currency, scale, status):
    reply = json.dumps(
        {"amount": "36,996,605", "currency": currency, "scale": scale, "evidence_id": "E2"}
    )
    assert runner["verify_scan_amount"](reply, {"source": "report", "page": 4}, SCAN_UNITS) == {
        "status": status
    }


def test_scan_without_ocr_header_requests_no_model_answer():
    candidate = {"source": "report", "page": 5, "body": "Notes to the report"}
    record = runner["ask_scan_amount"]({}, candidate, SCAN_UNITS, {"prompt": "Read the amount."})
    assert record["status"] == "NOT_COVERED" and record["attempts"] == []


def test_scan_never_emits_incomplete_answer_after_retry(monkeypatch):
    candidate = {"source": "report", "page": 4, "body": "Note  Rupees  Rupees"}
    ask_scan = runner["ask_scan_amount"]
    response = {"message": {"content": '{"amount":"36,996,605","currency":"","scale":"units"}'}}
    monkeypatch.setitem(ask_scan.__globals__, "post_chat", lambda _: response)
    record = ask_scan({"messages": [{}]}, candidate, SCAN_UNITS, {"prompt": "Read the amount."})
    assert record["status"] == "incomplete_scan"
    assert len(record["attempts"]) == 2
    assert "citation" not in record and "answer" not in record


def test_retrieval_prefers_named_statement_heading_over_contents_and_wrong_issuer():
    with sqlite3.connect(":memory:") as database:
        database.execute(
            "CREATE VIRTUAL TABLE pages USING fts5("
            "source UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, "
            "tokenize='porter unicode61')"
        )
        database.executemany(
            "INSERT INTO pages VALUES (?, ?, ?, ?, ?)",
            [
                (
                    "report",
                    2,
                    "text",
                    "Table of Contents\nStatement I - Cash flows ..... 18",
                    "Cambodia",
                ),
                ("report", 9, "text", "Notes\nStatement I:\nCash at end of year", "Cambodia"),
                ("other", 1, "image", "Statement I - Cash at end of year", "Another issuer"),
                ("report", 19, "image", "Statement II - Cash at end of year", "Cambodia"),
                (
                    "report",
                    18,
                    "image",
                    "Statement I - Statement of cash flows\nT END OF YEAR",
                    "Cambodia",
                ),
            ],
        )
        result = runner["rank"](database, "In Statement I, what is Cambodia's cash at end of year?")
    first = result[0]
    assert (first["source"], first["page"]) == ("report", 18)
    assert first["rank_reason"] == "named_statement_heading"


def test_cambodia_scan_requires_million_riels_and_keeps_pdf_citation():
    units = next(
        case["scan_units"]
        for case in json.loads((SUITES_DIR / "pilot.json").read_bytes())["questions"]
        if case["id"] == "cambodia-ending-cash"
    )
    evidence = {"source": "cambodia-fy2024", "page": 18}
    validate = runner["verify_scan_amount"]
    assert validate('{"answer":"10,847,513","evidence_id":"E1"}', evidence, units) == {
        "status": "incomplete_scan"
    }
    fields = {"amount": "10,847,513", "currency": "Riels", "scale": "million", "evidence_id": "E1"}
    for change in ({"currency": "PKR"}, {"scale": "units"}):
        assert validate(json.dumps(fields | change), evidence, units) == {
            "status": "incomplete_scan"
        }
    assert validate(json.dumps(fields), evidence, units) == {
        "status": "answered",
        "answer": "10,847,513 million KHR",
        "citation": evidence,
        "scan_fields": {"amount": 10847513, "currency": "KHR", "scale": "million"},
    }


@pytest.mark.parametrize("amount", ["127,398,885", "25,259,146"])
def test_scan_cell_validation_rejects_subtotal_and_previous_year(amount):
    reply = json.dumps({"amount": amount, "currency": "PKR", "scale": "units", "evidence_id": "E1"})
    candidate = {"source": "report", "page": 4}
    assert runner["verify_scan_amount"](reply, candidate, SCAN_UNITS, {"amount": 36996605}) == {
        "status": "scan_amount_mismatch"
    }


def test_uses_same_page_crop_on_retry_after_wrong_cell(monkeypatch):
    candidate = {"source": "report", "page": 4, "body": "Note Rupees Rupecs"}
    cell = {"amount": 36996605, "row": "Cash and Bank Balance", "year": "2024"}
    payload = {"messages": [{"images": ["full page"]}]}
    sent = []

    def reply(request):
        message = request["messages"][0]
        sent.append(message.copy())
        amount = "127,398,885" if len(sent) == 1 else "36,996,605"
        return {
            "message": {
                "content": json.dumps(
                    {"amount": amount, "currency": "PKR", "scale": "units", "evidence_id": "E1"}
                )
            }
        }

    ask_scan = runner["ask_scan_amount"]
    monkeypatch.setitem(ask_scan.__globals__, "post_chat", reply)
    record = ask_scan(
        payload,
        candidate,
        SCAN_UNITS,
        {"prompt": "Read the scan.", "verified_scan_cell": cell},
        b"crop",
    )
    assert [attempt["status"] for attempt in record["attempts"]] == [
        "scan_amount_mismatch",
        "answered",
    ]
    assert sent[0]["images"] == ["full page"] and sent[1]["images"] == ["Y3JvcA=="]
    assert "Cash and Bank Balance" in sent[1]["content"] and "2024" in sent[1]["content"]
    assert "36,996,605" not in sent[1]["content"]
    assert record["answer"] == "36,996,605 Pakistani rupees"
    assert record["citation"] == {"source": "report", "page": 4}


def test_jsonl_output_uses_lf_and_recorded_checksum_matches(tmp_path, monkeypatch):
    from src.evaluation import benchmark as eval_benchmark

    manifest = tmp_path / "inputs.json"
    manifest.write_text(
        json.dumps(
            {
                "documents": [],
                "questions": [{"id": "noop", "question": "What is the amount?"}],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "responses.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "page_retrieval.py",
            "--manifest",
            str(manifest),
            "--input-dir",
            str(tmp_path),
            "--output",
            str(output),
            "--retrieve-only",
        ],
    )
    monkeypatch.setitem(runner["index_pdfs"].__globals__, "index_pdfs", lambda *args: [])
    monkeypatch.setitem(runner["rank"].__globals__, "rank", lambda *args: [])

    runner["main"]()

    data = output.read_bytes()
    assert b"\r\n" not in data
    assert data.endswith(b"\n")
    records = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    assert [record["type"] for record in records] == ["index", "query"]

    recorded = eval_benchmark.sha256(output)
    run_json = tmp_path / "run.json"
    run_json.write_text(json.dumps({"responses_sha256": recorded}), encoding="utf-8")
    assert json.loads(run_json.read_text(encoding="utf-8"))["responses_sha256"] == recorded
    # Git stores this repository's text files with LF. The recorded checksum must
    # therefore match the LF-normalized bytes on Windows too.
    assert recorded == hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def test_benchmark_entrypoint_paths_exist():
    from src.core.config import CASES_DIR, HOLDOUT_DIR
    from src.evaluation import benchmark as eval_benchmark

    root_shim = runpy.run_path(str(ROOT / "run_benchmark.py"))
    assert eval_benchmark.RUNNER.is_file()
    assert root_shim["RUNNER"] == eval_benchmark.RUNNER
    for filename in eval_benchmark.SUITES.values():
        assert (eval_benchmark.SUITES_DIR / filename).is_file()
    assert (HOLDOUT_DIR / "cases.json").is_file()
    assert len(list(CASES_DIR.glob("*-case.json"))) == 8


def test_post_chat_uses_1800s_socket_timeout(monkeypatch):
    import io
    from src.retrieval import page_retrieval

    captured = {}

    class FakeResponse:
        def __init__(self, body: bytes):
            self._buf = io.BytesIO(body)

        def read(self, *args):
            return self._buf.read(*args)

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        return FakeResponse(b'{"message":{"content":"ok"}}')

    monkeypatch.setattr(page_retrieval, "urlopen", fake_urlopen)
    reply = page_retrieval.post_chat({"model": "qwen3:4b", "messages": []})
    assert reply == {"message": {"content": "ok"}}
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["timeout"] == 1800
