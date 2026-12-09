import json
import runpy
from pathlib import Path
from urllib.error import URLError

SCRIPT = Path(__file__).resolve().parents[1] / "poc-visual" / "holdout" / "retest_two_cases.py"
RETEST = runpy.run_path(str(SCRIPT))


def test_scan_retries_incomplete_fields_with_verified_header() -> None:
    calls = []
    responses = iter(
        [
            {"amount": "10,847,513", "currency": "", "scale": ""},
            {"amount": "10,847,513", "currency": "Riels", "scale": "million"},
        ]
    )

    def chat(prompt: str) -> dict:
        calls.append(prompt)
        return {"message": {"content": json.dumps(next(responses))}}

    answer, attempts = RETEST["answer_scan"]("What was the ending cash?", RETEST["UNIT"], chat)

    assert answer == {"amount": 10_847_513, "currency": "KHR", "scale": "million"}
    assert [attempt["complete"] for attempt in attempts] == [False, True]
    assert RETEST["UNIT"] not in calls[0]
    assert RETEST["UNIT"] in calls[1]
    assert "10,847,513" not in calls[1]


def test_scan_stops_after_two_incomplete_answers() -> None:
    answer, attempts = RETEST["answer_scan"](
        "What was the ending cash?",
        RETEST["UNIT"],
        lambda _: {"message": {"content": '{"amount":"10847513","currency":"Riels","scale":""}'}},
    )

    assert answer is None
    assert len(attempts) == 2


def test_scan_records_successful_request_when_retry_connection_fails() -> None:
    calls = []

    def chat(prompt: str) -> dict:
        calls.append(prompt)
        if len(calls) == 2:
            raise URLError("no connection")
        return {"message": {"content": "10,847,513"}}

    answer, attempts = RETEST["answer_scan"]("What was the ending cash?", RETEST["UNIT"], chat)

    assert answer is None
    assert attempts[0]["response"]["message"]["content"] == "10,847,513"
    assert "no connection" in attempts[1]["error"]
