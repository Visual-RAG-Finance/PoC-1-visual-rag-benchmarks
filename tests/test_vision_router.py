"""CPU-only unit tests for E5 selective text-first routing."""

from __future__ import annotations

import inspect
from pathlib import Path

import pymupdf
import pytest

from src.vision import cropper, router


def _png_bytes(width: int = 100, height: int = 80) -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.set_rect(pix.irect, (40, 120, 200))
    return pix.tobytes("png")


def _scrambled_slide_text() -> str:
    spacer = " " * 260
    return (
        f"{spacer}3\n"
        f"{spacer}Founded{spacer}1941{spacer}NYSE\n"
        f"{spacer}Industrial{spacer}Direct{spacer}SKUs\n"
    )


def test_readable_text_stays_on_text_reader_without_calling_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "report.pdf"
    body = (
        "Annual Results Announcement for the Year Ended December 31, 2024.\n"
        "The consolidated financial statements were prepared in accordance with US GAAP.\n"
        "Stock Code: 06160 on the Hong Kong Stock Exchange.\n"
        "Product revenue increased strongly during fiscal year 2024 across all segments.\n"
    )
    with pymupdf.open() as pdf:
        pdf.new_page(width=600, height=800).insert_text((40, 60), body)
        pdf.save(pdf_path)

    text_calls = []
    vision_calls = []

    def fake_text(question: str, candidates: list[dict]) -> dict:
        text_calls.append((question, candidates))
        return {
            "model": "qwen3:4b",
            "status": "answered",
            "answer": "US GAAP; stock code 06160.",
            "citations": [{"source": "report", "page": 1}],
        }

    def fail_vision(*args, **kwargs):
        vision_calls.append((args, kwargs))
        raise AssertionError("Vision reader should not be invoked for readable text")

    monkeypatch.setattr(router, "ask_text_pages", fake_text)
    monkeypatch.setattr(router, "ask_cropped_image_pages", fail_vision)
    monkeypatch.setattr(router, "ask_image_pages", fail_vision)

    candidates = [{"source": "report", "page": 1, "route": "text", "body": body}]
    result = router.route_and_answer(
        "Under which accounting standard were the results prepared, and what is the stock code?",
        candidates,
        {"report": pdf_path},
    )

    assert result["status"] == "answered"
    assert len(text_calls) == 1
    assert len(vision_calls) == 0
    decision = result["routing_decision"]
    assert decision["initial_route"] == "text"
    assert decision["final_route"] == "text"
    assert decision["escalated_after_text"] is False
    assert "readable_text_sufficient" in decision["reasons"]
    assert decision["per_page_assessment"][0]["layout_status"] == "readable"


def test_out_of_scope_refusal_on_scrambled_off_topic_page_is_retained_without_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "unrelated_slide.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=612, height=792)
        page.insert_text((100, 100), "Industrial Distribution Market")
        page.set_rotation(90)
        pdf.save(pdf_path)

    def fake_text(question: str, candidates: list[dict]) -> dict:
        return {"model": "qwen3:4b", "status": "NOT_COVERED"}

    def fail_vision(*args, **kwargs):
        raise AssertionError("Off-topic refusal must not escalate to vision")

    monkeypatch.setattr(router, "ask_text_pages", fake_text)
    monkeypatch.setattr(router, "ask_cropped_image_pages", fail_vision)
    monkeypatch.setattr(router, "ask_image_pages", fail_vision)

    candidates = [
        {"source": "slide", "page": 1, "route": "text", "body": _scrambled_slide_text()}
    ]
    result = router.route_and_answer(
        "What was Tesla's total automotive revenue and vehicle delivery count in FY2024?",
        candidates,
        {"slide": pdf_path},
    )

    assert result["status"] == "NOT_COVERED"
    decision = result["routing_decision"]
    assert decision["final_route"] == "text"
    assert "text_refusal_retained_missing_entity_in_evidence" in decision["reasons"]
    assert decision["missing_possessive_entities"] == ["tesla"]


def test_scattered_generic_overlap_with_missing_entity_does_not_escalate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "scattered.pdf"
    with pymupdf.open() as pdf:
        for label in ("Automotive count", "Vehicle delivery"):
            p = pdf.new_page(width=612, height=792)
            p.insert_text((100, 100), label)
            p.set_rotation(90)
        pdf.save(pdf_path)

    monkeypatch.setattr(
        router,
        "ask_text_pages",
        lambda q, c: {"model": "qwen3:4b", "status": "NOT_COVERED"},
    )
    monkeypatch.setattr(
        router,
        "ask_image_pages",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must not escalate")),
    )

    spacer = " " * 260
    candidates = [
        {"source": "s", "page": 1, "route": "text", "body": f"{spacer}automotive{spacer}count"},
        {"source": "s", "page": 2, "route": "text", "body": f"{spacer}vehicle{spacer}delivery"},
    ]
    result = router.route_and_answer(
        "What was Rivian's total automotive revenue and vehicle delivery count?",
        candidates,
        {"s": pdf_path},
    )
    assert result["status"] == "NOT_COVERED"
    assert result["routing_decision"]["final_route"] == "text"
    assert "text_refusal_retained_missing_entity_in_evidence" in result["routing_decision"]["reasons"]


def test_scrambled_layout_escalates_from_text_to_full_page_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "overview_slide.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=612, height=792)
        page.insert_text((100, 100), "Founded in 1941 NYSE MSM")
        page.insert_image(pymupdf.Rect(300, 200, 500, 500), stream=_png_bytes())
        page.set_rotation(90)
        pdf.save(pdf_path)

    text_calls = []
    image_calls = []

    def fake_text(question: str, candidates: list[dict]) -> dict:
        text_calls.append(question)
        return {"model": "qwen3:4b", "status": "NOT_COVERED"}

    def fake_image(question: str, candidates: list[dict], documents: dict, num_ctx: int = 8192) -> dict:
        image_calls.append(num_ctx)
        return {
            "model": "qwen2.5vl:3b",
            "status": "answered",
            "answer": "Founded in 1941, NYSE (MSM), over 2.4M SKUs.",
            "citations": [{"source": "overview", "page": 1}],
            "request_options": {"temperature": 0, "num_ctx": num_ctx},
        }

    monkeypatch.setattr(router, "ask_text_pages", fake_text)
    monkeypatch.setattr(router, "ask_image_pages", fake_image)

    candidates = [
        {"source": "overview", "page": 1, "route": "text", "body": _scrambled_slide_text()}
    ]
    result = router.route_and_answer(
        "According to Industrial Direct's overview slide, in what year was it founded, on which NYSE ticker is it listed, and how many SKUs does it offer?",
        candidates,
        {"overview": pdf_path},
    )

    assert len(text_calls) == 1
    assert image_calls == [16384]
    assert result["status"] == "answered"
    assert result["text_attempt"]["status"] == "NOT_COVERED"
    decision = result["routing_decision"]
    assert decision["initial_route"] == "text"
    assert decision["final_route"] == "vision"
    assert decision["escalated_after_text"] is True
    assert decision["final_vision_strategy"] == "full_page_for_scrambled_text_layout"
    assert "text_failed_or_refused_on_degraded_layout" in decision["reasons"]
    assert decision["per_page_assessment"][0]["is_scrambled"] is True


def test_visual_question_with_chart_routes_to_auto_crop_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "chart_slide.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((70, 120), "Capital Allocation Donut Chart", fontsize=13)
        page.insert_image(pymupdf.Rect(100, 160, 400, 360), stream=_png_bytes())
        pdf.save(pdf_path)

    def fake_post_chat(payload: dict) -> dict:
        return {"message": {"content": '{"answer":"Capex 35%","evidence_ids":["E1"]}'}}

    monkeypatch.setattr(cropper, "post_chat", fake_post_chat)

    candidates = [
        {
            "source": "deck",
            "page": 1,
            "route": "text",
            "body": "Capital Allocation Donut Chart\nCapex Dividend Share Repurchases",
        }
    ]
    result = router.route_and_answer(
        "In the donut chart, match each color-coded slice to its percentage.",
        candidates,
        {"deck": pdf_path},
    )

    assert result["status"] == "answered"
    assert result["evidence_kind"] == "auto_crop"
    assert result["crop_metadata"][0]["mode"] == "auto_crop"
    decision = result["routing_decision"]
    assert decision["final_route"] == "vision"
    assert "visual_question_cue" in decision["reasons"]
    assert "visual_region_detected" in decision["reasons"]
    assert "donut_chart" in decision["question_visual_cues"]["primary_chart_cues"]


def test_missing_crop_falls_back_cleanly_to_full_page_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "no_crop.pdf"
    with pymupdf.open() as pdf:
        # Pure text page with scrambled text and no detectable visual image/drawing crop.
        page = pdf.new_page(width=600, height=800)
        page.insert_text((40, 80), "Bar chart text summary without embedded graphic")
        pdf.save(pdf_path)

    def fake_post_chat(payload: dict) -> dict:
        assert payload["model"] == "qwen2.5vl:3b"
        assert payload["options"]["num_ctx"] == 16384
        return {"message": {"content": '{"answer":"Q4 -5%","evidence_ids":["E1"]}'}}

    monkeypatch.setattr(cropper, "post_chat", fake_post_chat)

    candidates = [
        {"source": "nocrop", "page": 1, "route": "text", "body": _scrambled_slide_text()}
    ]
    result = router.route_and_answer(
        "On the bar chart, what were the quarterly percentages?",
        candidates,
        {"nocrop": pdf_path},
    )

    assert result["status"] == "answered"
    assert result["evidence_kind"] == "full_page_fallback"
    assert result["crop_metadata"][0]["fallback_reason"] == "no_visual_region_detected"
    decision = result["routing_decision"]
    assert decision["final_route"] == "vision"
    assert "degraded_layout_with_missing_crop" in decision["reasons"]
    assert "crop_missing_fallback_to_full_page" in decision["reasons"]


def test_disable_crops_keeps_routing_fixed_for_ablation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "ablation.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_image(pymupdf.Rect(100, 160, 400, 360), stream=_png_bytes())
        pdf.save(pdf_path)

    captured = []

    def fake_image(question: str, candidates: list[dict], documents: dict, num_ctx: int = 8192) -> dict:
        captured.append(num_ctx)
        return {
            "model": "qwen2.5vl:3b",
            "status": "answered",
            "answer": "Supported",
            "citations": [{"source": "ablation", "page": 1}],
        }

    monkeypatch.setattr(router, "ask_image_pages", fake_image)

    candidates = [{"source": "ablation", "page": 1, "route": "text", "body": "Chart slide"}]
    result = router.route_and_answer(
        "What does the line chart show?",
        candidates,
        {"ablation": pdf_path},
        use_crops=False,
    )

    assert captured == [16384]
    assert result["crop_policy"] == "full_page_crops_disabled"
    assert result["routing_decision"]["final_route"] == "vision"
    assert result["routing_decision"]["final_vision_strategy"] == "full_page_crops_disabled"


def test_zero_leakage_function_signatures():
    forbidden = {"case_id", "question_id", "target_pages", "category", "expected_answer", "label"}
    for fn in (
        cropper.detect_visual_crop,
        cropper.ask_cropped_image_pages,
        router.decide_route,
        router.route_and_answer,
    ):
        params = set(inspect.signature(fn).parameters)
        assert not (params & forbidden), f"{fn.__name__} exposes forbidden params: {params & forbidden}"


def test_blocked_text_request_records_failure_reason_and_never_calls_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "readable.pdf"
    body = (
        "Annual Results Announcement for FY2024.\n"
        "Consolidated financial statements prepared under US GAAP.\n"
        "Revenue grew across all reporting segments during the period.\n"
    )
    with pymupdf.open() as pdf:
        pdf.new_page(width=600, height=800).insert_text((40, 60), body)
        pdf.save(pdf_path)

    monkeypatch.setattr(
        router,
        "ask_text_pages",
        lambda q, c: {"model": "qwen3:4b", "status": "blocked", "error": "Connection refused"},
    )
    monkeypatch.setattr(
        router,
        "ask_image_pages",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must not switch to vision on blocked text")),
    )
    monkeypatch.setattr(
        router,
        "ask_cropped_image_pages",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must not switch to vision on blocked text")),
    )

    candidates = [{"source": "report", "page": 1, "route": "text", "body": body}]
    result = router.route_and_answer("What accounting standard was used?", candidates, {"report": pdf_path})

    assert result["status"] == "blocked"
    assert result["error"] == "Connection refused"
    decision = result["routing_decision"]
    assert decision["final_route"] == "text"
    assert decision["escalated_after_text"] is False
    assert decision["execution_failed"] is True
    assert "text_request_blocked" in decision["reasons"]
    assert "readable_text_sufficient" not in decision["reasons"]


def test_blocked_text_request_on_degraded_layout_does_not_escalate_to_vision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "scrambled.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=612, height=792)
        page.insert_text((100, 100), "Founded in 1941 NYSE MSM")
        page.set_rotation(90)
        pdf.save(pdf_path)

    monkeypatch.setattr(
        router,
        "ask_text_pages",
        lambda q, c: {"model": "qwen3:4b", "status": "blocked", "error": "Ollama 500"},
    )
    monkeypatch.setattr(
        router,
        "ask_image_pages",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must not escalate a blocked text error")),
    )

    candidates = [
        {"source": "slide", "page": 1, "route": "text", "body": _scrambled_slide_text()}
    ]
    result = router.route_and_answer(
        "In what year was Industrial Direct founded and listed on NYSE?",
        candidates,
        {"slide": pdf_path},
    )

    assert result["status"] == "blocked"
    assert result["error"] == "Ollama 500"
    decision = result["routing_decision"]
    assert decision["final_route"] == "text"
    assert decision["escalated_after_text"] is False
    assert decision["execution_failed"] is True
    assert "text_request_blocked" in decision["reasons"]
    assert "readable_text_sufficient" not in decision["reasons"]


def test_blocked_vision_request_preserves_error_and_records_failure_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "chart.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((70, 120), "Capital Allocation Donut Chart", fontsize=13)
        page.insert_image(pymupdf.Rect(100, 160, 400, 360), stream=_png_bytes())
        pdf.save(pdf_path)

    calls = []

    def fail_post_chat(payload: dict) -> dict:
        calls.append(payload["options"]["num_ctx"])
        raise OSError("context length exceeded")

    monkeypatch.setattr(cropper, "post_chat", fail_post_chat)
    candidates = [
        {"source": "deck", "page": 1, "route": "text", "body": "Capital Allocation Donut Chart"}
    ]
    result = router.route_and_answer(
        "Match each slice on the donut chart",
        candidates,
        {"deck": pdf_path},
    )

    assert calls == [16384]  # Single attempt; never retries or silently lowers num_ctx.
    assert result["status"] == "blocked"
    assert "context length exceeded" in result["error"]
    decision = result["routing_decision"]
    assert decision["final_route"] == "vision"
    assert decision["execution_failed"] is True
    assert "vision_request_blocked" in decision["reasons"]


def test_blocked_vision_after_valid_text_not_covered_preserves_both_and_records_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "overview.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=612, height=792)
        page.insert_text((100, 100), "Founded in 1941 NYSE MSM")
        page.set_rotation(90)
        pdf.save(pdf_path)

    monkeypatch.setattr(
        router,
        "ask_text_pages",
        lambda q, c: {"model": "qwen3:4b", "status": "NOT_COVERED"},
    )
    monkeypatch.setattr(
        router,
        "ask_image_pages",
        lambda q, c, d, num_ctx=8192: {
            "model": "qwen2.5vl:3b",
            "status": "blocked",
            "error": "GPU OOM",
            "request_options": {"temperature": 0, "num_ctx": num_ctx},
        },
    )

    candidates = [
        {"source": "overview", "page": 1, "route": "text", "body": _scrambled_slide_text()}
    ]
    result = router.route_and_answer(
        "According to Industrial Direct's overview slide, in what year was it founded on NYSE?",
        candidates,
        {"overview": pdf_path},
    )

    assert result["status"] == "blocked"
    assert result["error"] == "GPU OOM"
    assert result["text_attempt"]["status"] == "NOT_COVERED"
    decision = result["routing_decision"]
    assert decision["final_route"] == "vision"
    assert decision["escalated_after_text"] is True
    assert decision["execution_failed"] is True
    assert "vision_request_blocked" in decision["reasons"]
