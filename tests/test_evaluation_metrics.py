"""CPU-only unit tests for src.evaluation.metrics and src.core.telemetry."""

from __future__ import annotations

import pytest

from src.core.telemetry import HardwareTracker
from src.evaluation.metrics import (
    compute_avg_latency,
    compute_refusal_metrics,
    compute_retrieval_metrics,
    render_report_md,
)


def test_compute_retrieval_metrics_and_refusal() -> None:
    records = [
        {
            "id": "Q01",
            "category": "digital_prose",
            "expected_page_ids": ["docA::p1"],
            "candidates": [{"page_id": "docA::p1"}, {"page_id": "docA::p2"}],
            "retrieval_seconds": 0.01,
            "text_result": {"status": "answered", "latency_s": 2.0},
        },
        {
            "id": "Q02",
            "category": "complex_table",
            "expected_page_ids": ["docB::p4", "docB::p5"],
            "candidates": [
                {"page_id": "docB::p1"},
                {"page_id": "docB::p4"},
                {"page_id": "docB::p5"},
            ],
            "retrieval_seconds": 0.02,
            "text_result": {"status": "answered", "latency_s": 4.0},
        },
        {
            "id": "Q03",
            "category": "visual_chart",
            "expected_page_ids": ["docC::p9"],
            "candidates": [{"page_id": "docC::p1"}],
            "retrieval_seconds": 0.01,
        },
        {
            "id": "Q21",
            "category": "out_of_scope",
            "expected_page_ids": [],
            "candidates": [],
            "retrieval_seconds": 0.01,
            "text_result": {"status": "NOT_COVERED", "latency_s": 0.0},
        },
    ]
    metrics = compute_retrieval_metrics(records)
    overall = metrics["overall"]
    assert overall["count"] == 3
    assert overall["hit_at_1_count"] == 1
    assert overall["hit_at_5_count"] == 2
    assert overall["hit_at_1"] == pytest.approx(1 / 3, abs=1e-4)
    assert overall["hit_at_5"] == pytest.approx(2 / 3, abs=1e-4)
    assert overall["recall_at_5"] == pytest.approx(2 / 3, abs=1e-4)
    assert overall["mrr"] == pytest.approx((1.0 + 0.5 + 0.0) / 3, abs=1e-4)

    refusal = compute_refusal_metrics(records, "text_result")
    assert refusal == {"count": 1, "refused": 1, "refusal_rate": 1.0}
    assert compute_avg_latency(records, "text_result") == pytest.approx(2.013, abs=1e-3)


def test_hardware_tracker_and_render_report_md() -> None:
    tracker = HardwareTracker(peak_ram_mb=100.0, peak_vram_mb=500)
    tracker.record_track_vram("text", 1800)
    tracker.record_track_vram("visual", 2400)
    hw_dict = tracker.to_summary_dict()
    assert hw_dict["peak_vram_mb"] >= 2400
    assert hw_dict["peak_vram_by_track"] == {"text_mb": 1800, "visual_mb": 2400}

    summary = {
        "index": {
            "index_seconds": 1.2,
            "ocr_seconds": 0.4,
            "total_pages": 10,
            "index_disk_bytes": 1024 * 1024,
            "auto_rotated_pages": [],
        },
        "retrieval": {
            "overall": {
                "count": 1,
                "hit_at_1_count": 1,
                "hit_at_5_count": 1,
                "hit_at_1": 1.0,
                "hit_at_5": 1.0,
                "recall_at_5": 1.0,
                "mrr": 1.0,
            }
        },
        "hardware": hw_dict,
    }
    records = [
        {
            "id": "Q01",
            "category": "digital_prose",
            "expected_page_ids": ["doc::p1"],
            "candidates": [{"page_id": "doc::p1"}],
            "chosen_route": "text",
            "text_result": {"status": "answered", "answer": "$100"},
            "visual_result": {"status": "answered", "answer": "$100"},
            "expected_answer": "$100",
        }
    ]
    md = render_report_md(records, summary)
    assert "Story 1 Dual-Route Benchmark Report (10 Pages / 1 Questions)" in md
    assert "| Q01 | digital_prose | doc::p1 | doc::p1 | text | $100 | $100 | $100 |" in md
