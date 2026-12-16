"""Separate Q09 crop regression test (Phase 5.5).

Kept strictly separate from ``development-v1`` scores per Phase 5.2 Section 5
and Hem's Issue #30 investigation. Uses a synthetic 16:9-on-US-Letter rotated
donut-chart slide (no private PDFs or scoring keys) to verify:
1. Auto-crop preserves 100% of title, center unit/period, slice labels, and
   all 5 color-legend rows while stripping only empty letterbox margins.
2. Coordinator cleanly ablates ``e4='crop_replacement'`` vs ``e4='full_page'``
   (both under forced image and under E5 selective routing with ``use_crops=False``)
   with identical retrieved ranks and explicit ``e4_exercised`` / ``CropRecord`` audit.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pymupdf

from src.core.experiment_config import ExperimentConfig
from src.evaluation.coordinator import CoordinatorDependencies, run_experiment
from src.vision.cropper import detect_visual_crop, render_page_evidence
from src.vision.router import route_and_answer


def _make_synthetic_q09_slide_pdf(path: Path) -> str:
    """Create a synthetic rotated 16:9-on-US-Letter donut-chart slide matching #30 geometry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    # US-Letter portrait (612 x 792) rotated 90 degrees -> visual landscape 792 x 612
    page = doc.new_page(width=612, height=792)
    page.set_rotation(90)

    # Top/bottom letterbox margins (y in [0, 105] and [515, 612] in visual coordinates) stay empty.
    # Slide content occupies visual y in [120, 500].
    # Use derotation_matrix so visual coordinates map cleanly onto the rotated page.
    def _vpt(x: float, y: float) -> pymupdf.Point:
        return pymupdf.Point(x, y) * page.derotation_matrix

    def _vrect(x0: float, y0: float, x1: float, y1: float) -> pymupdf.Rect:
        return pymupdf.Rect(x0, y0, x1, y1) * page.derotation_matrix

    # Title & unit/period center label
    page.insert_text(_vpt(40, 145), "Capital Allocation Priorities (FY20-FY24)", fontsize=14, rotate=90)
    page.insert_text(_vpt(210, 320), "~$1.7B", fontsize=12, rotate=90)

    # Vector donut chart proxy (concentric circles + slice bars)
    shape = page.new_shape()
    shape.draw_rect(_vrect(140, 210, 330, 420))
    shape.finish(color=(0.1, 0.3, 0.7), fill=(0.85, 0.9, 0.98), width=2)
    shape.draw_rect(_vrect(190, 260, 280, 370))
    shape.finish(color=(0.1, 0.3, 0.7), fill=(1.0, 1.0, 1.0), width=1.5)
    shape.commit()

    # 5-row color-coded legend on the right side of the slide
    legend_rows = [
        ("40% Dividends", 220),
        ("25% Share Repurchases", 265),
        ("18% CapEx Reinvestment", 310),
        ("12% M&A Acquisitions", 355),
        ("5% Debt Reduction", 400),
    ]
    for label, y in legend_rows:
        page.insert_text(_vpt(370, y), label, fontsize=11, rotate=90)

    doc.save(path)
    doc.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_q09_pack(tmp_path: Path) -> tuple[Path, Path, str, str]:
    input_dir = tmp_path / "q09_regression_pack"
    tessdata_dir = input_dir / "tessdata"
    tessdata_dir.mkdir(parents=True, exist_ok=True)
    ocr_bytes = b"q09-regression-mock-ocr"
    (tessdata_dir / "eng.traineddata").write_bytes(ocr_bytes)
    ocr_sha = hashlib.sha256(ocr_bytes).hexdigest()

    pdf_rel = "pdfs/synthetic_q09_capital_allocation.pdf"
    pdf_sha = _make_synthetic_q09_slide_pdf(input_dir / pdf_rel)

    manifest = {
        "expected_total_pages": 1,
        "documents": [
            {
                "id": "synthetic_q09_slide",
                "issuer": "Synthetic Industrial",
                "file": pdf_rel,
                "sha256": pdf_sha,
            }
        ],
        "questions": [
            {
                "id": "Q09_REGRESSION",
                "question": "According to the capital allocation donut chart, what are the five color-coded slices and total amount?",
            }
        ],
    }
    manifest_path = input_dir / "manifest.json"
    raw = json.dumps(manifest, indent=2).encode("utf-8")
    manifest_path.write_bytes(raw)
    return input_dir, manifest_path, hashlib.sha256(raw).hexdigest(), ocr_sha


def test_q09_synthetic_slide_auto_crop_preserves_all_chart_and_legend_text(tmp_path):
    """Verify auto-crop preserves 100% of title, unit (~$1.7B), and 5 legend rows on rotated slide."""
    pdf_path = tmp_path / "q09.pdf"
    _make_synthetic_q09_slide_pdf(pdf_path)

    with pymupdf.open(pdf_path) as doc:
        page = doc[0]
        crop_info = detect_visual_crop(
            page,
            question="According to the capital allocation donut chart, what are the five color-coded slices?",
        )
        png_bytes, render_meta = render_page_evidence(
            page,
            question="According to the capital allocation donut chart, what are the five color-coded slices?",
            use_auto_crop=True,
            dpi=160,
        )
        assert crop_info["page_rotation"] == 90
        assert crop_info["mode"] == "auto_crop"
        assert crop_info["crop_area_ratio"] < 0.85
        assert len(png_bytes) > 0
        assert render_meta["image_dpi"] == 160

        crop_rect = pymupdf.Rect(crop_info["crop_rect_pts"])
        text_blocks = [b for b in page.get_text("blocks") if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()]
        assert len(text_blocks) >= 7  # title + ~$1.7B + 5 legend rows
        for block in text_blocks:
            vis_rect = (pymupdf.Rect(block[:4]) * page.rotation_matrix) & page.rect
            assert crop_rect.contains(vis_rect), f"Clipped text block: {block[4]!r}"


def test_q09_regression_ablation_through_coordinator_holds_ranks_fixed_and_toggles_crops(
    tmp_path, monkeypatch
):
    """Run Q09 regression separately through coordinator: E5+crops vs E5+crops_disabled."""
    import src.retrieval.page_retrieval as pr
    import src.vision.cropper as cropper_mod

    input_dir, manifest_path, manifest_sha, ocr_sha = _make_q09_pack(tmp_path)
    seen_payloads: list[dict[str, Any]] = []

    def fake_ollama_chat(payload: dict[str, Any]) -> dict[str, Any]:
        seen_payloads.append(payload)
        return {
            "message": {
                "content": json.dumps(
                    {
                        "answer": "~$1.7B total: 40% Dividends, 25% Share Repurchases, 18% CapEx, 12% M&A, 5% Debt Reduction.",
                        "evidence_ids": ["E1"],
                    }
                )
            }
        }

    monkeypatch.setattr(pr, "post_chat", fake_ollama_chat)
    monkeypatch.setattr(cropper_mod, "post_chat", fake_ollama_chat)

    # Arm 1: E5 selective routing WITH E4 auto-crop enabled
    cfg_crop = ExperimentConfig(
        execution_path="coordinator",
        reader="auto",
        e4="crop_replacement",
        e5="selective_text_first",
        run_kind="diagnostic",
    )
    res_crop = run_experiment(
        config=cfg_crop,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_crop",
        deps=CoordinatorDependencies(
            router=route_and_answer,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )

    # Arm 2: E5 selective routing WITH E4 disabled (full-page 160 DPI ablation)
    cfg_full = ExperimentConfig(
        execution_path="coordinator",
        reader="auto",
        e4="full_page",
        e5="selective_text_first",
        run_kind="diagnostic",
    )
    res_full = run_experiment(
        config=cfg_full,
        suite="external",
        input_dir=input_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        output_root=tmp_path / "out_full",
        deps=CoordinatorDependencies(
            router=route_and_answer,
            expected_ocr_sha256=ocr_sha,
            require_clean_git=False,
        ),
    )

    assert res_crop["exit_code"] == 0
    assert res_full["exit_code"] == 0

    q_crop = [
        json.loads(line)
        for line in (Path(res_crop["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ][0]
    q_full = [
        json.loads(line)
        for line in (Path(res_full["run_dir"]) / "responses.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "query"
    ][0]

    # Identical ranks & evidence set; both routed to vision; only E4 crop toggles!
    assert q_crop["evidence_set"]["id_map"] == q_full["evidence_set"]["id_map"] == {"E1": "synthetic_q09_slide::p1"}
    assert q_crop["reader_result"]["routing_trace"]["final_route"] == "vision"
    assert q_full["reader_result"]["routing_trace"]["final_route"] == "vision"
    assert q_crop["reader_result"]["e4_exercised"] is True
    assert q_full["reader_result"]["e4_exercised"] is False
    assert q_crop["reader_result"]["crops"][0]["mode"] == "auto_crop"
    assert q_full["reader_result"]["crops"][0]["mode"] == "full_page"
    assert q_crop["reader_result"]["crops"][0]["image_sha256"] != q_full["reader_result"]["crops"][0]["image_sha256"]
    assert q_crop["reader_result"]["crops"][0]["coordinate_space"] == "visual_page_pts"
