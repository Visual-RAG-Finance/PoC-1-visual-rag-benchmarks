"""CPU-only unit tests for E4 automatic visual cropping and fallback logging."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src.vision import cropper


def _png_bytes(width: int = 80, height: int = 60, rgb: tuple[int, int, int] = (30, 90, 180)) -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.set_rect(pix.irect, rgb)
    return pix.tobytes("png")


def test_auto_crop_preserves_header_units_and_legend_on_unrotated_page(tmp_path: Path):
    pdf_path = tmp_path / "chart.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((70, 120), "Capital Allocation Priorities ($ in millions)", fontsize=14)
        page.insert_image(pymupdf.Rect(100, 160, 420, 360), stream=_png_bytes(160, 100))
        page.insert_text((110, 385), "Legend: Dividends 40% | Capex 35% | M&A 25%", fontsize=10)
        page.insert_text((60, 700), "Unrelated footnote paragraph far below the chart.", fontsize=10)
        pdf.save(pdf_path)

    with pymupdf.open(pdf_path) as pdf:
        info = cropper.detect_visual_crop(pdf[0], question="What does the Capital Allocation chart show?")

    assert info["mode"] == "auto_crop"
    assert info["fallback_reason"] is None
    assert info["page_rotation"] == 0
    x0, y0, x1, y1 = info["crop_rect_pts"]
    # Preserves header above y=120, chart [100..420, 160..360], and legend below y=385.
    assert y0 <= 115
    assert y1 >= 385
    # Excludes distant unrelated prose near y=700.
    assert y1 < 650
    assert info["crop_area_ratio"] < 0.70
    assert (info["preserved_context"]["header"] + info["preserved_context"]["unit"]) >= 1


def test_auto_crop_transforms_coordinates_on_90_degree_rotated_page(tmp_path: Path):
    pdf_path = tmp_path / "rotated_slide.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=612, height=792)
        # Insert raster and title in unrotated mediabox space, then rotate 90 degrees.
        page.insert_image(pymupdf.Rect(180, 120, 400, 440), stream=_png_bytes(120, 120))
        page.insert_text((110, 140), "QUARTERLY BAR CHART (YoY %)", fontsize=12)
        page.set_rotation(90)
        pdf.save(pdf_path)

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[0]
        assert page.rotation == 90
        assert (round(page.rect.width), round(page.rect.height)) == (792, 612)
        image_bytes, info = cropper.render_page_evidence(page, question="bar chart YoY")

    assert info["mode"] == "auto_crop"
    assert info["page_rotation"] == 90
    assert info["image_dpi"] == 160
    x0, y0, x1, y1 = info["crop_rect_pts"]
    assert 0 <= x0 < x1 <= 792
    assert 0 <= y0 < y1 <= 612
    assert len(image_bytes) > 0


def test_auto_crop_detects_vector_chart_cluster_and_excludes_distant_prose(tmp_path: Path):
    pdf_path = tmp_path / "vector_chart.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((120, 130), "Five-Year Stock Performance Graph ($100 invested)", fontsize=12)
        shape = page.new_shape()
        shape.draw_rect(pymupdf.Rect(90, 155, 510, 380))
        shape.draw_line((110, 350), (480, 190))
        shape.draw_line((110, 350), (480, 260))
        shape.finish(color=(0.1, 0.2, 0.7), width=1.5)
        shape.commit()
        page.insert_text((110, 395), "2019   2020   2021   2022   2023   2024", fontsize=9)
        page.insert_text((60, 680), "Distant narrative text unrelated to the chart.", fontsize=10)
        pdf.save(pdf_path)

    with pymupdf.open(pdf_path) as pdf:
        info = cropper.detect_visual_crop(pdf[0], question="Rank the stock performance graph values")

    assert info["mode"] == "auto_crop"
    assert info["fallback_reason"] is None
    x0, y0, x1, y1 = info["crop_rect_pts"]
    assert y0 <= 125
    assert y1 >= 395
    assert y1 < 640


def test_full_page_fallback_reasons_are_recorded(tmp_path: Path):
    # 1. Scanned full-page raster image >= 80% area
    scan_pdf = tmp_path / "scan.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_image(pymupdf.Rect(10, 10, 590, 790), stream=_png_bytes(100, 140))
        pdf.save(scan_pdf)
    with pymupdf.open(scan_pdf) as pdf:
        scan_info = cropper.detect_visual_crop(pdf[0])
    assert scan_info["mode"] == "full_page_fallback"
    assert scan_info["fallback_reason"] == "scanned_full_page_image"
    assert scan_info["crop_rect_pts"] == [0.0, 0.0, 600.0, 800.0]

    # 2. Pure text page -> no visual region detected
    text_pdf = tmp_path / "prose.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((50, 80), "Consolidated results prepared under US GAAP.", fontsize=11)
        pdf.save(text_pdf)
    with pymupdf.open(text_pdf) as pdf:
        text_info = cropper.detect_visual_crop(pdf[0])
    assert text_info["mode"] == "full_page_fallback"
    assert text_info["fallback_reason"] == "no_visual_region_detected"

    # 3. Large visual region + context covering >= 85% of page
    dense_pdf = tmp_path / "almost_full.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        page.insert_text((40, 40), "Full-Page Financial Schedule ($ in thousands)", fontsize=12)
        page.insert_image(pymupdf.Rect(20, 70, 580, 730), stream=_png_bytes(140, 160))
        page.insert_text((40, 760), "Notes and totals", fontsize=10)
        pdf.save(dense_pdf)
    with pymupdf.open(dense_pdf) as pdf:
        dense_info = cropper.detect_visual_crop(pdf[0])
    assert dense_info["mode"] == "full_page_fallback"
    assert dense_info["fallback_reason"] in {
        "scanned_full_page_image",
        "crop_covers_most_of_page",
    }


def test_ask_cropped_image_pages_reuses_evidence_ids_and_vision_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pdf_path = tmp_path / "deck.pdf"
    with pymupdf.open() as pdf:
        p1 = pdf.new_page(width=600, height=800)
        p1.insert_text((60, 120), "Donut Chart ($1.7B)", fontsize=13)
        p1.insert_image(pymupdf.Rect(100, 150, 380, 360), stream=_png_bytes(120, 100))
        p2 = pdf.new_page(width=600, height=800)
        p2.insert_text((60, 100), "Text-only appendix page without charts.", fontsize=11)
        pdf.save(pdf_path)

    requests = []

    def fake_post_chat(payload: dict) -> dict:
        requests.append(payload)
        return {"message": {"content": '{"answer":"Dividends 40%","evidence_ids":["E1"]}'}}

    monkeypatch.setattr(cropper, "post_chat", fake_post_chat)
    candidates = [
        {"source": "deck", "page": 1, "route": "text"},
        {"source": "deck", "page": 2, "route": "text"},
    ]
    result = cropper.ask_cropped_image_pages(
        "Match each slice on the donut chart",
        candidates,
        {"deck": pdf_path},
        save_images_dir=tmp_path / "saved",
    )

    assert result["status"] == "answered"
    assert result["citations"] == [{"source": "deck", "page": 1}]
    assert result["model"] == "qwen2.5vl:3b"
    assert result["image_dpi"] == 160
    assert result["request_options"] == {"temperature": 0, "num_ctx": 16384}
    assert result["evidence_kind"] == "mixed_auto_crop_and_full_page"
    assert len(result["crop_metadata"]) == 2
    assert result["crop_metadata"][0]["evidence_id"] == "E1"
    assert result["crop_metadata"][0]["mode"] == "auto_crop"
    assert result["crop_metadata"][1]["evidence_id"] == "E2"
    assert result["crop_metadata"][1]["mode"] == "full_page_fallback"
    assert result["crop_metadata"][1]["fallback_reason"] == "no_visual_region_detected"
    assert len(requests[0]["messages"][0]["images"]) == 2
    assert (tmp_path / "saved" / result["crop_metadata"][0]["saved_image"]).is_file()


def test_manual_crop_helper_is_strictly_marked_diagnostic_only(tmp_path: Path):
    pdf_path = tmp_path / "manual.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page(width=600, height=800).insert_text((50, 50), "Header")
        pdf.save(pdf_path)

    img, meta = cropper.render_diagnostic_manual_crop(pdf_path, 1, [20, 20, 300, 200])
    assert len(img) > 0
    assert meta["diagnostic_only"] is True
    assert meta["evidence_kind"] == "manual_crop_diagnostic"
    assert meta["crop_rect_pts"] == [20.0, 20.0, 300.0, 200.0]
    assert meta["image_dpi"] == 160


@pytest.mark.parametrize("label", ["2024", "Q1", "-5%", "USD"])
def test_auto_crop_preserves_short_financial_labels_near_lower_page_and_excludes_footers(
    tmp_path: Path, label: str
):
    pdf_path = tmp_path / f"lower_chart_{label.replace('%', 'pct')}.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        shape = page.new_shape()
        shape.draw_rect(pymupdf.Rect(100, 400, 500, 620))
        shape.finish(color=(0.1, 0.2, 0.6), width=1.5)
        shape.commit()
        page.insert_text((150, 660), label, fontsize=11)
        # Genuine page footers near the bottom edge must remain excluded.
        page.insert_text((260, 775), "Page 12", fontsize=9)
        page.insert_text((440, 775), "12 investor.example.com", fontsize=9)
        pdf.save(pdf_path)

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[0]
        info = cropper.detect_visual_crop(page)
        crop_rect = pymupdf.Rect(info["crop_rect_pts"])
        (label_rect,) = page.search_for(label)
        (page_footer_rect,) = page.search_for("Page 12")
        (url_footer_rect,) = page.search_for("12 investor.example.com")

    assert info["mode"] == "auto_crop"
    assert info["fallback_reason"] is None
    assert crop_rect.contains(label_rect), (
        f"Crop {crop_rect} excluded complete bbox {label_rect} of label {label!r}"
    )
    assert not crop_rect.intersects(page_footer_rect)
    assert not crop_rect.intersects(url_footer_rect)


def test_auto_crop_excludes_explicit_page_footer_even_close_below_chart(tmp_path: Path):
    pdf_path = tmp_path / "close_footer.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=800)
        shape = page.new_shape()
        shape.draw_rect(pymupdf.Rect(100, 400, 500, 620))
        shape.finish(color=(0.1, 0.2, 0.6), width=1.5)
        shape.commit()
        page.insert_text((150, 650), "2024", fontsize=11)
        page.insert_text((250, 685), "Page 7 of 20", fontsize=9)
        page.insert_text((410, 705), "7 investor.example.com", fontsize=9)
        page.insert_text((550, 775), "7", fontsize=9)
        pdf.save(pdf_path)

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[0]
        info = cropper.detect_visual_crop(page)
        crop_rect = pymupdf.Rect(info["crop_rect_pts"])
        (label_rect,) = page.search_for("2024")
        (page_footer_rect,) = page.search_for("Page 7 of 20")
        (url_footer_rect,) = page.search_for("7 investor.example.com")
        bare_num_rect = [r for r in page.search_for("7") if r.y0 > 750][0]

    assert info["mode"] == "auto_crop"
    assert crop_rect.contains(label_rect)
    assert not crop_rect.intersects(page_footer_rect)
    assert not crop_rect.intersects(url_footer_rect)
    assert not crop_rect.intersects(bare_num_rect)
