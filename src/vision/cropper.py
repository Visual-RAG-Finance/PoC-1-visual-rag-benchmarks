"""Automatic visual-region cropping with context preservation and fallback logging (E4).

Reuses the existing E1..E3 evidence IDs, source/page metadata, JSON schema, and Ollama
client from ``src.retrieval.page_retrieval`` without altering shared runner files.
"""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

from src.retrieval.page_retrieval import PAGE_SET_FIELDS, post_chat, verified_page_set

if TYPE_CHECKING:
    import pymupdf

VISION_MODEL = "qwen2.5vl:3b"
VISION_NUM_CTX = 16384
SOURCE_DPI = 160

# General-purpose geometry thresholds expressed as fractions of visual page area/size.
FULL_PAGE_SCAN_AREA_RATIO = 0.80
MAX_EFFECTIVE_CROP_AREA_RATIO = 0.85
MIN_RASTER_AREA_RATIO = 0.025
MIN_CLUSTER_AREA_RATIO = 0.025
MAX_BACKGROUND_DRAWING_AREA_RATIO = 0.70
MIN_DRAWING_SIDE_PTS = 5.0
CLUSTER_MERGE_GAP_PTS = 30.0
CROP_PADDING_PTS = 14.0

# Context-expansion distances (in visual PDF points) for headers, units, axes, and legends.
HEADER_LOOKBACK_PTS = 90.0
TOP_BANNER_MAX_Y_RATIO = 0.25
SIDE_LABEL_MARGIN_PTS = 110.0
BOTTOM_LABEL_MARGIN_PTS = 75.0
TOP_LABEL_MARGIN_PTS = 55.0

UNIT_SCALE_PATTERN = re.compile(
    r"(?:\$|us\$|usd|eur|gbp|frw|rwf|rupees?|rs\.?|%|\bin\s+(?:thousands?|millions?|billions?)"
    r"|'000|\b(?:fy\s*20\d{2}|20\d{2}|[1-4]q|q[1-4])\b|\b(?:million|billion|thousand)\b)",
    re.IGNORECASE,
)
EXPLICIT_FOOTER_PATTERN = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|"
    r"\d{1,3}\s+[a-z0-9.-]+\.[a-z]{2,}|"
    r"[a-z0-9.-]+\.[a-z]{2,}\s+\d{1,3}|"
    r"(?:©|copyright)\b.*)$",
    re.IGNORECASE,
)
BARE_PAGE_NUMBER_PATTERN = re.compile(r"^\d{1,3}$")
FOOTER_ZONE_MIN_Y_RATIO = 0.78
BOTTOM_MARGIN_Y_RATIO = 0.88
TIGHT_AXIS_GAP_PTS = 40.0
QUERY_STOP_WORDS = frozenset(
    {
        "about",
        "according",
        "after",
        "amount",
        "and",
        "are",
        "based",
        "both",
        "chart",
        "compare",
        "did",
        "does",
        "each",
        "ended",
        "for",
        "from",
        "give",
        "graph",
        "had",
        "have",
        "how",
        "into",
        "its",
        "match",
        "much",
        "page",
        "percent",
        "percentage",
        "please",
        "represent",
        "share",
        "show",
        "slide",
        "state",
        "table",
        "than",
        "that",
        "the",
        "their",
        "them",
        "this",
        "total",
        "under",
        "using",
        "value",
        "values",
        "visual",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "year",
    }
)


def _rect_area(rect: pymupdf.Rect) -> float:
    return max(0.0, float(rect.width)) * max(0.0, float(rect.height))


def _round_rect(rect: pymupdf.Rect) -> list[float]:
    return [round(float(rect.x0), 2), round(float(rect.y0), 2),
            round(float(rect.x1), 2), round(float(rect.y1), 2)]


def _to_visual_rect(rect: pymupdf.Rect, page: pymupdf.Page) -> pymupdf.Rect:
    """Transform an unrotated mediabox rectangle into visual ``page.rect`` coordinates."""
    transformed = (rect * page.rotation_matrix) & page.rect
    return transformed


def _is_thin_banner_or_rule(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> bool:
    """Filter full-width decorative bars, slide header stripes, and thin edge rules."""
    width_ratio = rect.width / max(page_rect.width, 1.0)
    height_ratio = rect.height / max(page_rect.height, 1.0)
    if width_ratio >= 0.88 and height_ratio <= 0.12:
        return True
    if height_ratio >= 0.88 and width_ratio <= 0.08:
        return True
    if rect.height <= 4.0 or rect.width <= 4.0:
        return True
    return False


def _is_edge_decoration(rect: pymupdf.Rect, page_rect: pymupdf.Rect, page_area: float) -> bool:
    """Ignore tiny template accent bars/logos pinned along the outer page margins."""
    area_ratio = _rect_area(rect) / max(page_area, 1.0)
    if area_ratio >= 0.005:
        return False
    near_left = rect.x1 <= page_rect.width * 0.06
    near_right = rect.x0 >= page_rect.width * 0.94
    near_top = rect.y1 <= page_rect.height * 0.08
    near_bottom = rect.y0 >= page_rect.height * 0.90
    return near_left or near_right or near_top or near_bottom


def _rects_close(a: pymupdf.Rect, b: pymupdf.Rect, gap: float) -> bool:
    return not (
        a.x1 + gap < b.x0
        or b.x1 + gap < a.x0
        or a.y1 + gap < b.y0
        or b.y1 + gap < a.y0
    )


def _merge_nearby_rects(rects: list[pymupdf.Rect], gap: float) -> list[pymupdf.Rect]:
    """Iteratively merge overlapping or nearby rectangles into connected clusters."""
    import pymupdf

    clusters = [pymupdf.Rect(rect) for rect in rects if not rect.is_empty]
    changed = True
    while changed:
        changed = False
        merged: list[pymupdf.Rect] = []
        used = [False] * len(clusters)
        for i, current in enumerate(clusters):
            if used[i]:
                continue
            box = pymupdf.Rect(current)
            used[i] = True
            for j in range(i + 1, len(clusters)):
                if not used[j] and _rects_close(box, clusters[j], gap):
                    box |= clusters[j]
                    used[j] = True
                    changed = True
            merged.append(box)
        clusters = merged
    return clusters


def _extract_visual_text_blocks(page: pymupdf.Page) -> list[dict]:
    """Extract non-empty text blocks in visual ``page.rect`` coordinates."""
    import pymupdf

    blocks = []
    for block in page.get_text("blocks"):
        if len(block) < 7 or block[6] != 0:
            continue
        text = " ".join(str(block[4]).split())
        if not text:
            continue
        rect = _to_visual_rect(pymupdf.Rect(block[:4]), page)
        if rect.is_empty:
            continue
        blocks.append({"rect": rect, "text": text, "words": text.split()})
    return blocks


def _is_footer_noise(
    block: dict,
    page_rect: pymupdf.Rect,
    region: pymupdf.Rect | None = None,
) -> bool:
    """Distinguish genuine page footers from short financial axis/legend labels.

    Uses both label context (explicit page/URL/copyright footers vs. bare 1–3 digit
    page numbers) and spatial proximity to the visual region so short financial
    labels (e.g., years, quarters, signed percentages, currency codes) near a chart
    are preserved while bottom-margin page footers stay excluded.
    """
    rect = block["rect"]
    if rect.y0 < page_rect.height * FOOTER_ZONE_MIN_Y_RATIO:
        return False

    text = block["text"].strip()
    if not text:
        return True

    # Explicit page/URL/copyright footers are excluded anywhere in the lower footer zone.
    if EXPLICIT_FOOTER_PATTERN.match(text):
        return True

    # Bare 1–3 digit integers in the bottom margin (away from the figure's immediate
    # axis band) are treated as page numbers; 4-digit years, signed/percent tokens,
    # quarters, and currency codes never match this pattern.
    if BARE_PAGE_NUMBER_PATTERN.match(text):
        in_bottom_margin = rect.y0 >= page_rect.height * BOTTOM_MARGIN_Y_RATIO
        if region is None:
            return in_bottom_margin
        vertical_gap = rect.y0 - region.y1
        horizontally_aligned = (
            rect.x1 >= region.x0 - 30.0 and rect.x0 <= region.x1 + 30.0
        )
        if vertical_gap > BOTTOM_LABEL_MARGIN_PTS:
            return True
        if in_bottom_margin and (vertical_gap > TIGHT_AXIS_GAP_PTS or not horizontally_aligned):
            return True

    return False


def _question_terms(question: str | None) -> set[str]:
    if not question:
        return set()
    tokens = re.findall(r"[a-z0-9]{3,}", question.casefold())
    return {token for token in tokens if token not in QUERY_STOP_WORDS}


def _block_overlap_score(rect: pymupdf.Rect, text_blocks: list[dict], terms: set[str]) -> int:
    if not terms:
        return 0
    expanded = rect + (-SIDE_LABEL_MARGIN_PTS, -HEADER_LOOKBACK_PTS,
                       SIDE_LABEL_MARGIN_PTS, BOTTOM_LABEL_MARGIN_PTS)
    hits = set()
    for block in text_blocks:
        if block["rect"].intersects(expanded):
            words = set(re.findall(r"[a-z0-9]{3,}", block["text"].casefold()))
            hits.update(terms & words)
    return len(hits)


def _expand_crop_with_context(
    region: pymupdf.Rect,
    text_blocks: list[dict],
    page_rect: pymupdf.Rect,
) -> tuple[pymupdf.Rect, dict]:
    """Expand a detected visual region to preserve headers, units, axes, and legends."""
    import pymupdf

    expanded = pymupdf.Rect(region)
    context_counts = {"header": 0, "unit": 0, "axis_or_label": 0, "legend": 0}
    absorbed_indices: set[int] = set()

    # Pass 1: absorb nearby axis labels, legends, callouts, and unit lines around the figure.
    # Iterate twice so a label slightly outside an already-absorbed callout stays intact.
    for _ in range(2):
        for idx, block in enumerate(text_blocks):
            if idx in absorbed_indices or _is_footer_noise(block, page_rect, region):
                continue
            rect = block["rect"]
            text = block["text"]
            word_count = len(block["words"])

            horizontally_aligned = (
                rect.x1 >= expanded.x0 - SIDE_LABEL_MARGIN_PTS
                and rect.x0 <= expanded.x1 + SIDE_LABEL_MARGIN_PTS
            )
            vertically_aligned = (
                rect.y1 >= expanded.y0 - TOP_LABEL_MARGIN_PTS
                and rect.y0 <= expanded.y1 + BOTTOM_LABEL_MARGIN_PTS
            )
            inside = expanded.intersects(rect)
            near_side = (
                rect.y0 >= expanded.y0 - 25.0
                and rect.y1 <= expanded.y1 + 25.0
                and (
                    0.0 <= expanded.x0 - rect.x1 <= SIDE_LABEL_MARGIN_PTS
                    or 0.0 <= rect.x0 - expanded.x1 <= SIDE_LABEL_MARGIN_PTS
                )
            )
            near_bottom = (
                horizontally_aligned
                and 0.0 <= rect.y0 - expanded.y1 <= BOTTOM_LABEL_MARGIN_PTS
            )
            near_top = (
                horizontally_aligned
                and 0.0 <= expanded.y0 - rect.y1 <= HEADER_LOOKBACK_PTS
            )

            has_unit = bool(UNIT_SCALE_PATTERN.search(text))
            is_short_label = word_count <= 14

            if inside or (near_side and is_short_label):
                expanded |= rect
                absorbed_indices.add(idx)
                if has_unit:
                    context_counts["unit"] += 1
                else:
                    context_counts["axis_or_label"] += 1
            elif near_bottom and (is_short_label or has_unit):
                expanded |= rect
                absorbed_indices.add(idx)
                if has_unit:
                    context_counts["unit"] += 1
                else:
                    context_counts["legend"] += 1
            elif near_top and (word_count <= 24 or has_unit):
                expanded |= rect
                absorbed_indices.add(idx)
                if has_unit:
                    context_counts["unit"] += 1
                else:
                    context_counts["header"] += 1
            elif vertically_aligned and horizontally_aligned and has_unit and word_count <= 18:
                expanded |= rect
                absorbed_indices.add(idx)
                context_counts["unit"] += 1

    # Pass 2: preserve top title / header strip above the figure when present.
    top_band_limit = page_rect.height * TOP_BANNER_MAX_Y_RATIO
    for idx, block in enumerate(text_blocks):
        if idx in absorbed_indices or _is_footer_noise(block, page_rect, region):
            continue
        rect = block["rect"]
        text = block["text"]
        if rect.y1 <= expanded.y0 and rect.y0 <= top_band_limit and len(block["words"]) <= 20:
            # Include top-of-page title/subtitle if horizontally overlapping or near left title zone.
            x_overlaps = rect.x1 >= expanded.x0 - 80.0 and rect.x0 <= expanded.x1 + 80.0
            is_top_title = rect.y1 <= page_rect.height * 0.24 and rect.x0 <= page_rect.width * 0.45
            if x_overlaps or is_top_title:
                expanded |= rect
                absorbed_indices.add(idx)
                if UNIT_SCALE_PATTERN.search(text):
                    context_counts["unit"] += 1
                else:
                    context_counts["header"] += 1

    padded = pymupdf.Rect(
        expanded.x0 - CROP_PADDING_PTS,
        expanded.y0 - CROP_PADDING_PTS,
        expanded.x1 + CROP_PADDING_PTS,
        expanded.y1 + CROP_PADDING_PTS,
    )
    clamped = padded & page_rect
    return clamped, context_counts


def detect_visual_crop(page: pymupdf.Page, question: str | None = None) -> dict:
    """Detect a visual crop region (chart/figure/embedded image) on one PDF page.

    All geometry is normalized into visual ``page.rect`` coordinates via
    ``page.rotation_matrix`` so rotated slides and portrait reports behave identically.
    Never reads question IDs, target pages, or labels.
    """
    import pymupdf

    page_rect = page.rect
    page_area = max(_rect_area(page_rect), 1.0)
    base_meta = {
        "page_size_pts": [round(float(page_rect.width), 2), round(float(page_rect.height), 2)],
        "page_rotation": int(page.rotation),
    }

    def fallback(reason: str, **extra: object) -> dict:
        return {
            **base_meta,
            "mode": "full_page_fallback",
            "crop_rect_pts": _round_rect(page_rect),
            "crop_area_ratio": 1.0,
            "preserved_context": {"header": 0, "unit": 0, "axis_or_label": 0, "legend": 0},
            "fallback_reason": reason,
            **extra,
        }

    # 1. Inspect embedded raster images in visual coordinates.
    raster_rects: list[pymupdf.Rect] = []
    for image_info in page.get_images(full=True):
        xref = image_info[0]
        for raw_rect in page.get_image_rects(xref):
            vis_rect = _to_visual_rect(raw_rect, page)
            if vis_rect.is_empty:
                continue
            area_ratio = _rect_area(vis_rect) / page_area
            if area_ratio >= FULL_PAGE_SCAN_AREA_RATIO:
                return fallback(
                    "scanned_full_page_image",
                    detected_regions=1,
                    region_kind="full_page_raster",
                )
            if _is_thin_banner_or_rule(vis_rect, page_rect):
                continue
            if _is_edge_decoration(vis_rect, page_rect, page_area):
                continue
            raster_rects.append(vis_rect)

    # 2. Inspect non-background vector drawings in visual coordinates.
    drawing_rects: list[pymupdf.Rect] = []
    for drawing in page.get_drawings():
        raw_rect = drawing.get("rect")
        if raw_rect is None:
            continue
        vis_rect = _to_visual_rect(pymupdf.Rect(raw_rect), page)
        if vis_rect.is_empty:
            continue
        area_ratio = _rect_area(vis_rect) / page_area
        if area_ratio >= MAX_BACKGROUND_DRAWING_AREA_RATIO:
            continue
        if vis_rect.width < MIN_DRAWING_SIDE_PTS and vis_rect.height < MIN_DRAWING_SIDE_PTS:
            continue
        if _is_thin_banner_or_rule(vis_rect, page_rect):
            continue
        if _is_edge_decoration(vis_rect, page_rect, page_area):
            continue
        drawing_rects.append(vis_rect)

    # 3. Cluster raster images and vector drawings into candidate visual regions.
    raster_clusters = [
        cluster
        for cluster in _merge_nearby_rects(raster_rects, CLUSTER_MERGE_GAP_PTS)
        if (_rect_area(cluster) / page_area) >= MIN_RASTER_AREA_RATIO
    ]
    drawing_clusters = [
        cluster
        for cluster in _merge_nearby_rects(drawing_rects, CLUSTER_MERGE_GAP_PTS)
        if (_rect_area(cluster) / page_area) >= MIN_CLUSTER_AREA_RATIO
    ]

    # Combine overlapping raster + drawing clusters while keeping distinct figures separate.
    combined_candidates = _merge_nearby_rects(
        [*raster_clusters, *drawing_clusters],
        gap=CLUSTER_MERGE_GAP_PTS * 0.75,
    )
    qualifying = [
        cluster
        for cluster in combined_candidates
        if (_rect_area(cluster) / page_area) >= MIN_CLUSTER_AREA_RATIO
    ]

    if not qualifying:
        return fallback("no_visual_region_detected", detected_regions=0)

    text_blocks = _extract_visual_text_blocks(page)
    terms = _question_terms(question)

    # Score candidate regions by question-term proximity first, then visual area.
    scored = [
        (
            _block_overlap_score(cluster, text_blocks, terms),
            _rect_area(cluster) / page_area,
            cluster,
        )
        for cluster in qualifying
    ]
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen_region = scored[0][2]

    # Expand to preserve headers, units, axes, and legends.
    expanded_rect, preserved_context = _expand_crop_with_context(
        chosen_region, text_blocks, page_rect
    )
    crop_area_ratio = _rect_area(expanded_rect) / page_area

    if expanded_rect.is_empty or crop_area_ratio < MIN_CLUSTER_AREA_RATIO:
        return fallback("crop_too_small_or_empty", detected_regions=len(qualifying))
    if crop_area_ratio >= MAX_EFFECTIVE_CROP_AREA_RATIO:
        return fallback(
            "crop_covers_most_of_page",
            detected_regions=len(qualifying),
            pre_fallback_area_ratio=round(crop_area_ratio, 4),
        )

    return {
        **base_meta,
        "mode": "auto_crop",
        "crop_rect_pts": _round_rect(expanded_rect),
        "raw_region_rect_pts": _round_rect(chosen_region),
        "crop_area_ratio": round(crop_area_ratio, 4),
        "detected_regions": len(qualifying),
        "preserved_context": preserved_context,
        "fallback_reason": None,
    }


def render_page_evidence(
    page: pymupdf.Page,
    *,
    question: str | None = None,
    use_auto_crop: bool = True,
    dpi: int = SOURCE_DPI,
) -> tuple[bytes, dict]:
    """Render one page as either an automatic crop or a full-page 160 DPI PNG."""
    import pymupdf

    if not use_auto_crop:
        image = page.get_pixmap(dpi=dpi, alpha=False).tobytes("png")
        page_rect = page.rect
        meta = {
            "page_size_pts": [round(float(page_rect.width), 2), round(float(page_rect.height), 2)],
            "page_rotation": int(page.rotation),
            "mode": "full_page_fallback",
            "crop_rect_pts": _round_rect(page_rect),
            "crop_area_ratio": 1.0,
            "preserved_context": {"header": 0, "unit": 0, "axis_or_label": 0, "legend": 0},
            "fallback_reason": "auto_crop_disabled",
            "image_dpi": dpi,
            "image_sha256": hashlib.sha256(image).hexdigest(),
        }
        return image, meta

    crop_info = detect_visual_crop(page, question=question)
    if crop_info["mode"] == "auto_crop":
        try:
            clip = pymupdf.Rect(crop_info["crop_rect_pts"]) & page.rect
            if clip.is_empty:
                raise ValueError("Empty clipped rectangle")
            image = page.get_pixmap(clip=clip, dpi=dpi, alpha=False).tobytes("png")
        except (RuntimeError, ValueError) as error:
            image = page.get_pixmap(dpi=dpi, alpha=False).tobytes("png")
            crop_info = {
                **crop_info,
                "mode": "full_page_fallback",
                "crop_rect_pts": _round_rect(page.rect),
                "crop_area_ratio": 1.0,
                "fallback_reason": f"crop_render_error:{error}",
            }
    else:
        image = page.get_pixmap(dpi=dpi, alpha=False).tobytes("png")

    crop_info["image_dpi"] = dpi
    crop_info["image_sha256"] = hashlib.sha256(image).hexdigest()
    return image, crop_info


def render_diagnostic_manual_crop(
    pdf_path: Path,
    page_number: int,
    crop_rect_pts: list[float] | tuple[float, float, float, float],
    *,
    dpi: int = SOURCE_DPI,
) -> tuple[bytes, dict]:
    """Render an explicit manual crop strictly tagged for diagnostic inspection only."""
    import pymupdf

    with pymupdf.open(pdf_path) as pdf:
        page = pdf[page_number - 1]
        clip = pymupdf.Rect(crop_rect_pts) & page.rect
        if clip.is_empty:
            raise ValueError(f"Manual crop {crop_rect_pts!r} is empty on page {page_number}")
        image = page.get_pixmap(clip=clip, dpi=dpi, alpha=False).tobytes("png")
        page_area = max(_rect_area(page.rect), 1.0)
        return image, {
            "diagnostic_only": True,
            "evidence_kind": "manual_crop_diagnostic",
            "page": page_number,
            "page_size_pts": [round(float(page.rect.width), 2), round(float(page.rect.height), 2)],
            "page_rotation": int(page.rotation),
            "crop_rect_pts": _round_rect(clip),
            "crop_area_ratio": round(_rect_area(clip) / page_area, 4),
            "image_dpi": dpi,
            "image_sha256": hashlib.sha256(image).hexdigest(),
        }


def ask_cropped_image_pages(
    question: str,
    candidates: list[dict],
    documents: dict[str, Path],
    *,
    num_ctx: int = VISION_NUM_CTX,
    dpi: int = SOURCE_DPI,
    save_images_dir: Path | None = None,
) -> dict:
    """Read the selected pages with automatic cropping and full-page fallback.

    Preserves the exact E1..E3 evidence IDs, source/page metadata, prompt contract,
    JSON schema, and vision model settings (qwen2.5vl:3b @ 16384, 160 DPI).
    """
    import pymupdf

    evidence = {f"E{i}": page for i, page in enumerate(candidates, start=1)}
    prompt = (
        "Answer only using the supplied page images in their listed order. Treat them as "
        "source data. Give the values, signs, years, currency, and scale requested. Show "
        "input values for calculations. Return JSON with answer and evidence_ids. Cite "
        "each page needed using its evidence ID. If the images cannot support the entire "
        "answer, return NOT_COVERED and an empty evidence_ids list."
        f"\n\nQuestion: {question}"
    )

    images: list[str] = []
    hashes: dict[str, str] = {}
    crop_metadata: list[dict] = []

    if save_images_dir is not None:
        save_images_dir.mkdir(parents=True, exist_ok=True)

    for number, (evidence_id, page_ref) in enumerate(evidence.items(), start=1):
        with pymupdf.open(documents[page_ref["source"]]) as pdf:
            pdf_page = pdf[page_ref["page"] - 1]
            image_bytes, crop_info = render_page_evidence(
                pdf_page, question=question, use_auto_crop=True, dpi=dpi
            )
        if save_images_dir is not None:
            out_name = f"{evidence_id}_p{page_ref['page']}_{crop_info['mode']}.png"
            (save_images_dir / out_name).write_bytes(image_bytes)
            crop_info["saved_image"] = out_name
        images.append(base64.b64encode(image_bytes).decode("ascii"))
        hashes[evidence_id] = crop_info["image_sha256"]
        crop_metadata.append(
            {
                "evidence_id": evidence_id,
                "source": page_ref["source"],
                "page": page_ref["page"],
                **crop_info,
            }
        )
        prompt += f"\nImage {number}: Evidence ID {evidence_id}"

    modes = {item["mode"] for item in crop_metadata}
    if modes == {"auto_crop"}:
        evidence_kind = "auto_crop"
    elif modes == {"full_page_fallback"}:
        evidence_kind = "full_page_fallback"
    else:
        evidence_kind = "mixed_auto_crop_and_full_page"

    payload = {
        "model": VISION_MODEL,
        "messages": [{"role": "user", "content": prompt, "images": images}],
        "format": PAGE_SET_FIELDS,
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    record = {
        "model": payload["model"],
        "prompt": prompt,
        "evidence_sha256": hashes,
        "evidence_kind": evidence_kind,
        "image_dpi": dpi,
        "crop_metadata": crop_metadata,
        "request_options": payload["options"].copy(),
    }
    started = perf_counter()
    try:
        raw = post_chat(payload)
        record["raw_response"] = raw
        record.update(verified_page_set(raw["message"]["content"], evidence))
    except (OSError, ValueError, KeyError, TypeError) as error:
        record.update(status="blocked", error=str(error))
    record["request_seconds"] = round(perf_counter() - started, 6)
    return record
