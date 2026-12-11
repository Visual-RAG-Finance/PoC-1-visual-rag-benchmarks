"""Query-time two-sided text-vs-visual routing and intent classification."""

from __future__ import annotations

import re
from typing import Any

OCR_VISUAL_ROUTE_THRESHOLD = 0.38

VISUAL_CUE_PATTERN = re.compile(
    r"\b(?:chart|graph|plot|figure|diagram|pie|donut|bar|line\s+chart|scatter|"
    r"waterfall|pyramid|visual|slice|slices|trend|trends)\b",
    re.IGNORECASE,
)
THINKING_CUE_PATTERN = re.compile(
    r"\b(?:highest|lowest|rank|multi-year)\b",
    re.IGNORECASE,
)
CALCULATION_CUE_PATTERN = re.compile(
    r"\b(?:calculate|compute|(?:operating|gross|net|profit)\s+margin|ratio|"
    r"year-over-year|yoy\s+(?:growth|increase|decrease|change)|"
    r"(?:percentage|percent)\s+(?:growth|increase|decrease|change|of)|"
    r"(?:cost|expense|revenue|budget|fund)\s+(?:split|breakdown)|"
    r"share\s+of\s+(?:total|fy\d{4}|fiscal|\d{4})|difference\s+between|sum\s+of|average\s+of)\b",
    re.IGNORECASE,
)
EXTREMUM_CUE_PATTERN = re.compile(
    r"\b(?:which|what)\b.{0,65}\b(?:highest|lowest|largest|smallest|maximum|minimum)\b",
    re.IGNORECASE,
)


def choose_route(question: str, candidates: list[dict[str, Any]]) -> str:
    """Choose 'visual' for charts or low-confidence/sparse/embedded-raster scans, else 'text'."""
    if not candidates:
        return "text"
    if VISUAL_CUE_PATTERN.search(question):
        return "visual"
    top = candidates[0]
    if top.get("route") == "image":
        ocr_quality = float(top.get("ocr_quality", 0.0))
        image_count = int(top.get("image_count", 0))
        img_area_ratio = float(top.get("img_area_ratio", 1.0))
        if ocr_quality < OCR_VISUAL_ROUTE_THRESHOLD:
            return "visual"
        if image_count == 1 and 0.15 <= img_area_ratio <= 0.80:
            return "visual"
        same_doc = [c for c in candidates[:3] if c.get("doc_id") == top.get("doc_id")]
        if same_doc and all(int(c.get("word_count", 0)) < 60 for c in same_doc):
            return "visual"
    return "text"


def needs_thinking(question: str) -> bool:
    """Return True when the question involves multi-step analysis, tables, or math."""
    return bool(THINKING_CUE_PATTERN.search(question))


def is_calculation_question(question: str) -> bool:
    """Return True when the question requests explicit numeric calculations."""
    return bool(CALCULATION_CUE_PATTERN.search(question))


def is_extremum_question(question: str) -> bool:
    """Return True when the question asks which item/year has the highest or lowest value."""
    return (
        bool(EXTREMUM_CUE_PATTERN.search(question))
        and not is_calculation_question(question)
        and not bool(VISUAL_CUE_PATTERN.search(question))
    )
