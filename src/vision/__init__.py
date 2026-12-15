"""Vision cropping (E4) and selective text-first routing (E5) modules."""

from src.vision.cropper import (
    SOURCE_DPI,
    VISION_MODEL,
    VISION_NUM_CTX,
    ask_cropped_image_pages,
    detect_visual_crop,
    render_diagnostic_manual_crop,
    render_page_evidence,
)
from src.vision.router import (
    TEXT_MODEL,
    TEXT_NUM_CTX,
    assess_page_layout,
    decide_route,
    detect_question_visual_cues,
    route_and_answer,
)

__all__ = [
    "SOURCE_DPI",
    "TEXT_MODEL",
    "TEXT_NUM_CTX",
    "VISION_MODEL",
    "VISION_NUM_CTX",
    "ask_cropped_image_pages",
    "assess_page_layout",
    "decide_route",
    "detect_question_visual_cues",
    "detect_visual_crop",
    "render_diagnostic_manual_crop",
    "render_page_evidence",
    "route_and_answer",
]
