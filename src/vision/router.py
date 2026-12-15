"""Selective text-first routing using question content and layout quality (E5).

Starts from the existing text reader (``qwen3:4b`` @ 8192) and selectively routes or
escalates to vision (``qwen2.5vl:3b`` @ 16384, 160 DPI) using only general-purpose
question cues, page layout-quality signals, and detected visual regions. Never uses
question IDs, target pages, categories, or expected answers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from src.retrieval.page_retrieval import ask_image_pages, ask_text_pages
from src.vision.cropper import (
    SOURCE_DPI,
    VISION_MODEL,
    VISION_NUM_CTX,
    ask_cropped_image_pages,
    detect_visual_crop,
)

if TYPE_CHECKING:
    import pymupdf

TEXT_MODEL = "qwen3:4b"
TEXT_NUM_CTX = 8192

# General-purpose layout degradation thresholds for PyMuPDF `sort=True` extracted text.
SCRAMBLED_WHITESPACE_RATIO = 0.78
SCRAMBLED_AVG_LINE_PADDING = 200.0
SCRAMBLED_MAX_SPACE_RUN = 250
SPARSE_TEXT_WORD_THRESHOLD = 30
MIN_TOPICAL_OVERLAP_TERMS = 2

# Lexical cues in the question that indicate a visual chart/graphic needs visual reading.
VISUAL_CHART_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("donut_chart", re.compile(r"\bdonut\s+chart\b", re.IGNORECASE)),
    ("pie_chart", re.compile(r"\bpie\s+chart\b", re.IGNORECASE)),
    ("bar_chart", re.compile(r"\bbar\s+chart\b", re.IGNORECASE)),
    ("line_chart", re.compile(r"\bline\s+chart\b", re.IGNORECASE)),
    ("pyramid_chart", re.compile(r"\bpyramid\s+chart\b", re.IGNORECASE)),
    ("chart", re.compile(r"\bcharts?\b", re.IGNORECASE)),
    ("graph", re.compile(r"\bgraphs?\b", re.IGNORECASE)),
    ("plot_or_diagram", re.compile(r"\b(?:plot|diagram|infographic|visual)\b", re.IGNORECASE)),
    ("color_coded_or_slice", re.compile(r"\b(?:color[- ]coded|slices?|steepest\s+(?:negative\s+)?bar)\b", re.IGNORECASE)),
    ("axis_or_legend", re.compile(r"\b(?:x-axis|y-axis|legend)\b", re.IGNORECASE)),
)

# Secondary visual cues (helpful metadata; alone they do not bypass text if text is readable).
SECONDARY_VISUAL_CUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("slide", re.compile(r"\bslides?\b", re.IGNORECASE)),
    ("scanned", re.compile(r"\bscanned\b", re.IGNORECASE)),
    ("figure", re.compile(r"\bfigures?\b", re.IGNORECASE)),
)

TOPICAL_STOP_WORDS = frozenset(
    {
        "about",
        "according",
        "after",
        "amount",
        "and",
        "are",
        "based",
        "both",
        "calculate",
        "chart",
        "company",
        "did",
        "does",
        "dollar",
        "each",
        "ended",
        "fiscal",
        "for",
        "from",
        "give",
        "graph",
        "had",
        "have",
        "how",
        "into",
        "its",
        "many",
        "much",
        "page",
        "percent",
        "percentage",
        "please",
        "report",
        "revenue",
        "revenues",
        "show",
        "slide",
        "state",
        "statement",
        "statements",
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
        "years",
    }
)


def detect_question_visual_cues(question: str) -> dict[str, list[str]]:
    """Extract general-purpose visual cues from question text."""
    primary = [
        name
        for name, pattern in VISUAL_CHART_CUE_PATTERNS
        if pattern.search(question)
    ]
    secondary = [
        name
        for name, pattern in SECONDARY_VISUAL_CUE_PATTERNS
        if pattern.search(question)
    ]
    return {"primary_chart_cues": primary, "secondary_visual_cues": secondary}


def _possessive_entities(question: str) -> list[str]:
    """Extract explicit possessive subject names (e.g., ``Tesla's``, ``Apple's``)."""
    entities = []
    for match in re.finditer(r"\b([A-Z][A-Za-z0-9&-]{2,})['’]s\b", question):
        token = match.group(1).casefold()
        if token not in TOPICAL_STOP_WORDS and token not in entities:
            entities.append(token)
    return entities


def _topical_overlap_terms(question: str, texts: list[str]) -> list[str]:
    """Count domain/entity tokens shared between question and retrieved page text."""
    q_tokens = {
        token
        for token in re.findall(r"[a-z]{3,}", question.casefold())
        if token not in TOPICAL_STOP_WORDS
    }
    if not q_tokens:
        return []
    corpus_tokens: set[str] = set()
    for text in texts:
        corpus_tokens.update(re.findall(r"[a-z]{3,}", text.casefold()))
    return sorted(q_tokens & corpus_tokens)


def assess_page_layout(
    page_candidate: dict,
    pdf_page: pymupdf.Page | None = None,
) -> dict:
    """Assess extracted text readability and layout quality for one retrieved page."""
    body = str(page_candidate.get("body", ""))
    lines = [line for line in body.splitlines() if line.strip()]
    words = body.split()
    non_newline = body.replace("\n", "").replace("\r", "")

    whitespace_ratio = (
        sum(1 for char in non_newline if char.isspace()) / len(non_newline)
        if non_newline
        else 1.0
    )
    max_space_run = max(
        (len(match.group(0)) for match in re.finditer(r" +", body)),
        default=0,
    )
    avg_line_padding = (
        sum(len(line) - len(" ".join(line.split())) for line in lines) / len(lines)
        if lines
        else 0.0
    )
    short_line_ratio = (
        sum(1 for line in lines if len(line.split()) <= 3) / len(lines)
        if lines
        else 1.0
    )
    wide_gap_line_ratio = (
        sum(1 for line in lines if re.search(r" {20,}", line.strip())) / len(lines)
        if lines
        else 0.0
    )

    ocr_route = page_candidate.get("route") == "image"
    page_rotation = int(pdf_page.rotation) if pdf_page is not None else 0

    degradation_signals: list[str] = []
    if whitespace_ratio >= SCRAMBLED_WHITESPACE_RATIO:
        degradation_signals.append("high_whitespace_ratio")
    if avg_line_padding >= SCRAMBLED_AVG_LINE_PADDING:
        degradation_signals.append("excessive_line_padding")
    if max_space_run >= SCRAMBLED_MAX_SPACE_RUN:
        degradation_signals.append("extreme_horizontal_space_run")
    if len(words) < SPARSE_TEXT_WORD_THRESHOLD:
        degradation_signals.append("sparse_extracted_text")
    if page_rotation != 0 and (
        whitespace_ratio >= 0.70 or wide_gap_line_ratio >= 0.50
    ):
        degradation_signals.append("rotated_fragmented_layout")

    is_scrambled = (
        "high_whitespace_ratio" in degradation_signals
        or "excessive_line_padding" in degradation_signals
        or "extreme_horizontal_space_run" in degradation_signals
        or "rotated_fragmented_layout" in degradation_signals
    )

    if is_scrambled:
        layout_status = "degraded_layout"
    elif ocr_route:
        layout_status = "scanned_ocr"
    elif len(words) < SPARSE_TEXT_WORD_THRESHOLD:
        layout_status = "sparse_text"
    else:
        layout_status = "readable"

    return {
        "source": page_candidate.get("source"),
        "page": page_candidate.get("page"),
        "indexed_route": page_candidate.get("route", "text"),
        "layout_status": layout_status,
        "is_scrambled": is_scrambled,
        "ocr_route": ocr_route,
        "page_rotation": page_rotation,
        "word_count": len(words),
        "line_count": len(lines),
        "whitespace_ratio": round(whitespace_ratio, 4),
        "avg_line_padding": round(avg_line_padding, 2),
        "max_space_run": max_space_run,
        "short_line_ratio": round(short_line_ratio, 4),
        "wide_gap_line_ratio": round(wide_gap_line_ratio, 4),
        "degradation_signals": degradation_signals,
    }


def _inspect_candidates(
    question: str,
    candidates: list[dict],
    documents: dict[str, Path] | None,
) -> list[dict]:
    """Combine layout-quality assessment and visual-crop detection for E1..E3."""
    import pymupdf

    assessments: list[dict] = []
    for index, candidate in enumerate(candidates, start=1):
        evidence_id = f"E{index}"
        pdf_path = (
            documents.get(candidate["source"])
            if documents is not None and "source" in candidate
            else None
        )
        if pdf_path is not None and pdf_path.is_file():
            with pymupdf.open(pdf_path) as pdf:
                pdf_page = pdf[candidate["page"] - 1]
                layout = assess_page_layout(candidate, pdf_page)
                crop_info = detect_visual_crop(pdf_page, question=question)
        else:
            layout = assess_page_layout(candidate, None)
            crop_info = {
                "mode": "full_page_fallback",
                "crop_rect_pts": None,
                "crop_area_ratio": 1.0,
                "fallback_reason": "pdf_unavailable_for_inspection",
            }
        assessments.append(
            {
                "evidence_id": evidence_id,
                **layout,
                "page_overlap_terms": _topical_overlap_terms(
                    question, [str(candidate.get("body", ""))]
                ),
                "has_visual_crop": crop_info["mode"] == "auto_crop",
                "crop_mode": crop_info["mode"],
                "crop_rect_pts": crop_info.get("crop_rect_pts"),
                "crop_area_ratio": crop_info.get("crop_area_ratio"),
                "crop_fallback_reason": crop_info.get("fallback_reason"),
            }
        )
    return assessments


def decide_route(
    question: str,
    candidates: list[dict],
    documents: dict[str, Path] | None = None,
    *,
    use_crops: bool = True,
) -> dict:
    """Compute the initial text-first routing decision before calling a model.

    Always starts conceptually with ``text`` and only pre-routes directly to ``vision``
    when question content explicitly requests a visual chart/graphic and retrieved
    evidence supports visual reading (or has a scrambled layout). All other cases
    start with the text reader and may selectively escalate after text runs.
    """
    cues = detect_question_visual_cues(question)
    assessments = _inspect_candidates(question, candidates, documents)
    combined_texts = [str(page.get("body", "")) for page in candidates]
    overlap_terms = _topical_overlap_terms(question, combined_texts)
    combined_lower = "\n".join(combined_texts).casefold()
    possessive = _possessive_entities(question)
    missing_entities = [entity for entity in possessive if entity not in combined_lower]

    if not candidates:
        return {
            "initial_route": "text",
            "pre_read_route": "none",
            "vision_strategy": None,
            "reasons": ["no_retrieved_candidates"],
            "question_visual_cues": cues,
            "topical_overlap_terms": overlap_terms,
            "missing_possessive_entities": missing_entities,
            "per_page_assessment": assessments,
        }

    primary_cues = cues["primary_chart_cues"]
    any_visual_crop = any(item["has_visual_crop"] for item in assessments)
    any_degraded = any(item["layout_status"] == "degraded_layout" for item in assessments)
    any_scanned = any(item["ocr_route"] for item in assessments)

    if primary_cues and (any_visual_crop or any_degraded or any_scanned):
        reasons = ["visual_question_cue"]
        if any_visual_crop:
            reasons.append("visual_region_detected")
        elif any_degraded:
            reasons.append("degraded_layout_with_missing_crop")
        elif any_scanned:
            reasons.append("scanned_page_with_visual_cue")

        vision_strategy = "auto_crop" if use_crops else "full_page_crops_disabled"
        if use_crops and not any_visual_crop:
            reasons.append("crop_missing_fallback_to_full_page")
        return {
            "initial_route": "text",
            "pre_read_route": "vision",
            "vision_strategy": vision_strategy,
            "reasons": reasons,
            "question_visual_cues": cues,
            "topical_overlap_terms": overlap_terms,
            "missing_possessive_entities": missing_entities,
            "per_page_assessment": assessments,
        }

    reasons = ["start_with_text"]
    if primary_cues and not any_visual_crop:
        reasons.append("visual_cue_without_detected_figure")
    if any_degraded:
        reasons.append("degraded_layout_noted_for_possible_escalation")
    elif all(item["layout_status"] == "readable" for item in assessments):
        reasons.append("readable_text_layout")

    return {
        "initial_route": "text",
        "pre_read_route": "text",
        "vision_strategy": None,
        "reasons": reasons,
        "question_visual_cues": cues,
        "topical_overlap_terms": overlap_terms,
        "missing_possessive_entities": missing_entities,
        "per_page_assessment": assessments,
    }


def _should_escalate_after_text(
    text_result: dict,
    pre_decision: dict,
) -> tuple[bool, list[str], str]:
    """Decide whether a text-first result should escalate to vision."""
    status = text_result.get("status")
    if status == "blocked":
        # Never bypass an execution failure by switching models, retrying, or lowering context.
        return (False, ["text_request_blocked"], "")

    assessments = pre_decision["per_page_assessment"]
    cues = pre_decision["question_visual_cues"]
    missing_entities = pre_decision.get("missing_possessive_entities", [])

    degraded_with_overlap = any(
        item["layout_status"] == "degraded_layout"
        and len(item.get("page_overlap_terms", [])) >= MIN_TOPICAL_OVERLAP_TERMS
        for item in assessments
    )
    top_degraded = bool(assessments) and assessments[0]["layout_status"] == "degraded_layout"
    top_scanned_with_overlap = (
        bool(assessments)
        and assessments[0]["ocr_route"]
        and len(assessments[0].get("page_overlap_terms", [])) >= MIN_TOPICAL_OVERLAP_TERMS
    )
    sparse_with_overlap = any(
        item["layout_status"] == "sparse_text"
        and len(item.get("page_overlap_terms", [])) >= MIN_TOPICAL_OVERLAP_TERMS
        for item in assessments
    )

    if status in {"NOT_COVERED", "invalid_response", "invalid_citation"}:
        if missing_entities:
            return (
                False,
                ["text_refusal_retained_missing_entity_in_evidence"],
                "",
            )
        if degraded_with_overlap:
            return (
                True,
                ["text_failed_or_refused_on_degraded_layout", "topical_overlap_confirmed"],
                "full_page_for_scrambled_text_layout",
            )
        if top_scanned_with_overlap and (
            assessments[0]["word_count"] < 120 or bool(cues["secondary_visual_cues"])
        ):
            return (
                True,
                ["text_failed_or_refused_on_scanned_page", "topical_overlap_confirmed"],
                "auto_crop",
            )
        if sparse_with_overlap:
            return (
                True,
                ["text_failed_or_refused_on_sparse_text", "topical_overlap_confirmed"],
                "auto_crop",
            )
        return (False, ["text_refusal_retained_readable_or_off_topic"], "")

    # Text produced an answer; only escalate if the top page itself is severely scrambled
    # AND the question has explicit visual/slide cues suggesting layout misreading.
    if status == "answered" and top_degraded and cues["primary_chart_cues"]:
        return (
            True,
            ["top_page_scrambled_with_visual_cue"],
            "auto_crop",
        )
    return (False, ["readable_text_sufficient"], "")


def _invoke_vision_reader(
    question: str,
    candidates: list[dict],
    documents: dict[str, Path],
    *,
    vision_strategy: str,
    use_crops: bool,
    image_num_ctx: int,
    dpi: int,
    save_images_dir: Path | None,
) -> dict:
    """Invoke either the automatic cropped reader or full-page image reader."""
    if use_crops and vision_strategy == "auto_crop":
        return ask_cropped_image_pages(
            question,
            candidates,
            documents,
            num_ctx=image_num_ctx,
            dpi=dpi,
            save_images_dir=save_images_dir,
        )
    result = ask_image_pages(question, candidates, documents, num_ctx=image_num_ctx)
    result["crop_policy"] = vision_strategy
    return result


def route_and_answer(
    question: str,
    candidates: list[dict],
    documents: dict[str, Path],
    *,
    use_crops: bool = True,
    image_num_ctx: int = VISION_NUM_CTX,
    dpi: int = SOURCE_DPI,
    save_images_dir: Path | None = None,
) -> dict:
    """Run selective text-first routing and return the answer plus full decision audit.

    Preserves existing E1..E3 evidence IDs and source/page metadata across both
    ``ask_text_pages`` (qwen3:4b @ 8192) and vision readers (qwen2.5vl:3b @ 16384, 160 DPI).
    """
    selected = candidates[:3]
    pre_decision = decide_route(question, selected, documents, use_crops=use_crops)

    if not selected:
        return {
            "status": "NOT_COVERED",
            "routing_decision": {
                **pre_decision,
                "final_route": "none",
                "escalated_after_text": False,
                "execution_failed": False,
            },
        }

    if pre_decision["pre_read_route"] == "vision":
        vision_strategy = pre_decision["vision_strategy"] or "auto_crop"
        vision_record = _invoke_vision_reader(
            question,
            selected,
            documents,
            vision_strategy=vision_strategy,
            use_crops=use_crops,
            image_num_ctx=image_num_ctx,
            dpi=dpi,
            save_images_dir=save_images_dir,
        )
        vision_blocked = vision_record.get("status") == "blocked"
        vision_reasons = (
            [*pre_decision["reasons"], "vision_request_blocked"]
            if vision_blocked
            else list(pre_decision["reasons"])
        )
        return {
            **vision_record,
            "routing_decision": {
                **pre_decision,
                "final_route": "vision",
                "escalated_after_text": False,
                "execution_failed": vision_blocked,
                "final_vision_strategy": vision_strategy if use_crops else "full_page_crops_disabled",
                "reasons": vision_reasons,
            },
        }

    # Text-first path using existing qwen3:4b @ 8192 reader.
    text_record = ask_text_pages(question, selected)
    should_escalate, post_reasons, escalation_strategy = _should_escalate_after_text(
        text_record, pre_decision
    )

    if not should_escalate:
        text_blocked = text_record.get("status") == "blocked"
        return {
            **text_record,
            "routing_decision": {
                **pre_decision,
                "final_route": "text",
                "escalated_after_text": False,
                "execution_failed": text_blocked,
                "reasons": [*pre_decision["reasons"], *post_reasons],
            },
        }

    effective_strategy = escalation_strategy if use_crops else "full_page_crops_disabled"
    vision_record = _invoke_vision_reader(
        question,
        selected,
        documents,
        vision_strategy=effective_strategy,
        use_crops=use_crops,
        image_num_ctx=image_num_ctx,
        dpi=dpi,
        save_images_dir=save_images_dir,
    )
    vision_blocked = vision_record.get("status") == "blocked"
    final_reasons = [*pre_decision["reasons"], *post_reasons]
    if vision_blocked:
        final_reasons.append("vision_request_blocked")
    return {
        **vision_record,
        "text_attempt": text_record,
        "routing_decision": {
            **pre_decision,
            "final_route": "vision",
            "escalated_after_text": True,
            "execution_failed": vision_blocked,
            "final_vision_strategy": effective_strategy,
            "reasons": final_reasons,
        },
    }
