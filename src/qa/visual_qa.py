"""Visual-route QA using cropped page PNGs and local Ollama VLM."""

from __future__ import annotations

import urllib.error
from time import perf_counter
from typing import Any

from src.core import ollama
from src.core.telemetry import sample_vram_during_call
from src.indexing.ocr import compact_page_text
from src.qa.citations import parse_verified_response


def ask_vlm_model(
    question: str,
    crop_pages: list[dict[str, Any]],
    model: str = "qwen2.5vl:3b",
    keep_alive: int | str = 0,
) -> dict[str, Any]:
    """Run visual-crop QA against local Ollama VLM and verify citations."""
    evidence = {f"E{i}": page for i, page in enumerate(crop_pages, start=1)}
    image_labels = ", ".join(
        f"{eid}={page['doc_id']} (p.{page['page']})"
        for eid, page in evidence.items()
    )
    single_image = len(crop_pages) == 1
    cite_field = "evidence_id" if single_image else "evidence_ids"
    cite_instruction = (
        "'evidence_id' (string such as 'E1', or '' if NOT_COVERED)"
        if single_image
        else "'evidence_ids' (array such as ['E1'], or [] if NOT_COVERED)"
    )
    prompt = (
        "Answer the question strictly using ONLY the supplied cropped page image(s) and their "
        "auxiliary extracted page text (if provided below). "
        f"Image order: {image_labels}. "
        "Verify the fiscal year, reporting period, and date carefully: if a specific fiscal "
        "year or period is requested and the supplied page(s) only cover a different period, or "
        "if the requested organization or metric is absent, return 'NOT_COVERED' in answer and "
        "an empty citation. Do NOT guess or invent values. "
        "Read all chart labels, legend colors, axis ticks, bar/slice/point values, table rows, "
        "currency, and scale carefully. Note standard accounting convention: numbers enclosed "
        "in parentheses such as (5)% or (123) represent negative values—preserve the negative "
        "sign or parentheses, and pay careful attention to time granularity (e.g., individual "
        "periods vs. summary/aggregate bars). "
        "Cross-check exact numbers, companion summary tables, and row labels using any "
        "auxiliary extracted text below. Return JSON with fields 'answer' (string) and "
        f"{cite_instruction}.\n\n"
        f"Question: {question}"
    )
    for eid, page in evidence.items():
        if (
            int(page.get("word_count", 0)) >= 20
            and float(page.get("ocr_quality", 1.0)) >= 0.35
            and page.get("body")
        ):
            aux = compact_page_text(str(page["body"]))[:2200]
            prompt += (
                f"\n\nAuxiliary extracted text for {eid} "
                f"({page['doc_id']} p.{page['page']}):\n{aux}"
            )
    schema_props: dict[str, Any] = {
        "answer": {"type": "string"},
        cite_field: (
            {"type": "string"}
            if single_image
            else {"type": "array", "items": {"type": "string"}}
        ),
    }
    payload = ollama.build_chat_payload(
        model=model,
        prompt=prompt,
        response_format={
            "type": "object",
            "properties": schema_props,
            "required": ["answer", cite_field],
        },
        keep_alive=keep_alive,
        num_ctx=8192,
        images=[page["image_b64"] for page in crop_pages],
    )
    started = perf_counter()
    record: dict[str, Any] = {
        "model": model,
        "crop_sizes": [p["crop_size"] for p in crop_pages],
        "evidence_pages": [p["page_id"] for p in crop_pages],
    }
    try:
        raw, peak_vram = sample_vram_during_call(ollama.post_ollama_chat, payload)
        record["peak_vram_mb"] = peak_vram
        record["eval_duration_s"] = round(raw.get("eval_duration", 0) / 1e9, 3)
        record.update(parse_verified_response(raw["message"]["content"], evidence))
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        record.update(status="blocked", error=str(exc))
    record["latency_s"] = round(perf_counter() - started, 3)
    return record
