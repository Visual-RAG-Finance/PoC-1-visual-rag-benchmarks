"""Text-route QA: standard grounded QA, 2-step AST calculation, and 2-step extremum comparison."""

from __future__ import annotations

import json
import re
import urllib.error
from time import perf_counter
from typing import Any

from src.core import ollama
from src.core.telemetry import sample_vram_during_call
from src.qa.calculator import format_calc_value, safe_eval_arithmetic
from src.qa.citations import format_evidence_blocks, parse_verified_response, resolve_evidence_ids
from src.retrieval.router import is_calculation_question, is_extremum_question, needs_thinking


def ask_text_model(
    question: str,
    evidence_pages: list[dict[str, Any]],
    model: str = "qwen3:4b",
    keep_alive: int | str = 0,
    force_think: bool | None = None,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Run text-route QA against local Ollama with optional selective thinking and verify citations."""
    evidence = {f"E{i}": page for i, page in enumerate(evidence_pages, start=1)}
    think = (enable_thinking and needs_thinking(question)) if force_think is None else force_think
    prompt = (
        "Answer the question strictly using ONLY the supplied source pages. "
        "Inspect ALL supplied evidence pages (E1, E2, E3) carefully from top to bottom before "
        "concluding anything is missing—the exact table or reporting period may appear on E2 or "
        "E3 even if E1 only covers a summary or partial period. "
        "Return 'NOT_COVERED' in answer, an empty requested_items list [], and an empty "
        "evidence_ids list [] ONLY when the requested entity/organization, specific requested "
        "fiscal year/period/date (for example, asking for a later fiscal year when the supplied "
        "pages only cover an earlier period), or requested metric is genuinely absent from all "
        "supplied pages. "
        "Do NOT refuse due to minor phrasing differences (such as fiscal-year shorthand vs. "
        "period-ended date wording), minor 1-2 character OCR typos in scanned text, or undated "
        "overview pages when the matching organization and requested facts are clearly present. "
        "First list EVERY distinct fact, figure, date, name, or sub-question asked by the user "
        "in 'requested_items' (one {item, value, evidence_id} entry per requested sub-item, "
        "preserving exact units, currency, scale, and accounting signs where parentheses "
        "represent negative values). Then write a complete 'answer' combining ALL verified "
        "items without omitting any requested sub-part. "
        "Return JSON with fields 'requested_items', 'answer' (string), and 'evidence_ids' "
        "(array of evidence IDs such as ['E1']).\n\n"
        f"Question: {question}"
        + format_evidence_blocks(evidence)
    )
    payload = ollama.build_chat_payload(
        model=model,
        prompt=prompt,
        response_format={
            "type": "object",
            "properties": {
                "requested_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "item": {"type": "string"},
                            "value": {"type": "string"},
                            "evidence_id": {"type": "string"},
                        },
                        "required": ["item", "value", "evidence_id"],
                    },
                },
                "answer": {"type": "string"},
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["requested_items", "answer", "evidence_ids"],
        },
        keep_alive=keep_alive,
        num_ctx=4096,
        think=think,
    )
    started = perf_counter()
    record: dict[str, Any] = {
        "model": model,
        "think_enabled": think,
        "parsers": [p["parser_used"] for p in evidence_pages],
        "evidence_pages": [p["page_id"] for p in evidence_pages],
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


def run_calculation_qa(
    question: str,
    evidence_pages: list[dict[str, Any]],
    model: str = "qwen3:4b",
    keep_alive: int | str = 0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """2-step Extract-then-Compute QA: LLM extracts JSON inputs/formulas, Python computes math."""
    evidence = {f"E{i}": page for i, page in enumerate(evidence_pages, start=1)}
    prompt = (
        "Extract the exact raw numeric inputs and arithmetic expressions needed to answer the "
        "question using ONLY the supplied source pages. Do NOT compute the final results "
        "yourself—instead provide named input variables and Python-style arithmetic formulas "
        "(using ONLY +, -, *, /, parentheses, numeric constants such as 100, and the exact "
        "variable names you listed in inputs). "
        "Check all supplied pages (E1, E2, E3) carefully and prefer the primary financial "
        "statement page when available. Match the exact requested line item and the exact "
        "requested reporting period/column (for example, full-year vs. quarterly columns). "
        "Use exact raw numbers as printed in the table—do NOT rescale by 1,000 or 1,000,000; "
        "record the printed scale (such as 'in millions' or 'in thousands') in unit_note. "
        "All inputs in a formula must share the same scale. "
        "For ANY percentage output (unit: '%'), ALWAYS multiply the ratio by 100 in expr, e.g. "
        "(part / total) * 100 or ((new_val - old_val) / old_val) * 100. "
        "When the question asks for a multi-part breakdown, share split, or 'A versus B' "
        "comparison, include a separate computation entry for EACH requested component. "
        "Set not_covered=true ONLY if the entity, requested fiscal period, or required figures "
        "are genuinely missing from all supplied pages (do not refuse for minor 1-2 character "
        "OCR typos in scanned text). "
        "Return JSON with fields: 'not_covered' (bool), 'unit_note' (string), "
        "'inputs' (array of {name, value}), 'computations' (array of {label, expr, unit}), "
        "and 'evidence_ids' (array such as ['E1']).\n\n"
        f"Question: {question}"
        + format_evidence_blocks(evidence)
    )
    payload = ollama.build_chat_payload(
        model=model,
        prompt=prompt,
        response_format={
            "type": "object",
            "properties": {
                "not_covered": {"type": "boolean"},
                "unit_note": {"type": "string"},
                "inputs": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "value": {"type": "number"},
                        },
                        "required": ["name", "value"],
                    },
                },
                "computations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "expr": {"type": "string"},
                            "unit": {"type": "string"},
                        },
                        "required": ["label", "expr", "unit"],
                    },
                },
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["not_covered", "unit_note", "inputs", "computations", "evidence_ids"],
        },
        keep_alive=keep_alive,
        num_ctx=4096,
        think=enable_thinking,
    )

    started = perf_counter()
    step_a_vram = 0
    try:
        raw, step_a_vram = sample_vram_during_call(ollama.post_ollama_chat, payload)
        eval_s = round(raw.get("eval_duration", 0) / 1e9, 3)
        fields = json.loads(raw["message"]["content"])
        if not isinstance(fields, dict):
            raise ValueError("Calculation extraction was not a JSON object")

        if fields.get("not_covered") is True:
            return {
                "model": model,
                "think_enabled": enable_thinking,
                "used_calculator": True,
                "parsers": [p["parser_used"] for p in evidence_pages],
                "evidence_pages": [p["page_id"] for p in evidence_pages],
                "peak_vram_mb": step_a_vram,
                "eval_duration_s": eval_s,
                "status": "NOT_COVERED",
                "latency_s": round(perf_counter() - started, 3),
            }

        citations = resolve_evidence_ids(fields.get("evidence_ids"), evidence)
        if citations is None:
            raise ValueError("Invalid evidence_ids in calculation extraction")

        raw_inputs = fields.get("inputs")
        variables: dict[str, float] = {}
        if isinstance(raw_inputs, dict):
            for k, v in raw_inputs.items():
                if isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool):
                    variables[k.strip()] = float(v)
        elif isinstance(raw_inputs, list):
            for entry in raw_inputs:
                if (
                    isinstance(entry, dict)
                    and isinstance(entry.get("name"), str)
                    and isinstance(entry.get("value"), (int, float))
                    and not isinstance(entry.get("value"), bool)
                ):
                    variables[entry["name"].strip()] = float(entry["value"])
        else:
            raise ValueError("Invalid inputs format")

        computations = fields.get("computations")
        if not isinstance(computations, list) or not computations:
            raise ValueError("No computations extracted")

        trace_comps: list[dict[str, Any]] = []
        parts: list[str] = []
        for comp in computations:
            if not isinstance(comp, dict):
                raise ValueError("Malformed computation entry")
            label = str(comp.get("label", "")).strip()
            expr = str(comp.get("expr", "")).strip()
            unit = str(comp.get("unit", "")).strip()
            result = safe_eval_arithmetic(expr, variables)
            if (
                ("%" in unit or "percent" in unit.casefold())
                and "/" in expr
                and "100" not in expr
                and 0.0 < abs(result) <= 1.0
            ):
                result *= 100.0
            formatted = format_calc_value(result, unit)
            trace_comps.append(
                {
                    "label": label,
                    "expr": expr,
                    "unit": unit,
                    "result": round(result, 6),
                    "formatted": formatted,
                }
            )
            parts.append(f"{label}: {formatted} ({expr})")

        unit_note = str(fields.get("unit_note", "")).strip()
        inputs_summary = ", ".join(
            f"{k}={int(v):,}" if abs(v - round(v)) < 1e-6 else f"{k}={v:,.2f}"
            for k, v in variables.items()
        )
        answer_bits = parts + ([f"Inputs: {inputs_summary}"] if inputs_summary else [])
        if unit_note:
            answer_bits.append(f"Scale: {unit_note}")

        return {
            "model": model,
            "think_enabled": enable_thinking,
            "used_calculator": True,
            "parsers": [p["parser_used"] for p in evidence_pages],
            "evidence_pages": [p["page_id"] for p in evidence_pages],
            "peak_vram_mb": step_a_vram,
            "eval_duration_s": eval_s,
            "status": "answered",
            "answer": "; ".join(answer_bits),
            "citations": citations,
            "calculator_trace": {
                "unit_note": unit_note,
                "inputs": variables,
                "computations": trace_comps,
            },
            "latency_s": round(perf_counter() - started, 3),
        }
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        fallback = ask_text_model(
            question,
            evidence_pages,
            model=model,
            keep_alive=keep_alive,
            force_think=False,
        )
        fallback["calculator_fallback_reason"] = str(exc)
        fallback["peak_vram_mb"] = max(int(fallback.get("peak_vram_mb") or 0), step_a_vram)
        fallback["latency_s"] = round(perf_counter() - started, 3)
        return fallback


def run_extremum_qa(
    question: str,
    evidence_pages: list[dict[str, Any]],
    model: str = "qwen3:4b",
    keep_alive: int | str = 0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """2-step Extract-then-Compare QA: LLM extracts labeled series JSON, Python finds max/min."""
    evidence = {f"E{i}": page for i, page in enumerate(evidence_pages, start=1)}
    prompt = (
        "Scan ALL supplied source pages (E1, E2, E3) carefully from top to bottom for the "
        "exact requested metric row across all requested periods/years/items. "
        "Do NOT pick the winning year/item yourself—instead extract EVERY period/label and its "
        "exact raw numeric value for that metric row into the records array. "
        "Set not_covered=true ONLY if the company, metric row, or period range is genuinely "
        "missing from ALL supplied pages. "
        "Return JSON with fields: 'not_covered' (bool), 'metric' (string), 'unit' (string, "
        "for example '$' or 'USD' or '%'), 'direction' ('max' or 'min'), "
        "'records' (array of {label, value}), and 'evidence_ids' (array such as ['E2']).\n\n"
        f"Question: {question}"
        + format_evidence_blocks(evidence)
    )
    payload = ollama.build_chat_payload(
        model=model,
        prompt=prompt,
        response_format={
            "type": "object",
            "properties": {
                "not_covered": {"type": "boolean"},
                "metric": {"type": "string"},
                "unit": {"type": "string"},
                "direction": {"type": "string"},
                "records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "value": {"type": "number"},
                        },
                        "required": ["label", "value"],
                    },
                },
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["not_covered", "metric", "unit", "direction", "records", "evidence_ids"],
        },
        keep_alive=keep_alive,
        num_ctx=4096,
        think=enable_thinking,
    )

    started = perf_counter()
    step_a_vram = 0
    try:
        raw, step_a_vram = sample_vram_during_call(ollama.post_ollama_chat, payload)
        eval_s = round(raw.get("eval_duration", 0) / 1e9, 3)
        fields = json.loads(raw["message"]["content"])
        if not isinstance(fields, dict):
            raise ValueError("Extremum extraction was not a JSON object")

        if fields.get("not_covered") is True:
            return {
                "model": model,
                "think_enabled": enable_thinking,
                "used_extremum_comparator": True,
                "parsers": [p["parser_used"] for p in evidence_pages],
                "evidence_pages": [p["page_id"] for p in evidence_pages],
                "peak_vram_mb": step_a_vram,
                "eval_duration_s": eval_s,
                "status": "NOT_COVERED",
                "latency_s": round(perf_counter() - started, 3),
            }

        citations = resolve_evidence_ids(fields.get("evidence_ids"), evidence)
        if citations is None:
            raise ValueError("Invalid evidence_ids in extremum extraction")

        raw_records = fields.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("Invalid records list in extremum extraction")
        valid_records: list[dict[str, Any]] = []
        for entry in raw_records:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("label"), str)
                and entry["label"].strip()
                and isinstance(entry.get("value"), (int, float))
                and not isinstance(entry.get("value"), bool)
            ):
                valid_records.append(
                    {"label": entry["label"].strip(), "value": float(entry["value"])}
                )
        if len(valid_records) < 2:
            raise ValueError("Need at least 2 records to compare extremum")

        want_min = (
            str(fields.get("direction", "max")).strip().casefold()
            in {"min", "lowest", "smallest", "minimum"}
            or bool(re.search(r"\b(?:lowest|smallest|minimum)\b", question, re.IGNORECASE))
        )
        winner = (
            min(valid_records, key=lambda r: r["value"])
            if want_min
            else max(valid_records, key=lambda r: r["value"])
        )
        unit = str(fields.get("unit", "")).strip()
        metric = str(fields.get("metric", "")).strip() or "Value"

        def _fmt_val(val: float) -> str:
            if unit in {"$", "USD", "dollars", "dollar"}:
                return f"${int(round(val)):,}" if abs(val - round(val)) < 1e-6 else f"${val:,.2f}"
            return format_calc_value(val, unit)

        series_str = ", ".join(f"{r['label']}: {_fmt_val(r['value'])}" for r in valid_records)
        kind_word = "lowest" if want_min else "highest"
        answer = (
            f"{winner['label']} had the {kind_word} {metric} at {_fmt_val(winner['value'])} "
            f"(extracted series: {series_str})"
        )
        return {
            "model": model,
            "think_enabled": enable_thinking,
            "used_extremum_comparator": True,
            "parsers": [p["parser_used"] for p in evidence_pages],
            "evidence_pages": [p["page_id"] for p in evidence_pages],
            "peak_vram_mb": step_a_vram,
            "eval_duration_s": eval_s,
            "status": "answered",
            "answer": answer,
            "citations": citations,
            "extremum_trace": {
                "metric": metric,
                "unit": unit,
                "direction": "min" if want_min else "max",
                "winner": winner,
                "records": valid_records,
            },
            "latency_s": round(perf_counter() - started, 3),
        }
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        fallback = ask_text_model(
            question,
            evidence_pages,
            model=model,
            keep_alive=keep_alive,
            force_think=False,
        )
        fallback["extremum_fallback_reason"] = str(exc)
        fallback["peak_vram_mb"] = max(int(fallback.get("peak_vram_mb") or 0), step_a_vram)
        fallback["latency_s"] = round(perf_counter() - started, 3)
        return fallback


def answer_text_question(
    question: str,
    evidence_pages: list[dict[str, Any]],
    *,
    model: str = "qwen3:4b",
    keep_alive: int | str = 0,
    enable_thinking: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Dispatch text-route QA to AST calculator, extremum comparator, or standard QA."""
    if is_calculation_question(question):
        return "CALC", run_calculation_qa(
            question,
            evidence_pages,
            model=model,
            keep_alive=keep_alive,
            enable_thinking=enable_thinking,
        )
    if is_extremum_question(question):
        return "EXTR", run_extremum_qa(
            question,
            evidence_pages,
            model=model,
            keep_alive=keep_alive,
            enable_thinking=enable_thinking,
        )
    return "TEXT", ask_text_model(
        question,
        evidence_pages,
        model=model,
        keep_alive=keep_alive,
        enable_thinking=enable_thinking,
    )
