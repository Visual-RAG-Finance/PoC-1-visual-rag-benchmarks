"""Evaluation metrics (Hit@k, Recall@5, MRR, refusal, latency) and Markdown reporting."""

from __future__ import annotations

from typing import Any


def compute_retrieval_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Hit@1, Hit@5, Recall@5, MRR overall and per category on answerable questions."""
    answerable = [r for r in records if r["expected_page_ids"]]
    categories: dict[str, list[dict[str, Any]]] = {}
    for row in answerable:
        categories.setdefault(row["category"], []).append(row)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        if not items:
            return {"count": 0, "hit_at_1": 0.0, "hit_at_5": 0.0, "recall_at_5": 0.0, "mrr": 0.0}
        hit1 = 0
        hit5 = 0
        recall_sum = 0.0
        mrr_sum = 0.0
        for item in items:
            expected = set(item["expected_page_ids"])
            retrieved = [c["page_id"] for c in item["candidates"][:5]]
            if retrieved and retrieved[0] in expected:
                hit1 += 1
            matched = expected.intersection(retrieved)
            if matched:
                hit5 += 1
            recall_sum += len(matched) / len(expected)
            rr = 0.0
            for rank_idx, pid in enumerate(retrieved, start=1):
                if pid in expected:
                    rr = 1.0 / rank_idx
                    break
            mrr_sum += rr
        n = len(items)
        return {
            "count": n,
            "hit_at_1_count": hit1,
            "hit_at_5_count": hit5,
            "hit_at_1": round(hit1 / n, 4),
            "hit_at_5": round(hit5 / n, 4),
            "recall_at_5": round(recall_sum / n, 4),
            "mrr": round(mrr_sum / n, 4),
        }

    return {
        "overall": _agg(answerable),
        "by_category": {cat: _agg(items) for cat, items in categories.items()},
    }


def compute_refusal_metrics(records: list[dict[str, Any]], track_key: str) -> dict[str, Any]:
    """Compute out-of-scope NOT_COVERED refusal rate for a given QA track."""
    oos = [r for r in records if r["category"] == "out_of_scope"]
    if not oos:
        return {"count": 0, "refused": 0, "refusal_rate": 0.0}
    refused = sum(1 for r in oos if r.get(track_key, {}).get("status") == "NOT_COVERED")
    return {
        "count": len(oos),
        "refused": refused,
        "refusal_rate": round(refused / len(oos), 4),
    }


def compute_avg_latency(records: list[dict[str, Any]], track_key: str) -> float:
    """Compute mean end-to-end latency (retrieval + QA) in seconds for a track."""
    vals = [
        r[track_key]["latency_s"] + r["retrieval_seconds"]
        for r in records
        if track_key in r and "latency_s" in r[track_key]
    ]
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def render_report_md(records: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    """Generate a human-auditable Markdown report comparing Text, Visual, and Routed tracks."""
    ret = summary["retrieval"]["overall"]
    by_track = summary["hardware"].get("peak_vram_by_track", {})
    auto_rot = summary["index"].get("auto_rotated_pages") or []
    lines = [
        f"# Story 1 Dual-Route Benchmark Report ({summary['index']['total_pages']} Pages / {len(records)} Questions)",
        "",
        f"- **Index time:** {summary['index']['index_seconds']} s "
        f"(OCR: {summary['index']['ocr_seconds']} s, "
        f"Pages: {summary['index']['total_pages']}, "
        f"SQLite size: {round(summary['index']['index_disk_bytes'] / (1024 * 1024), 2)} MB"
        f"{', Auto-rotated: ' + ', '.join(auto_rot) if auto_rot else ''})",
        f"- **Retrieval ({ret['count']} answerable):** Hit@1 = `{ret.get('hit_at_1_count', 0)}/{ret['count']}` "
        f"({ret['hit_at_1']:.1%}), Hit@5 = `{ret.get('hit_at_5_count', 0)}/{ret['count']}` "
        f"({ret['hit_at_5']:.1%}), Recall@5 = {ret['recall_at_5']:.1%}, MRR = `{ret['mrr']:.3f}`",
        f"- **Peak VRAM:** {summary['hardware'].get('peak_vram_mb')} MiB "
        f"(Text: {by_track.get('text_mb', 0)} MiB, Visual: {by_track.get('visual_mb', 0)} MiB) · "
        f"**Peak Process RAM:** {summary['hardware'].get('peak_ram_mb')} MiB",
        "",
        "## Per-Question Responses",
        "",
        "| ID | Category | Expected Pages | Top-3 Retrieved | Route | Text (`qwen3:4b`) | Visual Crop (`qwen2.5vl:3b`) | Expected Answer |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for rec in records:
        top3 = ", ".join(c["page_id"] for c in rec["candidates"][:3]) or "—"
        exp_pages = ", ".join(rec["expected_page_ids"]) or "—"
        text_res = rec.get("text_result", {})
        vis_res = rec.get("visual_result", {})
        t_str = (
            text_res.get("answer", text_res.get("status", "—"))
            if text_res.get("status") == "answered"
            else f"{text_res.get('status', '—')} ({text_res.get('reason', '')})"
        )
        v_str = (
            vis_res.get("answer", vis_res.get("status", "—"))
            if vis_res.get("status") == "answered"
            else f"{vis_res.get('status', '—')} ({vis_res.get('reason', '')})"
        )
        t_clean = str(t_str).replace("|", "\\|").replace("\n", " ")
        v_clean = str(v_str).replace("|", "\\|").replace("\n", " ")
        exp_clean = str(rec["expected_answer"]).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {rec['id']} | {rec['category']} | {exp_pages} | {top3} | "
            f"{rec.get('chosen_route', '—')} | {t_clean} | {v_clean} | {exp_clean} |"
        )
    lines.append("")
    return "\n".join(lines)
