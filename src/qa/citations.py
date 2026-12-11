"""Metadata-only citation verification and evidence prompt formatting."""

from __future__ import annotations

from typing import Any


def resolve_evidence_ids(
    raw_ids: Any,
    evidence: dict[str, dict[str, Any]],
) -> list[dict[str, Any]] | None:
    """Validate and deduplicate evidence IDs (str or list[str]) against retrieved metadata."""
    if isinstance(raw_ids, str):
        stripped = raw_ids.strip()
        ids = [stripped] if stripped else []
    elif isinstance(raw_ids, list):
        if any(not isinstance(item, str) for item in raw_ids):
            return None
        ids = [item.strip() for item in raw_ids if item.strip()]
    else:
        return None

    if not ids or any(eid not in evidence for eid in ids):
        return None

    return [
        {"source": evidence[eid]["source"], "page": evidence[eid]["page"]}
        for eid in dict.fromkeys(ids)
    ]


def parse_verified_response(reply: str, evidence: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Parse JSON QA reply, verify citation IDs, and preserve all verified requested_items."""
    try:
        fields = json_loads(reply)
    except ValueError:
        return {"status": "invalid_response"}
    if not isinstance(fields, dict) or not isinstance(fields.get("answer"), str):
        return {"status": "invalid_response"}
    answer = fields["answer"].strip()
    if answer == "NOT_COVERED":
        return {"status": "NOT_COVERED"}

    verified_items: list[dict[str, str]] = []
    item_eids: list[str] = []
    if "requested_items" in fields:
        raw_items = fields["requested_items"]
        if not isinstance(raw_items, list):
            return {"status": "invalid_response"}
        for entry in raw_items:
            if not isinstance(entry, dict):
                return {"status": "invalid_response"}
            item_label = str(entry.get("item", "")).strip()
            item_val = str(entry.get("value", "")).strip()
            item_eid = str(entry.get("evidence_id", "")).strip()
            if not item_val or item_val.upper() == "NOT_COVERED":
                continue
            if not item_eid or item_eid not in evidence:
                return {"status": "invalid_citation"}
            verified_items.append(
                {"item": item_label, "value": item_val, "evidence_id": item_eid}
            )
            item_eids.append(item_eid)

    raw_ids = fields["evidence_ids"] if "evidence_ids" in fields else fields.get("evidence_id")
    if isinstance(raw_ids, list):
        combined_ids: Any = list(raw_ids) + item_eids
    elif isinstance(raw_ids, str):
        combined_ids = ([raw_ids] if raw_ids.strip() else []) + item_eids
    else:
        combined_ids = item_eids if item_eids else raw_ids

    citations = resolve_evidence_ids(combined_ids, evidence)
    if not answer or citations is None:
        return {"status": "invalid_citation"}

    if verified_items:
        answer_lower = answer.casefold()
        missing_parts: list[str] = []
        for entry in verified_items:
            if entry["value"].casefold() not in answer_lower:
                part = f"{entry['item']}: {entry['value']}" if entry["item"] else entry["value"]
                missing_parts.append(part)
        if missing_parts:
            sep = "; " if not answer.endswith((".", ";")) else " "
            answer = f"{answer}{sep}" + "; ".join(missing_parts)

    result: dict[str, Any] = {
        "status": "answered",
        "answer": answer,
        "citations": citations,
    }
    if verified_items:
        result["requested_items"] = verified_items
    return result


def json_loads(raw: str) -> Any:
    """Thin wrapper for json.loads to keep imports minimal."""
    import json

    return json.loads(raw)


def format_evidence_blocks(
    evidence: dict[str, dict[str, Any]], max_total_chars: int = 9500
) -> str:
    """Format retrieved evidence blocks with a total character budget protecting num_ctx=4096."""
    blocks: list[str] = []
    remaining = max_total_chars
    for eid, page in evidence.items():
        if remaining <= 200:
            break
        header = (
            f"\n\nEvidence ID: {eid} (Document: {page['doc_id']}, Page: {page['page']}, "
            f"Parser: {page['parser_used']})\n"
        )
        body = str(page["evidence_text"])
        budget = max(0, remaining - len(header))
        if len(body) > budget:
            body = body[:budget].rstrip() + "\n[...truncated for context budget]"
        block = header + body
        blocks.append(block)
        remaining -= len(block)
    return "".join(blocks)
