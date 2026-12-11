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
    """Parse JSON QA reply and verify citation IDs (supporting either list or string IDs)."""
    try:
        fields = json_loads(reply)
    except ValueError:
        return {"status": "invalid_response"}
    if not isinstance(fields, dict) or not isinstance(fields.get("answer"), str):
        return {"status": "invalid_response"}
    answer = fields["answer"].strip()
    if answer == "NOT_COVERED":
        return {"status": "NOT_COVERED"}

    raw_ids = fields["evidence_ids"] if "evidence_ids" in fields else fields.get("evidence_id")
    citations = resolve_evidence_ids(raw_ids, evidence)
    if not answer or citations is None:
        return {"status": "invalid_citation"}

    return {
        "status": "answered",
        "answer": answer,
        "citations": citations,
    }


def json_loads(raw: str) -> Any:
    """Thin wrapper for json.loads to keep imports minimal."""
    import json

    return json.loads(raw)


def format_evidence_blocks(evidence: dict[str, dict[str, Any]]) -> str:
    """Format retrieved text evidence blocks with metadata headers for LLM prompts."""
    blocks = [
        f"\n\nEvidence ID: {eid} (Document: {page['doc_id']}, Page: {page['page']}, "
        f"Parser: {page['parser_used']})\n{page['evidence_text']}"
        for eid, page in evidence.items()
    ]
    return "".join(blocks)
