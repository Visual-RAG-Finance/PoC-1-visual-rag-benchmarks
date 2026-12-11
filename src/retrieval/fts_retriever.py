"""Dynamic multi-PDF FTS5 retrieval, entity matching, and out-of-scope gating."""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from src.retrieval.page_retrieval import match_query

ADVICE_OR_FORECAST_PATTERN = re.compile(
    r"\b(?:should\s+(?:investors|one|we|i|you)\s+(?:buy|sell|hold|invest)|"
    r"recommend\s+(?:buying|selling|holding|investing)|investment\s+advice|"
    r"forecast\s+(?:the|for)|predict\s+(?:the|what)|"
    r"what\s+will\b.{0,65}\b(?:be|reach|grow|increase|decrease|stock\s+price|share\s+price|"
    r"operating\s+revenue|revenue|earnings|profit|margin)\b|"
    r"will\b.{0,45}\b(?:stock\s+price|share\s+price|operating\s+revenue|revenue|earnings)\b"
    r".{0,25}\bbe\b)",
    re.IGNORECASE,
)

NON_ENTITY_PROPER_WORDS = {
    "A",
    "Activities",
    "Adjusted",
    "An",
    "And",
    "Annual",
    "Appendix",
    "April",
    "Are",
    "As",
    "Asset",
    "Assets",
    "At",
    "Audit",
    "August",
    "Available",
    "Balance",
    "Bank",
    "Based",
    "Benefits",
    "Between",
    "By",
    "Capital",
    "Cash",
    "Center",
    "Changes",
    "Chart",
    "Co",
    "Company",
    "Compliance",
    "Comprehensive",
    "Consolidated",
    "Corp",
    "Corporation",
    "Costs",
    "Count",
    "Customer",
    "Data",
    "December",
    "Development",
    "Did",
    "Diluted",
    "Dividend",
    "Do",
    "Does",
    "During",
    "End",
    "Ended",
    "Equity",
    "Exchange",
    "Exhibit",
    "Expenses",
    "External",
    "February",
    "Figure",
    "Finance",
    "Financial",
    "Fiscal",
    "Flow",
    "Flows",
    "For",
    "Foundation",
    "Free",
    "From",
    "Funds",
    "GAAP",
    "General",
    "Give",
    "Graph",
    "Gross",
    "Group",
    "Growth",
    "How",
    "IFRS",
    "In",
    "Inc",
    "Include",
    "Income",
    "Independent",
    "Index",
    "Into",
    "Investor",
    "Is",
    "January",
    "July",
    "June",
    "Large",
    "Liabilities",
    "Limited",
    "LLC",
    "Ltd",
    "Management",
    "Many",
    "March",
    "Market",
    "May",
    "Month",
    "Months",
    "Net",
    "Non",
    "Note",
    "Notes",
    "November",
    "October",
    "Of",
    "On",
    "Operating",
    "Operations",
    "Or",
    "Page",
    "Per",
    "Performance",
    "Period",
    "Position",
    "Potential",
    "Presentation",
    "Product",
    "Products",
    "Profit",
    "Project",
    "Projects",
    "Public",
    "Reform",
    "Report",
    "Research",
    "Results",
    "Revenue",
    "Revenues",
    "Schedule",
    "Section",
    "Segment",
    "September",
    "Services",
    "Share",
    "Shares",
    "Show",
    "Slide",
    "Small",
    "Statement",
    "Statements",
    "Stock",
    "Summary",
    "Table",
    "Tax",
    "The",
    "Total",
    "Trust",
    "Under",
    "Using",
    "Very",
    "Was",
    "Were",
    "What",
    "When",
    "Where",
    "Which",
    "Who",
    "With",
    "Year",
    "YoY",
}


def extract_entity_candidates(question: str) -> list[str]:
    """Extract capitalized proper-noun entity tokens from a question."""
    tokens = re.findall(r"\b[A-Z][A-Za-z0-9&.-]{1,}\b", question)
    entities: list[str] = []
    for token in tokens:
        cleaned = token.strip(".,'\"")
        if not cleaned or cleaned in NON_ENTITY_PROPER_WORDS:
            continue
        if re.fullmatch(
            r"(?:FY|Q\d+|Q\d+'?\d*|US\$|USD|EUR|GBP|JPY|CNY|\d+.*)",
            cleaned,
            re.IGNORECASE,
        ):
            continue
        entities.append(cleaned)
    return list(dict.fromkeys(entities))


def _get_document_profiles(database: sqlite3.Connection) -> list[tuple[str, str]]:
    """Return (doc_id, profile) pairs from the indexed documents table."""
    return [
        (str(doc_id), str(profile or ""))
        for doc_id, profile in database.execute(
            "SELECT doc_id, profile FROM documents ORDER BY doc_id"
        ).fetchall()
    ]


def match_question_documents(database: sqlite3.Connection, question: str) -> list[str]:
    """Dynamically identify matching doc_ids using whole-word entity specificity against profiles."""
    entities = extract_entity_candidates(question)
    if not entities:
        return []
    docs = _get_document_profiles(database)
    if not docs:
        return []

    patterns = [
        (ent, re.compile(rf"\b{re.escape(ent.casefold())}\b"))
        for ent in entities
    ]
    doc_hits: dict[str, list[str]] = {doc_id: [] for doc_id, _ in docs}
    doc_freq: dict[str, int] = {ent: 0 for ent in entities}
    for doc_id, profile in docs:
        prof_lower = profile.casefold()
        for ent, pat in patterns:
            if pat.search(prof_lower):
                doc_hits[doc_id].append(ent)
                doc_freq[ent] += 1

    scores: list[tuple[float, int, str]] = []
    for doc_id, matched_ents in doc_hits.items():
        if not matched_ents:
            continue
        idf_score = sum(1.0 / doc_freq[ent] for ent in matched_ents)
        scores.append((idf_score, len(matched_ents), doc_id))

    if not scores:
        return []
    scores.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    top_score, _, top_doc = scores[0]
    if len(scores) == 1 or top_score >= scores[1][0] * 1.5:
        return [top_doc]
    return [doc_id for score, _, doc_id in scores if score >= top_score * 0.9]


def check_out_of_scope(database: sqlite3.Connection, question: str) -> tuple[bool, str | None]:
    """Detect out-of-scope investment advice, forecasts, or unknown-entity queries dynamically."""
    if ADVICE_OR_FORECAST_PATTERN.search(question):
        return True, "financial_advice_or_forecast"
    if match_question_documents(database, question):
        return False, None
    entities = extract_entity_candidates(question)
    if entities:
        any_present = False
        for entity in entities:
            hit = database.execute(
                "SELECT 1 FROM pages WHERE pages MATCH ? LIMIT 1",
                (f'"{entity.casefold()}"',),
            ).fetchone()
            if hit is not None:
                any_present = True
                break
        if not any_present:
            return True, "unknown_issuer_not_in_corpus"
    return False, None


def retrieve_top_k(database: sqlite3.Connection, question: str, k: int = 5) -> list[dict[str, Any]]:
    """Retrieve top-k candidate pages using FTS5 BM25 with dynamic document and heading prioritization."""
    match = match_query(question)
    if not match:
        return []

    doc_files = {
        str(did): str(fname)
        for did, fname in database.execute("SELECT doc_id, file FROM documents").fetchall()
    }

    matched_docs = match_question_documents(database, question)
    rows: list[tuple[Any, ...]] = []
    base_cols = (
        "doc_id, page, route, body, doc_profile, heading, word_count, image_count, "
        "rotation, ocr_quality, img_area_ratio"
    )
    select_cols = f"{base_cols}, bm25(pages, 0, 0, 0, 1.0, 2.0, 1.5) AS score "
    if len(matched_docs) == 1:
        rows = database.execute(
            f"SELECT {select_cols}"
            "FROM pages WHERE pages MATCH ? AND doc_id = ? "
            "ORDER BY score, doc_id, page LIMIT ?",
            (match, matched_docs[0], k),
        ).fetchall()

    if not rows:
        rows = database.execute(
            f"SELECT {select_cols}"
            "FROM pages WHERE pages MATCH ? ORDER BY score, doc_id, page LIMIT ?",
            (match, k),
        ).fetchall()

    if len(matched_docs) == 1:
        promoted_row: tuple[Any, ...] | None = None
        page_ref = re.search(r"\b(?:page|slide)\s+(\d+)\b", question, re.IGNORECASE)
        if page_ref:
            cited_page = int(page_ref.group(1))
            promoted_row = database.execute(
                f"SELECT {base_cols}, -999.0 AS score FROM pages WHERE doc_id = ? AND page = ? LIMIT 1",
                (matched_docs[0], cited_page),
            ).fetchone()
        else:
            sec_ref = re.search(
                r"\b(appendix|statement|schedule|exhibit|note|section)\s+([ivx]+|\d+)\b",
                question,
                re.IGNORECASE,
            )
            if sec_ref:
                sec_pat = re.compile(
                    rf"^(?:{re.escape(sec_ref.group(1))})\s+{re.escape(sec_ref.group(2))}\b",
                    re.IGNORECASE,
                )
                pool = database.execute(
                    f"SELECT {select_cols}"
                    "FROM pages WHERE pages MATCH ? AND doc_id = ? "
                    "ORDER BY score, doc_id, page LIMIT 15",
                    (match, matched_docs[0]),
                ).fetchall()
                for cand_row in pool:
                    cand_body = str(cand_row[3] or "")
                    cand_heading = str(cand_row[5] or "")
                    if "table of contents" in cand_heading.casefold():
                        continue
                    if any(
                        sec_pat.match(line.strip()) and not re.search(r"\.{3,}", line)
                        for line in cand_body.splitlines()
                    ):
                        promoted_row = cand_row
                        break

        if promoted_row is not None:
            seen = {(promoted_row[0], promoted_row[1])}
            deduped = [promoted_row]
            for row in rows:
                key = (row[0], row[1])
                if key not in seen:
                    seen.add(key)
                    deduped.append(row)
            rows = deduped[:k]

    return [
        {
            "page_id": f"{doc_id}::p{page}",
            "doc_id": doc_id,
            "file": doc_files.get(doc_id, f"{doc_id}.pdf"),
            "source": doc_id,
            "page": page,
            "route": route,
            "body": body,
            "doc_profile": doc_profile,
            "heading": heading,
            "word_count": word_count,
            "image_count": image_count,
            "rotation": int(rotation),
            "ocr_quality": float(ocr_quality),
            "img_area_ratio": float(img_area_ratio),
            "score": round(float(score), 6),
        }
        for (
            doc_id,
            page,
            route,
            body,
            doc_profile,
            heading,
            word_count,
            image_count,
            rotation,
            ocr_quality,
            img_area_ratio,
            score,
        ) in rows
    ]


def select_context_pages(candidates: list[dict[str, Any]], max_pages: int = 2) -> list[dict[str, Any]]:
    """Select top-1 page plus up to max_pages-1 additional pages from the same document."""
    if not candidates:
        return []
    primary_doc = candidates[0]["doc_id"]
    selected = [candidates[0]]
    for cand in candidates[1:]:
        if len(selected) >= max_pages:
            break
        if cand["doc_id"] == primary_doc:
            selected.append(cand)
    return selected
