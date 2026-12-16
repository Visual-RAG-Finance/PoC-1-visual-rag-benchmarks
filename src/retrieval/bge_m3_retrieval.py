"""E7 retrieval comparison: unchanged BM25, dense BGE-M3, and RRF hybrid.

This module keeps the shared page extraction, canonical page IDs
(``<source>::p<page>``), and unchanged BM25 ranking from
``src.retrieval.page_retrieval`` fixed while adding two clearly labelled
Story 2 integration experiment arms:

1. ``dense_bge_m3`` — Local Ollama ``bge-m3`` embeddings (verified ID prefix
   ``790764642607``) over fixed page ``body`` text only (never prepending
   issuer metadata). Long pages are split within page boundaries into
   450-word windows with 64-word overlap; page relevance is aggregated by
   max-pooling cosine similarity across that page's windows. Ties break
   deterministically by ``(-score, source, page)``.
2. ``hybrid_rrf`` — Reciprocal Rank Fusion over all BM25-matched pages and
   all dense-ranked pages with ``k = 60``, 1-based ranks, missing pages
   scoring ``0.0``, no pre-fusion cutoff, and no reranker:
   ``score(p) = (1 / (60 + r_bm25) if present else 0) +
                (1 / (60 + r_dense) if present else 0)``.
   Ties break deterministically by ``(-rrf_score, source, page)``.

Embeddings run in small batches and explicitly unload ``bge-m3``
(``keep_alive = 0``) before any Qwen text or vision model calls.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from urllib.request import Request, urlopen

from src.retrieval.page_retrieval import rank as bm25_rank_unchanged

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
BGE_M3_MODEL = "bge-m3"
EXPECTED_BGE_M3_ID_PREFIX = "790764642607"

DEFAULT_WINDOW_WORDS = 450
DEFAULT_OVERLAP_WORDS = 64
DEFAULT_BATCH_SIZE = 8
RRF_K = 60
DEFAULT_TOP_K = 5
READ_TOP_N = 3

ARM_BM25 = "bm25"
ARM_DENSE_BGE_M3 = "dense_bge_m3"
ARM_HYBRID_RRF = "hybrid_rrf"

ARM_LABELS = {
    ARM_BM25: {
        "arm": ARM_BM25,
        "experiment_scope": "story1_baseline",
        "label": "Story 1 baseline unchanged BM25",
    },
    ARM_DENSE_BGE_M3: {
        "arm": ARM_DENSE_BGE_M3,
        "experiment_scope": "story2_integration_experiment",
        "label": "Story 2 integration experiment: dense BGE-M3",
    },
    ARM_HYBRID_RRF: {
        "arm": ARM_HYBRID_RRF,
        "experiment_scope": "story2_integration_experiment",
        "label": "Story 2 integration experiment: BM25 + BGE-M3 RRF (k=60, no reranker)",
    },
}


def canonical_page_id(source: str, page: int) -> str:
    """Return the canonical page identifier used across Story 1 and Story 2."""
    return f"{source}::p{page}"


def selected_evidence_from_candidates(
    candidates: list[dict[str, Any]],
    limit: int = READ_TOP_N,
) -> list[dict[str, Any]]:
    """Build E1..En evidence metadata from the top retrieved pages."""
    if limit < 1:
        raise ValueError("limit must be positive")
    return [
        {
            "id": f"E{index}",
            "source": page["source"],
            "page": page["page"],
            "page_id": canonical_page_id(page["source"], page["page"]),
            "route": page["route"],
        }
        for index, page in enumerate(candidates[:limit], start=1)
    ]


def public_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Strip full page text from a candidate record while preserving IDs and scores."""
    item = {key: value for key, value in candidate.items() if key != "body"}
    item.setdefault("page_id", canonical_page_id(candidate["source"], candidate["page"]))
    return item


def split_page_text(
    text: str,
    max_words: int = DEFAULT_WINDOW_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[str]:
    """Split a single page's fixed body text into overlapping word windows.

    Splitting never crosses page boundaries and never prepends issuer or
    external metadata. Pages with ``<= max_words`` whitespace-delimited words
    remain a single untouched segment.
    """
    if max_words < 1:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must satisfy 0 <= overlap_words < max_words")
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [text]

    step = max_words - overlap_words
    windows: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        windows.append(" ".join(words[start:end]))
        if end >= len(words):
            break
        start += step
    return windows


def load_indexed_pages(database: sqlite3.Connection) -> list[dict[str, Any]]:
    """Read fixed page body text and metadata from the SQLite FTS5 index.

    Deliberately excludes the ``issuer`` column from the dense embedding input
    so dense retrieval embeds fixed page body text only.
    """
    rows = database.execute(
        "SELECT source, page, route, body FROM pages ORDER BY source, page"
    ).fetchall()
    return [
        {
            "source": source,
            "page": page,
            "page_id": canonical_page_id(source, page),
            "route": route,
            "body": body,
        }
        for source, page, route, body in rows
    ]


def _normalize_vector(vector: list[float]) -> list[float]:
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("Embedding vector contains non-finite values (NaN or Inf)")
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def _dot(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError(f"Embedding dimension mismatch: {len(left)} vs {len(right)}")
    return sum(a * b for a, b in zip(left, right, strict=True))


def get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    """Perform a local HTTP GET request returning JSON."""
    request = Request(url, headers={"Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def post_json(url: str, payload: dict[str, Any], timeout: int = 300) -> dict[str, Any]:
    """Perform a local HTTP POST request with a JSON payload."""
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _strip_digest_prefix(digest: str) -> str:
    return digest.removeprefix("sha256:").strip().lower()


def verify_bge_m3_model(
    model: str = BGE_M3_MODEL,
    expected_id_prefix: str = EXPECTED_BGE_M3_ID_PREFIX,
    base_url: str = OLLAMA_BASE_URL,
) -> dict[str, Any]:
    """Verify the local Ollama bge-m3 model exists and matches the pinned ID prefix."""
    tags = get_json(f"{base_url.rstrip('/')}/api/tags")
    models = tags.get("models")
    if not isinstance(models, list):
        raise ValueError("Unexpected Ollama /api/tags response: missing models list")

    accepted_names = {model}
    if ":" not in model:
        accepted_names.add(f"{model}:latest")

    matched = next(
        (
            entry
            for entry in models
            if isinstance(entry, dict)
            and (
                entry.get("name") in accepted_names
                or entry.get("model") in accepted_names
            )
        ),
        None,
    )
    if matched is None:
        raise ValueError(
            f"Required local Ollama model {model!r} is not installed in /api/tags."
        )

    raw_digest = str(matched.get("digest", ""))
    digest = _strip_digest_prefix(raw_digest)
    expected = _strip_digest_prefix(expected_id_prefix)
    if not expected or not digest.startswith(expected):
        raise ValueError(
            f"Ollama model {matched.get('name')!r} ID mismatch: "
            f"expected prefix {expected!r}, found digest {digest!r}"
        )

    return {
        "model": matched.get("name", model),
        "digest": digest,
        "model_id": digest[:12],
        "expected_id_prefix": expected,
        "verified": True,
    }


def unload_embed_model(
    model: str = BGE_M3_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> None:
    """Explicitly instruct local Ollama to unload the embedding model from memory."""
    post_json(
        f"{base_url.rstrip('/')}/api/embed",
        {"model": model, "input": "", "keep_alive": 0},
    )


def embed_texts(
    texts: list[str],
    *,
    model: str = BGE_M3_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    unload_after: bool = True,
    base_url: str = OLLAMA_BASE_URL,
) -> list[list[float]]:
    """Embed texts in small batches via local Ollama /api/embed and optionally unload.

    If an error occurs mid-run while ``unload_after=True``, a best-effort unload
    is attempted before re-raising so VRAM/RAM is freed before subsequent calls.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not texts:
        if unload_after:
            unload_embed_model(model=model, base_url=base_url)
        return []

    url = f"{base_url.rstrip('/')}/api/embed"
    embeddings: list[list[float]] = []
    total = len(texts)
    unloaded = False
    try:
        for start in range(0, total, batch_size):
            batch = texts[start : start + batch_size]
            is_last = start + batch_size >= total
            keep_alive: int | str = 0 if (is_last and unload_after) else "5m"
            response = post_json(
                url,
                {"model": model, "input": batch, "keep_alive": keep_alive},
            )
            batch_vectors = response.get("embeddings")
            if not isinstance(batch_vectors, list) or len(batch_vectors) != len(batch):
                raise ValueError(
                    f"Ollama /api/embed returned {len(batch_vectors) if isinstance(batch_vectors, list) else 'invalid'} "
                    f"embeddings for batch of size {len(batch)}"
                )
            for vector in batch_vectors:
                if not isinstance(vector, list) or not vector:
                    raise ValueError("Ollama /api/embed returned an empty embedding vector")
                floats = [float(value) for value in vector]
                if not all(math.isfinite(value) for value in floats):
                    raise ValueError(
                        "Ollama /api/embed returned non-finite embedding values (NaN or Inf)"
                    )
                embeddings.append(floats)
            if is_last and unload_after:
                unloaded = True
    finally:
        if unload_after and not unloaded:
            try:
                unload_embed_model(model=model, base_url=base_url)
            except (OSError, ValueError):
                pass
    return embeddings


@dataclass(frozen=True)
class PageSegment:
    """One deterministic text window belonging to a single canonical PDF page."""

    page_index: int
    source: str
    page: int
    page_id: str
    segment_index: int
    text: str


class DensePageIndex:
    """In-memory dense BGE-M3 page index with documented windowing & max-pooling."""

    def __init__(
        self,
        *,
        pages: list[dict[str, Any]],
        segments: list[PageSegment],
        segment_vectors: list[list[float]],
        window_words: int = DEFAULT_WINDOW_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
        model: str = BGE_M3_MODEL,
        model_info: dict[str, Any] | None = None,
        embed_seconds: float = 0.0,
        base_url: str = OLLAMA_BASE_URL,
    ) -> None:
        if len(segments) != len(segment_vectors):
            raise ValueError("Segment count must match embedding vector count")
        self.pages = pages
        self.segments = segments
        self.segment_vectors = [_normalize_vector(vec) for vec in segment_vectors]
        self.window_words = window_words
        self.overlap_words = overlap_words
        self.model = model
        self.model_info = model_info or {}
        self.embed_seconds = embed_seconds
        self.base_url = base_url

        self._page_segment_counts: dict[int, int] = {}
        for segment in segments:
            self._page_segment_counts[segment.page_index] = (
                self._page_segment_counts.get(segment.page_index, 0) + 1
            )

    @classmethod
    def build(
        cls,
        pages: list[dict[str, Any]],
        *,
        model: str = BGE_M3_MODEL,
        expected_id_prefix: str = EXPECTED_BGE_M3_ID_PREFIX,
        window_words: int = DEFAULT_WINDOW_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        unload_after: bool = True,
        verify_model: bool = True,
        base_url: str = OLLAMA_BASE_URL,
    ) -> DensePageIndex:
        """Build a dense page index from fixed page body text in small batches."""
        model_info: dict[str, Any] = {"model": model, "verified": False}
        if verify_model:
            model_info = verify_bge_m3_model(
                model=model,
                expected_id_prefix=expected_id_prefix,
                base_url=base_url,
            )

        segments: list[PageSegment] = []
        for page_index, page in enumerate(pages):
            windows = split_page_text(
                page["body"],
                max_words=window_words,
                overlap_words=overlap_words,
            )
            page_id = canonical_page_id(page["source"], page["page"])
            for segment_index, window_text in enumerate(windows):
                segments.append(
                    PageSegment(
                        page_index=page_index,
                        source=page["source"],
                        page=page["page"],
                        page_id=page_id,
                        segment_index=segment_index,
                        text=window_text,
                    )
                )

        started = perf_counter()
        vectors = embed_texts(
            [segment.text for segment in segments],
            model=model,
            batch_size=batch_size,
            unload_after=unload_after,
            base_url=base_url,
        )
        embed_seconds = round(perf_counter() - started, 6)
        return cls(
            pages=pages,
            segments=segments,
            segment_vectors=vectors,
            window_words=window_words,
            overlap_words=overlap_words,
            model=model,
            model_info=model_info,
            embed_seconds=embed_seconds,
            base_url=base_url,
        )

    def embed_queries(
        self,
        queries: list[str],
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        unload_after: bool = True,
    ) -> list[list[float]]:
        """Embed query strings in small batches and optionally unload bge-m3."""
        return embed_texts(
            queries,
            model=self.model,
            batch_size=batch_size,
            unload_after=unload_after,
            base_url=self.base_url,
        )

    def rank_from_query_vector(
        self,
        query_vector: list[float],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Rank all indexed pages by max-pooled cosine similarity over page windows.

        Deterministic tie-breaking: ``(-score, source, page)``.
        """
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        if not self.segments:
            return []

        unit_query = _normalize_vector(query_vector)
        best_by_page: dict[int, tuple[float, int]] = {}
        for segment, vector in zip(self.segments, self.segment_vectors, strict=True):
            similarity = _dot(unit_query, vector)
            current = best_by_page.get(segment.page_index)
            if current is None or similarity > current[0]:
                best_by_page[segment.page_index] = (similarity, segment.segment_index)

        scored: list[dict[str, Any]] = []
        for page_index, (score, best_segment_index) in best_by_page.items():
            page = self.pages[page_index]
            scored.append(
                {
                    "source": page["source"],
                    "page": page["page"],
                    "page_id": canonical_page_id(page["source"], page["page"]),
                    "route": page["route"],
                    "body": page["body"],
                    "score": score,
                    "best_segment_index": best_segment_index,
                    "segment_count": self._page_segment_counts[page_index],
                }
            )

        scored.sort(key=lambda item: (-item["score"], item["source"], item["page"]))
        for position, item in enumerate(scored, start=1):
            item["dense_rank"] = position

        return scored[:top_k] if top_k is not None else scored


def rank_bm25_all(
    database: sqlite3.Connection,
    question: str,
    total_pages: int,
) -> list[dict[str, Any]]:
    """Run unchanged BM25 ranking across all matching pages in the corpus.

    Calls ``src.retrieval.page_retrieval.rank`` directly without altering query
    tokenization, weights, or the named statement heading rule.
    """
    if total_pages < 1:
        return []
    ranked = bm25_rank_unchanged(database, question, top_k=total_pages)
    annotated: list[dict[str, Any]] = []
    for position, page in enumerate(ranked, start=1):
        annotated.append(
            {
                **page,
                "page_id": canonical_page_id(page["source"], page["page"]),
                "bm25_rank": position,
            }
        )
    return annotated


def reciprocal_rank_fusion(
    bm25_ranked: list[dict[str, Any]],
    dense_ranked: list[dict[str, Any]],
    *,
    k: int = RRF_K,
    top_k: int | None = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Fuse all BM25-matched pages and all dense-ranked pages via RRF.

    Formula:
        ``rrf_score(p) = (1 / (k + bm25_rank) if p in bm25 else 0.0)``
        ``             + (1 / (k + dense_rank) if p in dense else 0.0)``
    with 1-based ranks, ``k = 60`` by default, missing pages contributing zero,
    no pre-fusion cutoff, and no reranker.

    Deterministic tie-breaking: ``(-rrf_score, source, page)``.
    """
    if k < 1:
        raise ValueError("RRF k must be positive")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")

    bm25_by_key: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    for position, page in enumerate(bm25_ranked, start=1):
        key = (page["source"], page["page"])
        if key not in bm25_by_key:
            bm25_by_key[key] = (position, page)

    dense_by_key: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    for position, page in enumerate(dense_ranked, start=1):
        key = (page["source"], page["page"])
        if key not in dense_by_key:
            dense_by_key[key] = (position, page)

    all_keys = set(bm25_by_key) | set(dense_by_key)
    fused: list[dict[str, Any]] = []
    for key in all_keys:
        bm25_entry = bm25_by_key.get(key)
        dense_entry = dense_by_key.get(key)
        base = dense_entry[1] if dense_entry is not None else bm25_entry[1]

        bm25_pos = bm25_entry[0] if bm25_entry is not None else None
        dense_pos = dense_entry[0] if dense_entry is not None else None
        bm25_contrib = (1.0 / (k + bm25_pos)) if bm25_pos is not None else 0.0
        dense_contrib = (1.0 / (k + dense_pos)) if dense_pos is not None else 0.0
        rrf_score = bm25_contrib + dense_contrib

        fused.append(
            {
                "source": base["source"],
                "page": base["page"],
                "page_id": canonical_page_id(base["source"], base["page"]),
                "route": base["route"],
                "body": base["body"],
                "score": rrf_score,
                "rrf_score": rrf_score,
                "bm25_rank": bm25_pos,
                "bm25_score": bm25_entry[1].get("score") if bm25_entry is not None else None,
                "dense_rank": dense_pos,
                "dense_score": dense_entry[1].get("score") if dense_entry is not None else None,
            }
        )

    fused.sort(key=lambda item: (-item["score"], item["source"], item["page"]))
    for position, item in enumerate(fused, start=1):
        item["rrf_rank"] = position

    return fused[:top_k] if top_k is not None else fused


def retrieval_strategy_metadata(
    *,
    window_words: int = DEFAULT_WINDOW_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rrf_k: int = RRF_K,
    top_k: int = DEFAULT_TOP_K,
    read_top_n: int = READ_TOP_N,
    bge_m3_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return full machine-readable documentation of E7 retrieval settings."""
    return {
        "fixed_page_text_only": True,
        "prepend_issuer_to_dense": False,
        "canonical_page_id_format": "<source>::p<page>",
        "top_k_saved": top_k,
        "read_top_n": read_top_n,
        "reranker": None,
        "bm25": {
            **ARM_LABELS[ARM_BM25],
            "implementation": "src.retrieval.page_retrieval.rank (unchanged)",
            "tie_breaking": "SQLite ORDER BY bm25(pages, 0, 0, 0, 1.0, 2.0) ASC, source ASC, page ASC",
        },
        "dense_bge_m3": {
            **ARM_LABELS[ARM_DENSE_BGE_M3],
            "model": BGE_M3_MODEL,
            "expected_id_prefix": EXPECTED_BGE_M3_ID_PREFIX,
            "verified_model": bge_m3_info,
            "splitting": {
                "unit": "whitespace_words",
                "within_page_only": True,
                "window_words": window_words,
                "overlap_words": overlap_words,
                "short_page_policy": "single_untouched_segment",
            },
            "aggregation": "max_pooling_cosine_similarity_per_page",
            "batch_size": batch_size,
            "unload_before_qwen": True,
            "tie_breaking": "(-score, source, page)",
        },
        "hybrid_rrf": {
            **ARM_LABELS[ARM_HYBRID_RRF],
            "formula": "sum(1 / (k + rank)) with 1-based ranks; missing pages contribute 0.0",
            "k": rrf_k,
            "input_scope": "all BM25-matched pages fused with all dense-ranked pages",
            "pre_fusion_cutoff": None,
            "reranker": None,
            "tie_breaking": "(-rrf_score, source, page)",
        },
    }
