"""CPU-only unit tests for E7 BGE-M3 dense retrieval and RRF fusion."""

from __future__ import annotations

import sqlite3

import pytest

from src.retrieval import bge_m3_retrieval as e7
from src.retrieval import page_retrieval


def test_verify_bge_m3_model_accepts_pinned_id_prefix(monkeypatch):
    full_digest = "790764642607" + "a" * 52
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [
                {"name": "qwen3:4b", "digest": "359d7dd4bcda" + "0" * 52},
                {"name": "bge-m3:latest", "digest": f"sha256:{full_digest}"},
            ]
        },
    )
    info = e7.verify_bge_m3_model()
    assert info["verified"] is True
    assert info["model"] == "bge-m3:latest"
    assert info["model_id"] == "790764642607"
    assert info["digest"] == full_digest


def test_verify_bge_m3_model_rejects_wrong_id_or_missing(monkeypatch):
    monkeypatch.setattr(
        e7,
        "get_json",
        lambda url, timeout=30: {
            "models": [{"name": "bge-m3:latest", "digest": "deadbeef1234" + "0" * 52}]
        },
    )
    with pytest.raises(ValueError, match="ID mismatch"):
        e7.verify_bge_m3_model()

    monkeypatch.setattr(e7, "get_json", lambda url, timeout=30: {"models": []})
    with pytest.raises(ValueError, match="not installed"):
        e7.verify_bge_m3_model()


def test_split_page_text_keeps_short_pages_untouched_and_windows_long_pages():
    short = "  Line one\nLine two   with spacing  "
    assert e7.split_page_text(short, max_words=450, overlap_words=64) == [short]
    assert e7.split_page_text("   \n\t  ") == []

    words = [f"w{i}" for i in range(900)]
    windows = e7.split_page_text(" ".join(words), max_words=450, overlap_words=64)
    assert len(windows) == 3
    w0, w1, w2 = [chunk.split() for chunk in windows]
    assert (len(w0), len(w1), len(w2)) == (450, 450, 128)
    assert w0[-64:] == w1[:64]
    assert w1[-64:] == w2[:64]
    assert w2[-1] == "w899"

    with pytest.raises(ValueError):
        e7.split_page_text("hello", max_words=10, overlap_words=10)


def test_embed_texts_batches_and_unloads_on_last_batch_and_error(monkeypatch):
    payloads: list[dict] = []

    def fake_post(url, payload, timeout=300):
        payloads.append(payload)
        if payload["input"] == "":
            return {"embeddings": []}
        return {"embeddings": [[1.0, 0.0] for _ in payload["input"]]}

    monkeypatch.setattr(e7, "post_json", fake_post)
    vectors = e7.embed_texts([f"doc {i}" for i in range(5)], batch_size=2, unload_after=True)
    assert len(vectors) == 5
    assert [len(p["input"]) for p in payloads] == [2, 2, 1]
    assert [p["keep_alive"] for p in payloads] == ["5m", "5m", 0]

    # Mid-batch error still triggers explicit unload before propagating.
    error_payloads: list[dict] = []

    def failing_post(url, payload, timeout=300):
        error_payloads.append(payload)
        if payload["input"] == "":
            return {"embeddings": []}
        if len(error_payloads) == 2:
            raise OSError("Ollama connection reset")
        return {"embeddings": [[1.0, 0.0] for _ in payload["input"]]}

    monkeypatch.setattr(e7, "post_json", failing_post)
    with pytest.raises(OSError, match="connection reset"):
        e7.embed_texts(["a", "b", "c", "d"], batch_size=2, unload_after=True)
    assert error_payloads[-1] == {"model": "bge-m3", "input": "", "keep_alive": 0}


def test_dense_index_embeds_fixed_body_only_max_pools_and_breaks_ties(monkeypatch):
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "source UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, "
        "tokenize='porter unicode61')"
    )
    long_body = " ".join(["noise"] * 500 + ["target_signal"] * 50)
    db.executemany(
        "INSERT INTO pages VALUES (?, ?, ?, ?, ?)",
        [
            ("doc-b", 2, "text", "exact tie body", "SECRET_ISSUER_NAME"),
            ("doc-a", 3, "text", "exact tie body", "ANOTHER_ISSUER"),
            ("doc-a", 1, "image", long_body, "THIRD_ISSUER"),
        ],
    )
    pages = e7.load_indexed_pages(db)
    db.close()

    embedded_inputs: list[str] = []

    def fake_embed(texts, **kwargs):
        embedded_inputs.extend(texts)
        vectors = []
        for text in texts:
            if "target_signal" in text:
                vectors.append([1.0, 0.0])
            elif "exact tie body" in text:
                vectors.append([0.6, 0.8])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    monkeypatch.setattr(e7, "embed_texts", fake_embed)
    index = e7.DensePageIndex.build(
        pages,
        window_words=450,
        overlap_words=64,
        batch_size=2,
        verify_model=False,
    )

    # Issuer metadata must never be prepended to fixed page body text.
    assert all("ISSUER" not in text for text in embedded_inputs)
    # Long page splits into 2 windows; two short pages stay 1 window each.
    assert len(index.segments) == 4

    ranked = index.rank_from_query_vector([1.0, 0.0], top_k=5)
    assert [item["page_id"] for item in ranked] == [
        "doc-a::p1",
        "doc-a::p3",
        "doc-b::p2",
    ]
    # Max-pooling picks window 1 (containing target_signal) for doc-a::p1.
    assert ranked[0]["score"] == pytest.approx(1.0)
    assert ranked[0]["best_segment_index"] == 1
    assert ranked[0]["segment_count"] == 2
    assert ranked[0]["route"] == "image"
    # Equal cosine scores break deterministically by (source, page).
    assert ranked[1]["score"] == pytest.approx(ranked[2]["score"])
    assert [item["dense_rank"] for item in ranked] == [1, 2, 3]


def test_bm25_parity_and_rrf_exact_math_without_cutoff_or_reranker():
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "source UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, "
        "tokenize='porter unicode61')"
    )
    rows = [
        ("doc-a", i, "text", f"revenue operating income {i}" if i <= 25 else "unrelated text", "Co")
        for i in range(1, 31)
    ]
    db.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", rows)

    baseline_top5 = page_retrieval.rank(db, "revenue operating income", top_k=5)
    full_bm25 = e7.rank_bm25_all(db, "revenue operating income", total_pages=len(rows))
    db.close()

    assert [(p["source"], p["page"]) for p in full_bm25[:5]] == [
        (p["source"], p["page"]) for p in baseline_top5
    ]
    assert len(full_bm25) == 25  # Pages 26..30 did not match BM25

    # Construct dense ranking where BM25 rank 25 is dense rank 1,
    # and page 30 (missing from BM25) is dense rank 2.
    dense_order = [
        {"source": "doc-a", "page": 25, "route": "text", "body": "b", "score": 0.99},
        {"source": "doc-a", "page": 30, "route": "text", "body": "b", "score": 0.95},
        {"source": "doc-a", "page": 1, "route": "text", "body": "b", "score": 0.90},
    ]
    fused = e7.reciprocal_rank_fusion(full_bm25, dense_order, k=60, top_k=5)
    by_page = {item["page"]: item for item in fused}

    # Page 1: BM25 rank 1 + dense rank 3 => 1/61 + 1/63
    assert by_page[1]["rrf_score"] == pytest.approx(1 / 61 + 1 / 63)
    assert by_page[1]["bm25_rank"] == 1
    assert by_page[1]["dense_rank"] == 3

    # Page 25: BM25 rank 25 (no arbitrary cutoff!) + dense rank 1 => 1/85 + 1/61
    assert by_page[25]["rrf_score"] == pytest.approx(1 / 85 + 1 / 61)
    assert by_page[25]["bm25_rank"] == 25
    assert by_page[25]["dense_rank"] == 1

    # Page 30: missing from BM25 (contributes 0.0) + dense rank 2 => 1/62
    assert by_page[30]["rrf_score"] == pytest.approx(1 / 62)
    assert by_page[30]["bm25_rank"] is None
    assert by_page[30]["dense_rank"] == 2

    # Page 1 beats Page 25 because 1/61 + 1/63 > 1/61 + 1/85.
    assert [item["page"] for item in fused[:2]] == [1, 25]


def test_rrf_tie_breaking_and_metadata_preservation():
    bm25 = [
        {"source": "doc-b", "page": 2, "route": "text", "body": "b2", "score": -10.0},
        {"source": "doc-a", "page": 5, "route": "image", "body": "a5", "score": -9.0},
    ]
    dense = [
        {"source": "doc-a", "page": 5, "route": "image", "body": "a5", "score": 0.9},
        {"source": "doc-b", "page": 2, "route": "text", "body": "b2", "score": 0.8},
    ]
    fused = e7.reciprocal_rank_fusion(bm25, dense, k=60, top_k=5)
    # Both pages score 1/61 + 1/62 -> tie breaks by (source, page) ascending.
    assert [item["page_id"] for item in fused] == ["doc-a::p5", "doc-b::p2"]
    assert fused[0]["rrf_score"] == pytest.approx(fused[1]["rrf_score"])

    selected = e7.selected_evidence_from_candidates(fused, limit=3)
    assert selected == [
        {"id": "E1", "source": "doc-a", "page": 5, "page_id": "doc-a::p5", "route": "image"},
        {"id": "E2", "source": "doc-b", "page": 2, "page_id": "doc-b::p2", "route": "text"},
    ]

    meta = e7.retrieval_strategy_metadata()
    assert meta["fixed_page_text_only"] is True
    assert meta["prepend_issuer_to_dense"] is False
    assert meta["reranker"] is None
    assert meta["dense_bge_m3"]["experiment_scope"] == "story2_integration_experiment"
    assert meta["hybrid_rrf"]["experiment_scope"] == "story2_integration_experiment"
    assert meta["hybrid_rrf"]["pre_fusion_cutoff"] is None


def test_vector_normalization_zero_norm_dimension_mismatch_and_non_finite():
    pages = [
        {"source": "doc-a", "page": 1, "page_id": "doc-a::p1", "route": "text", "body": "a"},
        {"source": "doc-a", "page": 2, "page_id": "doc-a::p2", "route": "text", "body": "b"},
        {"source": "doc-a", "page": 3, "page_id": "doc-a::p3", "route": "text", "body": "c"},
    ]
    segments = [
        e7.PageSegment(i, p["source"], p["page"], p["page_id"], 0, p["body"])
        for i, p in enumerate(pages)
    ]
    # Non-unit vectors: [6, 8] has same direction as [3, 4] (cos=1.0);
    # [4, 3] vs [3, 4] has cos = 24/25 = 0.96; [0, 0] has zero norm (cos=0.0).
    index = e7.DensePageIndex(
        pages=pages,
        segments=segments,
        segment_vectors=[[6.0, 8.0], [4.0, 3.0], [0.0, 0.0]],
    )
    ranked = index.rank_from_query_vector([30.0, 40.0])
    assert [item["page_id"] for item in ranked] == ["doc-a::p1", "doc-a::p2", "doc-a::p3"]
    assert ranked[0]["score"] == pytest.approx(1.0)
    assert ranked[1]["score"] == pytest.approx(24.0 / 25.0)
    assert ranked[2]["score"] == pytest.approx(0.0)

    # Zero-norm query produces 0.0 across all pages without division errors.
    zero_ranked = index.rank_from_query_vector([0.0, 0.0])
    assert all(item["score"] == pytest.approx(0.0) for item in zero_ranked)

    # Dimension mismatch fails clearly.
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.rank_from_query_vector([1.0, 0.0, 0.0])

    # Non-finite values (NaN, +Inf, -Inf) are rejected in both doc and query vectors.
    for bad_value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            e7.DensePageIndex(
                pages=pages[:1],
                segments=segments[:1],
                segment_vectors=[[bad_value, 1.0]],
            )
        with pytest.raises(ValueError, match="non-finite"):
            index.rank_from_query_vector([bad_value, 1.0])


@pytest.mark.parametrize("cleanup_error", [OSError("unload failed"), ValueError("bad json")])
def test_embed_texts_cleanup_failure_does_not_mask_original_exception(
    monkeypatch, cleanup_error
):
    calls: list[dict] = []

    def fake_post(url, payload, timeout=300):
        calls.append(payload)
        if payload["input"] == "":
            raise cleanup_error
        if len(calls) == 2:
            raise RuntimeError("original batch 2 failure")
        return {"embeddings": [[1.0, 0.0] for _ in payload["input"]]}

    monkeypatch.setattr(e7, "post_json", fake_post)
    with pytest.raises(RuntimeError, match="original batch 2 failure"):
        e7.embed_texts(["a", "b", "c", "d"], batch_size=2, unload_after=True)
    # Unload was attempted once after the failure.
    assert calls[-1] == {"model": "bge-m3", "input": "", "keep_alive": 0}


def test_embed_texts_rejects_non_finite_ollama_vector_and_unloads(monkeypatch):
    calls: list[dict] = []

    def fake_post(url, payload, timeout=300):
        calls.append(payload)
        if payload["input"] == "":
            return {"embeddings": []}
        return {"embeddings": [[float("nan"), 1.0]]}

    monkeypatch.setattr(e7, "post_json", fake_post)
    with pytest.raises(ValueError, match="non-finite"):
        e7.embed_texts(["sample"], batch_size=2, unload_after=True)
    assert calls[-1] == {"model": "bge-m3", "input": "", "keep_alive": 0}


def test_bm25_named_statement_heading_promotion_parity():
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "source UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, "
        "tokenize='porter unicode61')"
    )
    rows = [
        ("report", 2, "text", "Table of Contents\nStatement I - Cash flows ..... 18", "Cambodia"),
        ("report", 9, "text", "Notes\nStatement I:\nCash at end of year", "Cambodia"),
        ("other", 1, "image", "Statement I - Cash at end of year", "Another issuer"),
        ("report", 19, "image", "Statement II - Cash at end of year", "Cambodia"),
        ("report", 18, "image", "Statement I - Statement of cash flows\nT END OF YEAR", "Cambodia"),
    ]
    db.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", rows)
    question = "In Statement I, what is Cambodia's cash at end of year?"

    baseline = page_retrieval.rank(db, question, top_k=5)
    e7_bm25 = e7.rank_bm25_all(db, question, total_pages=len(rows))
    db.close()

    assert [(p["source"], p["page"]) for p in e7_bm25[:5]] == [
        (p["source"], p["page"]) for p in baseline
    ]
    assert e7_bm25[0]["page_id"] == "report::p18"
    assert e7_bm25[0]["rank_reason"] == "named_statement_heading"
    assert e7_bm25[0]["bm25_rank"] == 1


def test_rrf_with_empty_bm25_or_empty_dense_ranking():
    dense = [
        {"source": "doc-a", "page": 4, "route": "text", "body": "a4", "score": 0.91},
        {"source": "doc-b", "page": 1, "route": "image", "body": "b1", "score": 0.85},
    ]
    fused_no_bm25 = e7.reciprocal_rank_fusion([], dense, k=60, top_k=5)
    assert [item["page_id"] for item in fused_no_bm25] == ["doc-a::p4", "doc-b::p1"]
    assert fused_no_bm25[0]["bm25_rank"] is None
    assert fused_no_bm25[0]["dense_rank"] == 1
    assert fused_no_bm25[0]["rrf_score"] == pytest.approx(1.0 / 61.0)
    assert fused_no_bm25[1]["rrf_score"] == pytest.approx(1.0 / 62.0)

    bm25 = [
        {"source": "doc-c", "page": 2, "route": "text", "body": "c2", "score": -12.0},
    ]
    fused_no_dense = e7.reciprocal_rank_fusion(bm25, [], k=60, top_k=5)
    assert [item["page_id"] for item in fused_no_dense] == ["doc-c::p2"]
    assert fused_no_dense[0]["bm25_rank"] == 1
    assert fused_no_dense[0]["dense_rank"] is None
    assert fused_no_dense[0]["rrf_score"] == pytest.approx(1.0 / 61.0)
