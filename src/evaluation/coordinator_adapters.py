"""Injectable E1-E7 stage adapters for the Phase 5.4 experiment coordinator.

Wraps existing modules in ``src.retrieval``, ``src.finance``, and ``src.vision``
without mutating their behavior or altering legacy E0 code paths.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable
from decimal import ROUND_HALF_UP
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.config import OCR_SHA256
from src.core.experiment_config import ExperimentConfig
from src.evaluation.coordinator_types import (
    CalculationProposal,
    CalculationResult,
    CropRecord,
    EvidenceSet,
    Observation,
    PageEvidence,
    RankedPage,
    ReaderResult,
    SelectedEvidencePage,
)
from src.finance.calculator import SUPPORTED_OPERATIONS, FinancialOperand, calculate
from src.finance.docling_compare import (
    DEFAULT_TESSERACT_CMD,
    DOCLING_OCR_ENGINE,
    DOCLING_OCR_LANG,
    DOCLING_OCR_MODE,
    DOCLING_OCR_SCALE,
    build_docling_converter,
    build_docling_tesseract_ocr_converter,
    extract_docling_page,
    extract_docling_tesseract_ocr_page,
    resolve_docling_artifacts_identity,
)
from src.finance.types import (
    EvidenceRef,
    extract_currencies,
    extract_numeric_mentions,
    extract_periods,
    extract_scales,
    normalize_currency,
    normalize_period,
    normalize_scale,
    parse_signed_decimal,
)
from src.finance.validator import validate_financial_answer
from src.retrieval.bge_m3_retrieval import (
    BGE_M3_MODEL,
    DEFAULT_BATCH_SIZE,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_WINDOW_WORDS,
    RRF_K,
    DensePageIndex,
    PageSegment,
    canonical_page_id,
    embed_texts,
    rank_bm25_all,
    reciprocal_rank_fusion,
    split_page_text,
    unload_embed_model,
    verify_bge_m3_model,
)
from src.retrieval.claim_verifier import VERIFIER_MODEL, VERIFIER_NUM_CTX, verify_response
from src.retrieval.page_retrieval import (
    ask_image_pages,
    ask_text_pages,
    index_pdfs,
    post_chat,
    validate_page_total,
)
from src.vision.cropper import SOURCE_DPI, VISION_NUM_CTX, ask_cropped_image_pages
from src.vision.router import TEXT_MODEL, TEXT_NUM_CTX, route_and_answer

E2_PROPOSAL_MODEL = TEXT_MODEL
E2_PROPOSAL_NUM_CTX = TEXT_NUM_CTX
E2_PROPOSAL_FORMAT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_calculation": {"type": "boolean"},
        "operation": {
            "type": ["string", "null"],
            "enum": [*sorted(SUPPORTED_OPERATIONS), None],
        },
        "operands": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "role": {"type": "string"},
                    "name": {"type": "string"},
                    "raw_value": {"type": "string"},
                    "currency": {"type": ["string", "null"]},
                    "scale": {"type": ["string", "null"]},
                    "period": {"type": ["string", "null"]},
                    "evidence_id": {"type": "string"},
                    "quoted_span": {"type": "string"},
                },
                "required": [
                    "role",
                    "name",
                    "raw_value",
                    "currency",
                    "scale",
                    "period",
                    "evidence_id",
                    "quoted_span",
                ],
            },
        },
    },
    "required": ["is_calculation", "operation", "operands"],
}

DOCLING_EMPTY_MARKERS = frozenset({"", "<!-- image -->"})


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _create_fts5_table(database: sqlite3.Connection) -> None:
    database.execute(
        "CREATE VIRTUAL TABLE pages USING fts5("
        "source UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, "
        "tokenize='porter unicode61')"
    )


# ---------------------------------------------------------------------------
# Stage 1: Extraction & Indexing Adapters
# ---------------------------------------------------------------------------


def extract_pages_baseline(
    database: sqlite3.Connection,
    manifest: dict[str, Any],
    input_dir: Path,
) -> tuple[list[PageEvidence], list[dict[str, Any]]]:
    """Run unchanged PyMuPDF/Tesseract indexing and wrap rows as PageEvidence."""
    index_stats = index_pdfs(database, manifest["documents"], input_dir)
    validate_page_total(manifest, index_stats)
    pymupdf_version = version("PyMuPDF")
    pdf_hashes = {doc["id"]: doc["sha256"] for doc in manifest["documents"]}

    rows = database.execute(
        "SELECT source, page, route, body FROM pages ORDER BY source, page"
    ).fetchall()
    pages = [
        PageEvidence(
            canonical_page_id=canonical_page_id(source, page),
            source=source,
            page=page,
            extraction_method="pymupdf_tesseract",
            extraction_version=pymupdf_version,
            route_hint=route,
            body=body,
            body_sha256=_sha256_text(body),
            pdf_sha256=pdf_hashes[source],
            usable_text=bool(body.strip()),
            extraction_limitation=None if body.strip() else "blank_extracted_page",
        )
        for source, page, route, body in rows
    ]
    return pages, index_stats


def _is_usable_docling_text(text: str) -> bool:
    stripped = text.strip()
    if stripped in DOCLING_EMPTY_MARKERS:
        return False
    without_markers = stripped.replace("<!-- image -->", "").strip()
    return bool(without_markers)


def extract_pages_docling(
    documents: list[dict[str, Any]],
    input_dir: Path,
    *,
    cache_dir: Path,
    artifacts_path: Path | None = None,
    converter_factory: Callable[[Path | None], tuple[Any, str]] = build_docling_converter,
    page_extractor: Callable[..., dict[str, Any]] = extract_docling_page,
) -> tuple[list[PageEvidence], dict[str, Any]]:
    """E3 Option A: Native Docling (do_ocr=False) cached once per configuration.

    Fails preflight explicitly if Docling or required artifacts are unavailable.
    Never silently reverts to PyMuPDF/Tesseract; scanned pages producing empty
    or ``<!-- image -->`` output are recorded with ``usable_text=False``.
    """
    import pymupdf

    converter, docling_version = converter_factory(artifacts_path)
    cache_dir.mkdir(parents=True, exist_ok=True)

    pages: list[PageEvidence] = []
    cache_hits = 0
    cache_misses = 0
    unusable_pages: list[str] = []

    for doc in documents:
        pdf_path = input_dir / doc["file"]
        pdf_sha = doc["sha256"]
        with pymupdf.open(pdf_path) as pdf:
            page_count = len(pdf)

        cache_key = hashlib.sha256(
            f"{pdf_sha}|docling={docling_version}|do_ocr=False|mode=accurate".encode("utf-8")
        ).hexdigest()
        cache_file = cache_dir / f"{doc['id']}-{cache_key[:16]}.json"

        cached_by_page: dict[int, dict[str, Any]] = {}
        if cache_file.is_file():
            raw_cache = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                raw_cache.get("pdf_sha256") == pdf_sha
                and raw_cache.get("docling_version") == docling_version
                and raw_cache.get("do_ocr", False) is False
            ):
                cached_by_page = {int(k): v for k, v in raw_cache.get("pages", {}).items()}

        updated_cache: dict[str, dict[str, Any]] = {}
        dirty = False
        for page_num in range(1, page_count + 1):
            if page_num in cached_by_page:
                entry = cached_by_page[page_num]
                text = str(entry["text"])
                cache_hits += 1
            else:
                extracted = page_extractor(
                    pdf_path,
                    page_num,
                    artifacts_path=artifacts_path,
                    converter=converter,
                    docling_version=docling_version,
                )
                text = str(extracted["text"])
                entry = {
                    "text": text,
                    "sha256": extracted["sha256"],
                    "seconds": extracted["seconds"],
                }
                cache_misses += 1
                dirty = True
            updated_cache[str(page_num)] = entry

            usable = _is_usable_docling_text(text)
            limitation = None if usable else "docling_no_ocr_unusable_scanned_page"
            page_id = canonical_page_id(doc["id"], page_num)
            if not usable:
                unusable_pages.append(page_id)

            pages.append(
                PageEvidence(
                    canonical_page_id=page_id,
                    source=doc["id"],
                    page=page_num,
                    extraction_method="docling_tableformer_accurate",
                    extraction_version=docling_version,
                    route_hint="text" if usable else "image",
                    body=text,
                    body_sha256=_sha256_text(text),
                    pdf_sha256=pdf_sha,
                    usable_text=usable,
                    extraction_limitation=limitation,
                )
            )

        if dirty or not cache_file.is_file():
            cache_file.write_text(
                json.dumps(
                    {
                        "source": doc["id"],
                        "pdf_sha256": pdf_sha,
                        "docling_version": docling_version,
                        "do_ocr": False,
                        "tableformer_mode": "accurate",
                        "pages": updated_cache,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    meta = {
        "extractor": "docling_tableformer_accurate",
        "docling_version": docling_version,
        "do_ocr": False,
        "tableformer_mode": "accurate",
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "unusable_scanned_pages": unusable_pages,
    }
    return pages, meta


def extract_pages_docling_tesseract_ocr(
    documents: list[dict[str, Any]],
    input_dir: Path,
    *,
    cache_dir: Path,
    artifacts_path: Path | None = None,
    tessdata: Path | None = None,
    expected_ocr_sha256: str | None = OCR_SHA256,
    tesseract_cmd: str = DEFAULT_TESSERACT_CMD,
    converter_factory: Callable[..., tuple[Any, str, dict[str, Any]]] = build_docling_tesseract_ocr_converter,
    page_extractor: Callable[..., dict[str, Any]] = extract_docling_tesseract_ocr_page,
    preflight_bundle: tuple[Any, str, dict[str, Any]] | None = None,
) -> tuple[list[PageEvidence], dict[str, Any]]:
    """E3b: Docling TableFormer ACCURATE with Tesseract CLI OCR cached per configuration."""
    import pymupdf

    if preflight_bundle is not None:
        converter, docling_version, ocr_info = preflight_bundle
    else:
        converter, docling_version, ocr_info = converter_factory(
            artifacts_path,
            tessdata=tessdata,
            input_dir=input_dir,
            expected_ocr_sha256=expected_ocr_sha256,
            tesseract_cmd=tesseract_cmd,
        )
    cache_dir.mkdir(parents=True, exist_ok=True)

    pages: list[PageEvidence] = []
    cache_hits = 0
    cache_misses = 0
    unusable_pages: list[str] = []
    ocr_invoked_pages: list[str] = []
    total_numeric_tokens = 0
    usable_pages = 0

    ocr_settings_record = {
        "engine": ocr_info.get("engine", DOCLING_OCR_ENGINE),
        "tesseract_version": ocr_info.get("tesseract_version"),
        "lang": list(ocr_info.get("lang", DOCLING_OCR_LANG)),
        "mode": ocr_info.get("mode", DOCLING_OCR_MODE),
        "scale": ocr_info.get("scale", DOCLING_OCR_SCALE),
        "dpi": ocr_info.get("dpi", int(round(72 * DOCLING_OCR_SCALE))),
        "traineddata_sha256": ocr_info.get("traineddata_sha256"),
    }
    raw_artifacts_identity = ocr_info.get("docling_artifacts")
    if isinstance(raw_artifacts_identity, dict) and raw_artifacts_identity.get("sha256"):
        artifacts_identity = dict(raw_artifacts_identity)
    elif artifacts_path is not None:
        artifacts_identity = resolve_docling_artifacts_identity(artifacts_path)
    elif ocr_info.get("docling_artifacts_sha256"):
        artifacts_identity = {
            "source": "converter_reported",
            "artifacts_path": None,
            "fingerprint_kind": "converter_reported",
            "sha256": str(ocr_info["docling_artifacts_sha256"]),
            "file_count": None,
            "total_bytes": None,
        }
    else:
        artifacts_identity = resolve_docling_artifacts_identity(None)

    for doc in documents:
        pdf_path = input_dir / doc["file"]
        pdf_sha = doc["sha256"]
        with pymupdf.open(pdf_path) as pdf:
            page_count = len(pdf)

        cache_provenance = {
            "extractor": "docling_tableformer_accurate_tesseract_ocr",
            "pdf_sha256": pdf_sha,
            "docling_version": docling_version,
            "docling_artifacts_sha256": artifacts_identity["sha256"],
            "docling_artifacts_fingerprint_kind": artifacts_identity["fingerprint_kind"],
            "do_ocr": True,
            "tableformer_mode": "accurate",
            "device": "cpu",
            **ocr_settings_record,
        }
        cache_key = _sha256_text(
            json.dumps(cache_provenance, sort_keys=True, separators=(",", ":"))
        )
        cache_file = cache_dir / f"{doc['id']}-ocr-{cache_key[:16]}.json"

        cached_by_page: dict[int, dict[str, Any]] = {}
        if cache_file.is_file():
            raw_cache = json.loads(cache_file.read_text(encoding="utf-8"))
            if raw_cache.get("cache_provenance") == cache_provenance:
                cached_by_page = {int(k): v for k, v in raw_cache.get("pages", {}).items()}

        updated_cache: dict[str, dict[str, Any]] = {}
        dirty = False
        for page_num in range(1, page_count + 1):
            if page_num in cached_by_page:
                entry = cached_by_page[page_num]
                text = str(entry["text"])
                ocr_invoked = bool(entry.get("ocr_invoked", False))
                numeric_tokens = int(entry.get("numeric_token_count", 0))
                cache_hits += 1
            else:
                extracted = page_extractor(
                    pdf_path,
                    page_num,
                    artifacts_path=artifacts_path,
                    tessdata=tessdata,
                    input_dir=input_dir,
                    expected_ocr_sha256=expected_ocr_sha256,
                    tesseract_cmd=tesseract_cmd,
                    converter=converter,
                    docling_version=docling_version,
                    ocr_info=ocr_info,
                )
                text = str(extracted["text"])
                ocr_invoked = bool(extracted.get("ocr_invoked", False))
                numeric_tokens = int(extracted.get("numeric_token_count", 0))
                entry = {
                    "text": text,
                    "sha256": extracted["sha256"],
                    "seconds": extracted["seconds"],
                    "ocr_invoked": ocr_invoked,
                    "ocr_cell_count": int(extracted.get("ocr_cell_count", 0)),
                    "total_cell_count": int(extracted.get("total_cell_count", 0)),
                    "ocr_score": extracted.get("ocr_score"),
                    "numeric_token_count": numeric_tokens,
                }
                cache_misses += 1
                dirty = True
            updated_cache[str(page_num)] = entry
            total_numeric_tokens += numeric_tokens

            usable = _is_usable_docling_text(text)
            limitation = None if usable else "docling_tesseract_ocr_empty_page"
            page_id = canonical_page_id(doc["id"], page_num)
            if usable:
                usable_pages += 1
            else:
                unusable_pages.append(page_id)
            if ocr_invoked:
                ocr_invoked_pages.append(page_id)

            pages.append(
                PageEvidence(
                    canonical_page_id=page_id,
                    source=doc["id"],
                    page=page_num,
                    extraction_method="docling_tableformer_accurate_tesseract_ocr",
                    extraction_version=docling_version,
                    route_hint="image" if (ocr_invoked or not usable) else "text",
                    body=text,
                    body_sha256=_sha256_text(text),
                    pdf_sha256=pdf_sha,
                    usable_text=usable,
                    extraction_limitation=limitation,
                )
            )

        if dirty or not cache_file.is_file():
            cache_file.write_text(
                json.dumps(
                    {
                        "source": doc["id"],
                        "pdf_sha256": pdf_sha,
                        "docling_version": docling_version,
                        "docling_artifacts": artifacts_identity,
                        "docling_artifacts_sha256": artifacts_identity["sha256"],
                        "do_ocr": True,
                        "tableformer_mode": "accurate",
                        "device": "cpu",
                        "ocr_settings": ocr_settings_record,
                        "cache_provenance": cache_provenance,
                        "pages": updated_cache,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    meta = {
        "extractor": "docling_tableformer_accurate_tesseract_ocr",
        "docling_version": docling_version,
        "docling_artifacts": artifacts_identity,
        "docling_artifacts_sha256": artifacts_identity["sha256"],
        "do_ocr": True,
        "tableformer_mode": "accurate",
        "device": "cpu",
        "ocr_engine": ocr_settings_record["engine"],
        "tesseract_version": ocr_settings_record["tesseract_version"],
        "ocr_lang": ocr_settings_record["lang"],
        "ocr_mode": ocr_settings_record["mode"],
        "ocr_scale": ocr_settings_record["scale"],
        "ocr_dpi": ocr_settings_record["dpi"],
        "ocr_traineddata_sha256": ocr_settings_record["traineddata_sha256"],
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "total_pages": len(pages),
        "usable_pages": usable_pages,
        "empty_or_placeholder_pages": unusable_pages,
        "unusable_scanned_pages": unusable_pages,
        "ocr_invoked_pages": ocr_invoked_pages,
        "ocr_invoked_page_count": len(ocr_invoked_pages),
        "total_numeric_tokens": total_numeric_tokens,
    }
    return pages, meta


def populate_fts5_from_pages(
    database: sqlite3.Connection,
    pages: list[PageEvidence],
    issuers_by_source: dict[str, str],
) -> list[dict[str, Any]]:
    """Populate in-memory SQLite FTS5 from extracted PageEvidence (used for E3)."""
    _create_fts5_table(database)
    counts_by_source: dict[str, dict[str, int]] = {}
    for page in pages:
        counts = counts_by_source.setdefault(page.source, {"text": 0, "image": 0, "blank": 0})
        if not page.body.strip():
            counts["blank"] += 1
            continue
        database.execute(
            "INSERT INTO pages VALUES (?, ?, ?, ?, ?)",
            (
                page.source,
                page.page,
                page.route_hint,
                page.body,
                issuers_by_source.get(page.source, ""),
            ),
        )
        counts[page.route_hint if page.route_hint in counts else "text"] += 1

    return [
        {"source": source, "pages": counts, "index_seconds": 0.0}
        for source, counts in counts_by_source.items()
    ]


# ---------------------------------------------------------------------------
# Stage 2 & Stage 3: Retrieval and Evidence Selection Adapters
# ---------------------------------------------------------------------------


def build_dense_retriever(
    pages: list[PageEvidence],
    questions: list[dict[str, Any]],
    *,
    bge_m3_verifier: Callable[[], dict[str, Any]] = verify_bge_m3_model,
    bge_m3_embedder: Callable[..., list[list[float]]] | None = None,
    bge_m3_unloader: Callable[[], None] = unload_embed_model,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Pre-compute dense BGE-M3 rankings for all queries and unload bge-m3 before QA."""
    model_info = bge_m3_verifier()
    raw_pages = [
        {
            "source": p.source,
            "page": p.page,
            "page_id": p.canonical_page_id,
            "route": p.route_hint,
            "body": p.body,
        }
        for p in pages
    ]

    def _embed(texts: list[str], *, unload_after: bool = False) -> list[list[float]]:
        if bge_m3_embedder is not None:
            return bge_m3_embedder(texts, unload_after=unload_after)
        return embed_texts(
            texts,
            model=BGE_M3_MODEL,
            batch_size=DEFAULT_BATCH_SIZE,
            unload_after=unload_after,
        )

    dense_by_case: dict[str, list[dict[str, Any]]] = {}
    t0 = perf_counter()
    try:
        segments: list[PageSegment] = []
        for page_index, page in enumerate(raw_pages):
            windows = split_page_text(
                page["body"],
                max_words=DEFAULT_WINDOW_WORDS,
                overlap_words=DEFAULT_OVERLAP_WORDS,
            )
            for segment_index, window_text in enumerate(windows):
                segments.append(
                    PageSegment(
                        page_index=page_index,
                        source=page["source"],
                        page=page["page"],
                        page_id=page["page_id"],
                        segment_index=segment_index,
                        text=window_text,
                    )
                )
        segment_vectors = _embed([s.text for s in segments], unload_after=False) if segments else []
        dense_index = DensePageIndex(
            pages=raw_pages,
            segments=segments,
            segment_vectors=segment_vectors,
            window_words=DEFAULT_WINDOW_WORDS,
            overlap_words=DEFAULT_OVERLAP_WORDS,
            model=BGE_M3_MODEL,
            model_info=model_info,
            embed_seconds=round(perf_counter() - t0, 6),
        )
        query_texts = [q["question"] for q in questions]
        query_vectors = _embed(query_texts, unload_after=False) if query_texts else []
        for q, q_vec in zip(questions, query_vectors, strict=True):
            dense_by_case[q["id"]] = dense_index.rank_from_query_vector(q_vec, top_k=None)
    finally:
        bge_m3_unloader()

    return dense_by_case, {
        "model_info": model_info,
        "dense_index_and_query_seconds": round(perf_counter() - t0, 6),
        "unloaded_before_reader": True,
    }


def retrieve_top_k(
    strategy: str,
    database: sqlite3.Connection,
    case_id: str,
    question: str,
    total_pages: int,
    *,
    dense_by_case: dict[str, list[dict[str, Any]]] | None = None,
    top_k: int = 5,
) -> list[RankedPage]:
    """Retrieve up to top_k ordered RankedPage entries with zero duplicate pages."""
    t0 = perf_counter()
    if strategy == "bm25":
        raw = rank_bm25_all(database, question, total_pages=total_pages)[:top_k]
    elif strategy == "dense_bge_m3":
        if dense_by_case is None or case_id not in dense_by_case:
            raise RuntimeError(f"Dense rankings unavailable for case {case_id!r}.")
        raw = dense_by_case[case_id][:top_k]
    elif strategy == "hybrid_rrf":
        if dense_by_case is None or case_id not in dense_by_case:
            raise RuntimeError(f"Dense rankings unavailable for hybrid_rrf on case {case_id!r}.")
        bm25_all = rank_bm25_all(database, question, total_pages=total_pages)
        raw = reciprocal_rank_fusion(bm25_all, dense_by_case[case_id], k=RRF_K, top_k=top_k)
    else:
        raise ValueError(f"Unsupported retrieval strategy: {strategy!r}")

    elapsed = round(perf_counter() - t0, 6)
    seen: set[tuple[str, int]] = set()
    ranked: list[RankedPage] = []
    for item in raw:
        key = (item["source"], int(item["page"]))
        if key in seen:
            continue
        seen.add(key)
        extra = {
            k: item[k]
            for k in ("bm25_rank", "bm25_score", "dense_rank", "dense_score", "rrf_rank", "rrf_score")
            if k in item
        }
        ranked.append(
            RankedPage(
                canonical_page_id=canonical_page_id(item["source"], int(item["page"])),
                source=item["source"],
                page=int(item["page"]),
                rank=len(ranked) + 1,
                strategy=strategy,
                score=float(item["score"]),
                retrieval_seconds=elapsed,
                extra=extra,
            )
        )
    return ranked


def select_evidence(
    ranked_pages: list[RankedPage],
    pages_by_id: dict[str, PageEvidence],
    *,
    limit: int = 3,
) -> EvidenceSet:
    """Select the first ``limit`` ranked pages and assign fixed request-local E1..En IDs."""
    selected: list[SelectedEvidencePage] = []
    for index, ranked in enumerate(ranked_pages[:limit], start=1):
        page = pages_by_id[ranked.canonical_page_id]
        selected.append(SelectedEvidencePage(evidence_id=f"E{index}", page=page))
    return EvidenceSet(pages=tuple(selected))


# ---------------------------------------------------------------------------
# Stage 4: Reader & Vision/Routing Adapters
# ---------------------------------------------------------------------------


def _normalize_crops(
    raw_record: dict[str, Any],
    evidence_set: EvidenceSet,
    *,
    default_mode: str,
    default_fallback_reason: str | None,
) -> list[CropRecord]:
    raw_meta = raw_record.get("crop_metadata")
    if isinstance(raw_meta, list) and raw_meta:
        return [
            CropRecord(
                canonical_page_id=canonical_page_id(item["source"], int(item["page"])),
                evidence_id=str(item["evidence_id"]),
                source=str(item["source"]),
                page=int(item["page"]),
                page_size_pts=item.get("page_size_pts"),
                page_rotation=item.get("page_rotation"),
                coordinate_space="visual_page_pts",
                crop_rect_pts=item.get("crop_rect_pts"),
                dpi=int(item.get("image_dpi", SOURCE_DPI)),
                mode=str(item.get("mode", default_mode)),
                image_sha256=item.get("image_sha256"),
                fallback_reason=item.get("fallback_reason"),
            )
            for item in raw_meta
        ]

    hashes = raw_record.get("evidence_sha256") or {}
    return [
        CropRecord(
            canonical_page_id=item.page.canonical_page_id,
            evidence_id=item.evidence_id,
            source=item.page.source,
            page=item.page.page,
            page_size_pts=None,
            page_rotation=None,
            coordinate_space="visual_page_pts",
            crop_rect_pts=None,
            dpi=int(raw_record.get("image_dpi", SOURCE_DPI)),
            mode=default_mode,
            image_sha256=hashes.get(item.evidence_id),
            fallback_reason=default_fallback_reason,
        )
        for item in evidence_set.pages
    ]


def _resolve_validated_evidence_ids(
    raw: dict[str, Any],
    evidence_set: EvidenceSet,
) -> list[str]:
    """Recover request-local evidence IDs (E1..E3) from reader output.

    Live readers (``ask_text_pages``, ``ask_image_pages``, ``ask_cropped_image_pages``,
    ``route_and_answer``) return validated metadata ``citations`` via
    ``verified_page_set()`` without an ``evidence_ids`` key. Preserve explicit
    ``evidence_ids`` when supplied; otherwise map each validated citation back to
    its request-local ``EvidenceSet`` ID in citation order.
    """
    explicit = raw.get("evidence_ids")
    if isinstance(explicit, list) and explicit:
        return list(dict.fromkeys(str(item) for item in explicit))

    valid_ids = {item.evidence_id for item in evidence_set.pages}
    id_by_source_page = {
        (item.page.source, item.page.page): item.evidence_id
        for item in evidence_set.pages
    }
    resolved: list[str] = []
    for citation in raw.get("citations") or []:
        if not isinstance(citation, dict):
            continue
        cid = citation.get("evidence_id")
        if isinstance(cid, str) and cid in valid_ids:
            resolved.append(cid)
            continue
        key = (citation.get("source"), citation.get("page"))
        if key in id_by_source_page:
            resolved.append(id_by_source_page[key])
    return list(dict.fromkeys(resolved))


def read_evidence(
    config: ExperimentConfig,
    question: str,
    evidence_set: EvidenceSet,
    documents: dict[str, Path],
    *,
    text_reader: Callable[..., dict[str, Any]] = ask_text_pages,
    image_reader: Callable[..., dict[str, Any]] = ask_image_pages,
    crop_reader: Callable[..., dict[str, Any]] = ask_cropped_image_pages,
    router: Callable[..., dict[str, Any]] = route_and_answer,
) -> ReaderResult:
    """Invoke the configured reader/router and normalize into ReaderResult."""
    candidates = evidence_set.to_legacy_candidates()
    t0 = perf_counter()

    if not candidates:
        return ReaderResult(
            execution_status="ok",
            answer_status="NOT_COVERED",
            answer="NOT_COVERED",
            model=None,
            request_options={},
            prompt=None,
            prompt_sha256=None,
            raw_response=None,
            evidence_ids=[],
            citations=[],
            routing_trace=None,
            crops=[],
            e4_exercised=False,
            attempts=[],
            error=None,
            seconds=round(perf_counter() - t0, 6),
        )

    crops: list[CropRecord] = []
    e4_exercised = False
    routing_trace: dict[str, Any] | None = None
    attempts: list[dict[str, Any]] = []

    if config.e5 == "selective_text_first":
        use_crops = config.e4 == "crop_replacement"
        raw = router(
            question,
            candidates,
            documents,
            use_crops=use_crops,
            image_num_ctx=VISION_NUM_CTX,
            dpi=SOURCE_DPI,
        )
        routing_trace = raw.get("routing_decision")
        if raw.get("text_attempt") is not None:
            attempts.append({"stage": "text_attempt", **raw["text_attempt"]})
        final_route = (routing_trace or {}).get("final_route")
        final_strategy = (routing_trace or {}).get("final_vision_strategy")
        if final_route == "vision":
            e4_exercised = bool(use_crops and final_strategy == "auto_crop")
            crops = _normalize_crops(
                raw,
                evidence_set,
                default_mode="auto_crop" if e4_exercised else "full_page",
                default_fallback_reason=None if e4_exercised else final_strategy,
            )
    elif config.reader == "text":
        raw = text_reader(question, candidates)
    elif config.reader == "image" and config.e4 == "crop_replacement":
        raw = crop_reader(
            question, candidates, documents, num_ctx=VISION_NUM_CTX, dpi=SOURCE_DPI
        )
        e4_exercised = True
        crops = _normalize_crops(
            raw, evidence_set, default_mode="auto_crop", default_fallback_reason=None
        )
    elif config.reader == "image":
        raw = image_reader(question, candidates, documents, num_ctx=VISION_NUM_CTX)
        crops = _normalize_crops(
            raw, evidence_set, default_mode="full_page", default_fallback_reason="e4_disabled"
        )
    else:
        raise ValueError(f"Unsupported reader/routing configuration: {config.to_dict()}")

    elapsed = round(perf_counter() - t0, 6)
    raw_status = raw.get("status")
    is_blocked = raw_status == "blocked"
    prompt = raw.get("prompt")

    return ReaderResult(
        execution_status="blocked" if is_blocked else "ok",
        answer_status=None if is_blocked else raw_status,
        answer=None if is_blocked else raw.get("answer"),
        model=raw.get("model"),
        request_options=dict(raw.get("request_options") or {}),
        prompt=prompt,
        prompt_sha256=_sha256_text(prompt) if isinstance(prompt, str) else None,
        raw_response=raw.get("raw_response"),
        evidence_ids=[] if is_blocked else _resolve_validated_evidence_ids(raw, evidence_set),
        citations=list(raw.get("citations") or []),
        routing_trace=routing_trace,
        crops=crops,
        e4_exercised=e4_exercised,
        attempts=attempts,
        error=raw.get("error"),
        seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Stage 5: E2 Automatic Calculation Adapter
# ---------------------------------------------------------------------------


def _build_e2_proposal_prompt(question: str, evidence_set: EvidenceSet) -> str:
    blocks = [
        f"[{item.evidence_id}] ({item.page.source} p.{item.page.page})\n{item.page.body}"
        for item in evidence_set.pages
    ]
    return (
        "Determine if the question requires a deterministic financial calculation "
        "(difference, variance, pct_change, ratio, or sum) using ONLY the supplied text excerpts. "
        "If yes, return is_calculation=true, the operation, and operands with exact verbatim "
        "quoted_span substrings copied directly from the cited evidence_id text. "
        "If not a calculation question, return is_calculation=false, operation=null, operands=[].\n\n"
        f"Question: {question}\n\n"
        + "\n\n".join(blocks)
    )


_EXPLICIT_UNIT_BANNER_RE = re.compile(
    r"\(\s*(?:amounts?\s+)?in\s+(?:[a-z$€£¥.\s]+?)?"
    r"(?:hundreds?|thousands?|millions?|billions?|'000)\s*\)"
    r"|\bamounts?\s+in\s+(?:[a-z$€£¥.\s]+?)?(?:hundreds?|thousands?|millions?|billions?)\b",
    re.IGNORECASE,
)


def _has_non_year_numbers(text: str) -> bool:
    return any(not m["is_year_like"] for m in extract_numeric_mentions(text))


def _is_explicit_unit_banner(text: str) -> bool:
    """True only for explicit statement/table-wide unit banners like '(in USD millions)'."""
    return bool(_EXPLICIT_UNIT_BANNER_RE.search(text))


def _extract_local_operand_context(body: str, span_start: int, span_end: int) -> str:
    """Return ONLY the operand's own row/line and its directly linked headers.

    Never borrows currency, scale, or period labels across blank lines, across
    another Markdown table, or across preceding data rows belonging to a
    different table or paragraph.
    """
    lines = body.splitlines(keepends=True)
    if not lines:
        return ""

    offsets: list[tuple[int, int, str]] = []
    cursor = 0
    for raw in lines:
        end = cursor + len(raw)
        offsets.append((cursor, end, raw.rstrip("\r\n")))
        cursor = end

    target_idx = 0
    for idx, (start, end, _) in enumerate(offsets):
        if start <= span_start < end:
            target_idx = idx
            break

    target_line = offsets[target_idx][2]

    # Case 1: Markdown table row — bind only to own cell, row label, own column header,
    # and contiguous non-pipe, non-numeric title/unit lines immediately above THIS table.
    if "|" in target_line:
        sep_idx: int | None = None
        for idx in range(target_idx - 1, -1, -1):
            stripped = offsets[idx][2].strip()
            if not stripped or "|" not in stripped:
                break
            if set(stripped.replace("|", "").replace(":", "").replace(" ", "")) == {"-"}:
                sep_idx = idx
                break
        if sep_idx is not None and sep_idx - 1 >= 0 and "|" in offsets[sep_idx - 1][2]:
            header_line = offsets[sep_idx - 1][2]
            header_cells = [c.strip() for c in header_line.strip().strip("|").split("|")]
            row_cells = [c.strip() for c in target_line.strip().strip("|").split("|")]

            rel_pos = max(0, span_start - offsets[target_idx][0])
            col_idx = target_line[:rel_pos].count("|") - (1 if target_line.lstrip().startswith("|") else 0)
            col_idx = max(0, min(col_idx, len(row_cells) - 1)) if row_cells else 0

            # Walk upward from immediately above the table header; stop at blank line,
            # any previous Markdown table row ('|'), or any preceding numeric data row.
            title_lines: list[str] = []
            for idx in range(sep_idx - 2, -1, -1):
                line_text = offsets[idx][2]
                if not line_text.strip() or "|" in line_text or _has_non_year_numbers(line_text):
                    break
                title_lines.append(line_text)
            title_lines.reverse()

            parts: list[str] = [*title_lines]
            if col_idx < len(header_cells):
                parts.append(header_cells[col_idx])
            if row_cells:
                parts.append(row_cells[0])
                if col_idx < len(row_cells):
                    parts.append(row_cells[col_idx])
            return "\n".join(p for p in parts if p)

    # Case 2: Plain-text table or paragraph — conservative upward link.
    # - Immediately preceding non-numeric header line(s) are directly linked.
    # - Across intervening numeric rows without table delimiters, ONLY an explicit
    #   statement/table-wide unit banner (e.g. '(in USD millions)') may be linked;
    #   never borrow arbitrary headers or periods across preceding numeric rows.
    header_lines: list[str] = []
    crossed_numeric_row = False
    in_header_band = False
    for idx in range(target_idx - 1, -1, -1):
        line_text = offsets[idx][2]
        if not line_text.strip() or "|" in line_text:
            break
        has_nums = _has_non_year_numbers(line_text)
        if not in_header_band:
            if has_nums:
                crossed_numeric_row = True
                continue
            in_header_band = True
            if not crossed_numeric_row or _is_explicit_unit_banner(line_text):
                header_lines.append(line_text)
        else:
            if has_nums:
                break
            if not crossed_numeric_row or _is_explicit_unit_banner(line_text):
                header_lines.append(line_text)
    header_lines.reverse()
    return "\n".join([*header_lines, target_line])


def _abstain_calculation(
    reason: str,
    proposal: CalculationProposal | None,
    seconds: float,
    *,
    errors: list[dict[str, Any]] | None = None,
) -> CalculationResult:
    return CalculationResult(
        execution_status="ok",
        calculation_status="abstention",
        eligibility_reason=reason,
        proposal=proposal,
        operation=proposal.operation if proposal else None,
        signed_inputs=[],
        scale_conversions=[],
        formula=None,
        substituted_formula=None,
        rounding={"mode": ROUND_HALF_UP, "decimal_places": 2},
        unrounded_result=None,
        result=None,
        result_unit=None,
        formatted_answer=None,
        citations=[],
        errors=errors or [{"code": "CALCULATION_ABSTENTION", "message": reason}],
        seconds=seconds,
    )


def run_e2_calculator(
    question: str,
    evidence_set: EvidenceSet,
    *,
    proposal_caller: Callable[[dict[str, Any]], dict[str, Any]] = post_chat,
) -> CalculationResult:
    """Propose operation/operands via local qwen3:4b @ 8192, ground spans, and compute Decimal."""
    t0 = perf_counter()
    prompt = _build_e2_proposal_prompt(question, evidence_set)
    payload = {
        "model": E2_PROPOSAL_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "format": E2_PROPOSAL_FORMAT,
        "stream": False,
        "keep_alive": 0,
        "options": {"temperature": 0, "num_ctx": E2_PROPOSAL_NUM_CTX},
    }

    try:
        raw_reply = proposal_caller(payload)
        content = raw_reply["message"]["content"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        elapsed = round(perf_counter() - t0, 6)
        return CalculationResult(
            execution_status="blocked",
            calculation_status="blocked",
            eligibility_reason=f"proposal_transport_error:{error}",
            proposal=CalculationProposal(
                is_calculation=None,
                operation=None,
                operands=[],
                raw_proposal=None,
                parse_status="blocked",
                error=str(error),
            ),
            operation=None,
            signed_inputs=[],
            scale_conversions=[],
            formula=None,
            substituted_formula=None,
            rounding={"mode": ROUND_HALF_UP, "decimal_places": 2},
            unrounded_result=None,
            result=None,
            result_unit=None,
            formatted_answer=None,
            citations=[],
            errors=[{"code": "PROPOSAL_BLOCKED", "message": str(error)}],
            seconds=elapsed,
        )

    try:
        parsed = json.loads(content) if isinstance(content, str) else content
        if not isinstance(parsed, dict) or not isinstance(parsed.get("is_calculation"), bool):
            raise ValueError("Proposal must be a JSON object with boolean is_calculation.")
    except (ValueError, TypeError) as error:
        elapsed = round(perf_counter() - t0, 6)
        return _abstain_calculation(
            f"malformed_proposal:{error}",
            CalculationProposal(
                is_calculation=None,
                operation=None,
                operands=[],
                raw_proposal=raw_reply,
                parse_status="malformed",
                error=str(error),
            ),
            elapsed,
        )

    if not parsed["is_calculation"]:
        elapsed = round(perf_counter() - t0, 6)
        return CalculationResult(
            execution_status="ok",
            calculation_status="non_calculation",
            eligibility_reason="classified_non_calculation",
            proposal=CalculationProposal(
                is_calculation=False,
                operation=None,
                operands=[],
                raw_proposal=raw_reply,
                parse_status="parsed",
            ),
            operation=None,
            signed_inputs=[],
            scale_conversions=[],
            formula=None,
            substituted_formula=None,
            rounding={"mode": ROUND_HALF_UP, "decimal_places": 2},
            unrounded_result=None,
            result=None,
            result_unit=None,
            formatted_answer=None,
            citations=[],
            errors=[],
            seconds=elapsed,
        )

    operation = parsed.get("operation")
    raw_operands = parsed.get("operands")
    if not isinstance(operation, str) or operation not in SUPPORTED_OPERATIONS:
        elapsed = round(perf_counter() - t0, 6)
        return _abstain_calculation(
            f"unsupported_operation:{operation!r}",
            CalculationProposal(
                is_calculation=True,
                operation=str(operation),
                operands=[],
                raw_proposal=raw_reply,
                parse_status="parsed",
            ),
            elapsed,
        )
    if not isinstance(raw_operands, list) or not raw_operands:
        elapsed = round(perf_counter() - t0, 6)
        return _abstain_calculation(
            "missing_proposed_operands",
            CalculationProposal(
                is_calculation=True,
                operation=operation,
                operands=[],
                raw_proposal=raw_reply,
                parse_status="parsed",
            ),
            elapsed,
        )

    by_id = evidence_set.by_id()
    grounded_operands: list[dict[str, Any]] = []
    calc_operands: list[FinancialOperand] = []
    ungrounded_reasons: list[str] = []

    for item in raw_operands:
        if not isinstance(item, dict):
            ungrounded_reasons.append("malformed_operand_entry")
            continue
        ev_id = str(item.get("evidence_id") or "").strip()
        quoted_span = str(item.get("quoted_span") or "")
        raw_val_str = str(item.get("raw_value") or "")
        selected_page = by_id.get(ev_id)
        span_start = -1
        span_end = -1
        span_verified = False
        value_verified = False
        currency_verified = False
        scale_verified = False
        period_verified = False
        operand_errors: list[str] = []

        if selected_page is None:
            operand_errors.append(f"unknown_evidence_id:{ev_id}")
        elif not selected_page.page.usable_text or not selected_page.page.body.strip():
            operand_errors.append(f"unusable_or_image_only_text:{ev_id}")
        elif not quoted_span.strip():
            operand_errors.append(f"missing_quoted_span:{item.get('name')}")
        else:
            body = selected_page.page.body
            pos = body.find(quoted_span)
            if pos >= 0:
                span_start = pos
                span_end = pos + len(quoted_span)
                span_verified = True
            else:
                operand_errors.append(f"ungrounded_quoted_span:{item.get('name')}")

            if span_verified:
                local_context = _extract_local_operand_context(body, span_start, span_end)

                # 1. Bind signed numeric value strictly to quoted_span.
                try:
                    parsed_val = parse_signed_decimal(raw_val_str)
                except (TypeError, ValueError):
                    parsed_val = None
                    operand_errors.append(f"invalid_raw_value:{item.get('name')}")

                span_mentions = [
                    m for m in extract_numeric_mentions(quoted_span) if not m["is_year_like"]
                ]
                if parsed_val is not None:
                    matching_mentions = [m for m in span_mentions if m["decimal"] == parsed_val]
                    distinct_span_vals = {m["decimal"] for m in span_mentions}
                    if not matching_mentions:
                        operand_errors.append(f"value_not_grounded_in_quoted_span:{item.get('name')}")
                    elif len(distinct_span_vals) > 1:
                        operand_errors.append(f"ambiguous_values_in_quoted_span:{item.get('name')}")
                    else:
                        value_verified = True

                # 2. Bind currency to quoted_span or its applicable row/column/table header context.
                norm_cur = normalize_currency(item.get("currency"))
                span_currencies = extract_currencies(quoted_span)
                local_currencies = extract_currencies(local_context)
                if norm_cur is None:
                    operand_errors.append(f"missing_currency:{item.get('name')}")
                elif span_currencies:
                    if norm_cur in span_currencies and len(span_currencies) == 1:
                        currency_verified = True
                    else:
                        operand_errors.append(f"currency_mismatch_or_ambiguous_in_span:{item.get('name')}")
                elif len(local_currencies) == 1 and norm_cur == local_currencies[0]:
                    currency_verified = True
                elif len(local_currencies) > 1:
                    operand_errors.append(f"ambiguous_currency_context:{item.get('name')}")
                else:
                    operand_errors.append(f"unverified_currency:{item.get('name')}")

                # 3. Bind scale to quoted_span or its applicable row/column/table header context.
                norm_scl = normalize_scale(item.get("scale"))
                span_scales = [s for s in extract_scales(quoted_span) if s != "units"]
                local_scales = [s for s in extract_scales(local_context) if s != "units"]
                if norm_scl is None:
                    operand_errors.append(f"missing_scale:{item.get('name')}")
                elif span_scales:
                    if norm_scl in span_scales and len(span_scales) == 1:
                        scale_verified = True
                    else:
                        operand_errors.append(f"scale_mismatch_or_ambiguous_in_span:{item.get('name')}")
                elif len(local_scales) == 1 and norm_scl == local_scales[0]:
                    scale_verified = True
                elif len(local_scales) > 1:
                    operand_errors.append(f"ambiguous_scale_context:{item.get('name')}")
                elif not local_scales and norm_scl == "units":
                    scale_verified = True
                else:
                    operand_errors.append(f"unverified_scale:{item.get('name')}")

                # 4. Bind period to quoted_span or its applicable row/column/table header context.
                norm_per = normalize_period(item.get("period"))
                span_periods = [p for p in extract_periods(quoted_span) if "-" not in p]
                local_periods = [p for p in extract_periods(local_context) if "-" not in p]
                if norm_per is None:
                    operand_errors.append(f"missing_period:{item.get('name')}")
                elif span_periods:
                    if norm_per in span_periods and len(span_periods) == 1:
                        period_verified = True
                    else:
                        operand_errors.append(f"period_mismatch_or_ambiguous_in_span:{item.get('name')}")
                elif len(local_periods) == 1 and norm_per == local_periods[0]:
                    period_verified = True
                elif len(local_periods) > 1:
                    operand_errors.append(f"ambiguous_period_context:{item.get('name')}")
                else:
                    operand_errors.append(f"unverified_period:{item.get('name')}")

        all_grounded = (
            span_verified
            and value_verified
            and currency_verified
            and scale_verified
            and period_verified
        )
        ungrounded_reasons.extend(operand_errors)

        grounded_operands.append(
            {
                "role": str(item.get("role") or ""),
                "name": str(item.get("name") or ""),
                "raw_value": raw_val_str,
                "currency": item.get("currency"),
                "scale": item.get("scale"),
                "period": item.get("period"),
                "evidence_id": ev_id,
                "quoted_span": quoted_span,
                "span_start": span_start if span_verified else None,
                "span_end": span_end if span_verified else None,
                "span_verified": span_verified,
                "value_verified": value_verified,
                "currency_verified": currency_verified,
                "scale_verified": scale_verified,
                "period_verified": period_verified,
                "grounding_errors": operand_errors,
            }
        )
        if all_grounded and selected_page is not None:
            calc_operands.append(
                FinancialOperand(
                    name=str(item.get("name") or item.get("role") or "operand"),
                    raw_value=raw_val_str,
                    currency=item.get("currency"),
                    scale=item.get("scale"),
                    period=item.get("period"),
                    evidence_id=ev_id,
                    source=selected_page.page.source,
                    page=selected_page.page.page,
                )
            )

    proposal = CalculationProposal(
        is_calculation=True,
        operation=operation,
        operands=grounded_operands,
        raw_proposal=raw_reply,
        parse_status="parsed",
    )

    if ungrounded_reasons:
        elapsed = round(perf_counter() - t0, 6)
        return _abstain_calculation(
            f"ungrounded_operands:{'; '.join(ungrounded_reasons)}",
            proposal,
            elapsed,
        )

    evidence_refs = {
        item.evidence_id: EvidenceRef(
            id=item.evidence_id,
            source=item.page.source,
            page=item.page.page,
            route=item.page.route_hint,
            body=item.page.body,
        )
        for item in evidence_set.pages
    }
    audit = calculate(
        operation,
        calc_operands,
        evidence_map=evidence_refs,
        decimal_places=2,
        rounding=ROUND_HALF_UP,
        enabled=True,
    )
    elapsed = round(perf_counter() - t0, 6)

    if not audit.ok:
        return _abstain_calculation(
            "calculator_validation_rejected",
            proposal,
            elapsed,
            errors=[err.to_dict() for err in audit.errors],
        )

    unit = audit.result_unit or ""
    formatted = f"{audit.result}{unit}" if unit == "%" else f"{audit.result} {unit}".strip()
    return CalculationResult(
        execution_status="ok",
        calculation_status="computed",
        eligibility_reason="valid_grounded_calculation",
        proposal=proposal,
        operation=audit.operation,
        signed_inputs=audit.signed_inputs,
        scale_conversions=audit.scale_conversions,
        formula=audit.formula,
        substituted_formula=audit.substituted_formula,
        rounding=audit.rounding,
        unrounded_result=audit.unrounded_result,
        result=audit.result,
        result_unit=audit.result_unit,
        formatted_answer=formatted,
        citations=audit.resolved_citations,
        errors=[],
        seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# Stage 6: E1 & E6 Non-Mutating Observation Adapters
# ---------------------------------------------------------------------------


def _evidence_modality_summary(evidence_set: EvidenceSet) -> tuple[str, bool]:
    if not evidence_set.pages:
        return "no_evidence", False
    usable = [p for p in evidence_set.pages if p.page.usable_text and p.page.body.strip()]
    if not usable:
        return "no_usable_text", False
    routes = {p.page.route_hint for p in usable}
    if routes == {"text"}:
        return "native_text", True
    if routes == {"image"}:
        return "ocr_text", True
    return "mixed_native_and_ocr_text", True


def observe_e1(
    subject_id: str,
    question: str,
    answer: str,
    cited_ids: list[str],
    evidence_set: EvidenceSet,
    *,
    validator_fn: Callable[..., Any] = validate_financial_answer,
) -> Observation:
    """Run non-mutating E1 financial validation over one subject."""
    t0 = perf_counter()
    modality, has_usable_text = _evidence_modality_summary(evidence_set)
    refs_meta = [item.to_metadata_dict() for item in evidence_set.pages]

    if not has_usable_text:
        return Observation(
            subject_id=subject_id,
            checker="e1",
            checker_version="e1_validator_v1",
            checker_settings={"enabled": True},
            verification_status="assessed",
            verdict="unassessable",
            flags=[],
            claim_counts=None,
            evidence_modality=modality,
            evidence_refs=refs_meta,
            assessable=False,
            assessability_reason="no_usable_text_evidence_for_e1",
            needs_human_review=True,
            raw_verifier_reply=None,
            error=None,
            seconds=round(perf_counter() - t0, 6),
        )

    evidence_refs = {
        item.evidence_id: EvidenceRef(
            id=item.evidence_id,
            source=item.page.source,
            page=item.page.page,
            route=item.page.route_hint,
            body=item.page.body,
        )
        for item in evidence_set.pages
    }
    try:
        report = validator_fn(question, answer, evidence_refs, cited_ids=cited_ids, enabled=True)
    except Exception as error:
        return Observation(
            subject_id=subject_id,
            checker="e1",
            checker_version="e1_validator_v1",
            checker_settings={"enabled": True},
            verification_status="blocked",
            verdict=None,
            flags=[],
            claim_counts=None,
            evidence_modality=modality,
            evidence_refs=refs_meta,
            assessable=False,
            assessability_reason=None,
            needs_human_review=True,
            raw_verifier_reply=None,
            error=str(error),
            seconds=round(perf_counter() - t0, 6),
        )

    report_dict = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    verdict = "passed" if report_dict.get("passed") else "flagged"
    return Observation(
        subject_id=subject_id,
        checker="e1",
        checker_version="e1_validator_v1",
        checker_settings={"enabled": True},
        verification_status="assessed",
        verdict=verdict,
        flags=list(report_dict.get("flags") or []),
        claim_counts=None,
        evidence_modality=modality,
        evidence_refs=refs_meta,
        assessable=True,
        assessability_reason=None,
        needs_human_review=not bool(report_dict.get("passed")),
        raw_verifier_reply=report_dict,
        error=None,
        seconds=round(perf_counter() - t0, 6),
    )


def observe_e6(
    subject_id: str,
    question: str,
    reply_payload: str | dict[str, Any],
    evidence_set: EvidenceSet,
    *,
    e6_verifier: str = "local_llm",
    verifier_fn: Callable[..., dict[str, Any]] = verify_response,
) -> Observation:
    """Run non-mutating E6 citation & claim-support verification over one subject."""
    t0 = perf_counter()
    use_llm = e6_verifier == "local_llm"
    modality, _ = _evidence_modality_summary(evidence_set)
    refs_meta = [item.to_metadata_dict() for item in evidence_set.pages]
    settings = {
        "e6_verifier": e6_verifier,
        "use_llm": use_llm,
        "model": VERIFIER_MODEL if use_llm else None,
        "num_ctx": VERIFIER_NUM_CTX if use_llm else None,
    }

    try:
        raw = verifier_fn(
            question,
            reply_payload,
            evidence_set.to_legacy_evidence_dict(),
            use_llm=use_llm,
        )
    except Exception as error:
        return Observation(
            subject_id=subject_id,
            checker="e6",
            checker_version="e6_claim_verifier_v1",
            checker_settings=settings,
            verification_status="blocked",
            verdict=None,
            flags=[],
            claim_counts=None,
            evidence_modality=modality,
            evidence_refs=refs_meta,
            assessable=False,
            assessability_reason=None,
            needs_human_review=True,
            raw_verifier_reply=None,
            error=str(error),
            seconds=round(perf_counter() - t0, 6),
        )

    elapsed = round(perf_counter() - t0, 6)
    citation_check = raw.get("citation_id_validity") or {}
    stage1_status = citation_check.get("status")
    claim_support = raw.get("claim_support") or {}
    llm_assessment = claim_support.get("llm_assessment")
    if isinstance(llm_assessment, dict) and llm_assessment.get("status") != "ok":
        return Observation(
            subject_id=subject_id,
            checker="e6",
            checker_version="e6_claim_verifier_v1",
            checker_settings=settings,
            verification_status="blocked",
            verdict=None,
            flags=[],
            claim_counts=None,
            evidence_modality=modality,
            evidence_refs=refs_meta,
            assessable=False,
            assessability_reason=None,
            needs_human_review=True,
            raw_verifier_reply=raw,
            error=str(llm_assessment.get("error") or f"llm_verifier_{llm_assessment.get('status')}"),
            seconds=elapsed,
            citation_protocol_status=stage1_status,
            claim_verdicts=None,
        )

    review_reasons = list(claim_support.get("review_reasons") or [])

    # 1. Citation protocol failures and refusals are recorded separately from semantic support.
    if stage1_status in {"invalid_citation", "invalid_response"}:
        return Observation(
            subject_id=subject_id,
            checker="e6",
            checker_version="e6_claim_verifier_v1",
            checker_settings=settings,
            verification_status="assessed",
            verdict="not_applicable",
            flags=[{"reason": f"citation_protocol:{stage1_status}"}],
            claim_counts=None,
            evidence_modality=modality,
            evidence_refs=refs_meta,
            assessable=False,
            assessability_reason=f"citation_protocol_failure:{stage1_status}",
            needs_human_review=bool(raw.get("needs_human_review", False)),
            raw_verifier_reply=raw,
            error=None,
            seconds=elapsed,
            citation_protocol_status=stage1_status,
            claim_verdicts=None,
            claim_level_coverage="not_applicable",
        )
    if stage1_status == "refusal_exact":
        return Observation(
            subject_id=subject_id,
            checker="e6",
            checker_version="e6_claim_verifier_v1",
            checker_settings=settings,
            verification_status="assessed",
            verdict="refusal_exact",
            flags=[],
            claim_counts=None,
            evidence_modality=modality,
            evidence_refs=refs_meta,
            assessable=True,
            assessability_reason=None,
            needs_human_review=False,
            raw_verifier_reply=raw,
            error=None,
            seconds=elapsed,
            citation_protocol_status=stage1_status,
            claim_verdicts=None,
            claim_level_coverage="not_applicable",
        )
    if stage1_status == "refusal_nonstandard":
        return Observation(
            subject_id=subject_id,
            checker="e6",
            checker_version="e6_claim_verifier_v1",
            checker_settings=settings,
            verification_status="assessed",
            verdict="not_applicable",
            flags=[{"reason": "citation_protocol:refusal_nonstandard"}],
            claim_counts=None,
            evidence_modality=modality,
            evidence_refs=refs_meta,
            assessable=False,
            assessability_reason="citation_protocol_failure:refusal_nonstandard",
            needs_human_review=True,
            raw_verifier_reply=raw,
            error=None,
            seconds=elapsed,
            citation_protocol_status=stage1_status,
            claim_verdicts=None,
            claim_level_coverage="not_applicable",
        )

    # 2. Preserve per-claim supported / unsupported / unassessable outcomes and counts when available.
    raw_claim_verdicts = claim_support.get("claim_verdicts")
    if raw_claim_verdicts is None and isinstance(llm_assessment, dict):
        raw_claim_verdicts = llm_assessment.get("claim_verdicts")

    claim_verdicts: list[dict[str, Any]] | None = None
    claim_counts: dict[str, int] | None = None
    claim_level_coverage = "unavailable"
    if isinstance(raw_claim_verdicts, list) and raw_claim_verdicts:
        counts = {"supported": 0, "unsupported": 0, "unassessable": 0}
        normalized_claims: list[dict[str, Any]] = []
        for entry in raw_claim_verdicts:
            if not isinstance(entry, dict):
                continue
            c_verdict = str(entry.get("verdict") or "unassessable")
            if c_verdict not in counts:
                c_verdict = "unassessable"
            counts[c_verdict] += 1
            normalized_claims.append(
                {
                    "claim": str(entry.get("claim") or ""),
                    "verdict": c_verdict,
                    "reason": entry.get("reason"),
                }
            )
        if normalized_claims:
            claim_verdicts = normalized_claims
            claim_counts = counts
            claim_level_coverage = "full"

    visual_unassessable = any(
        reason in {
            "visual_or_sparse_text_requires_human_review",
            "llm_unsupported_on_visual_page_needs_visual_review",
        }
        for reason in review_reasons
    )

    if claim_counts is not None:
        # Phase 5.2 Section 4: never label an answer fully supported when any material claim is unassessable.
        if claim_counts["unsupported"] > 0:
            verdict = "unsupported"
            assessable = claim_counts["unassessable"] == 0
            assessability_reason = (
                f"mixed_claims:{claim_counts['unassessable']}_unassessable"
                if claim_counts["unassessable"] > 0
                else None
            )
        elif claim_counts["unassessable"] > 0:
            verdict = "unassessable"
            assessable = False
            assessability_reason = (
                f"mixed_claims:{claim_counts['unassessable']}_unassessable"
                + (f"; {'; '.join(review_reasons)}" if review_reasons else "")
            )
        else:
            verdict = "supported"
            assessable = True
            assessability_reason = None
    elif visual_unassessable:
        verdict = "unassessable"
        assessable = False
        assessability_reason = "; ".join(review_reasons)
    else:
        claim_status = claim_support.get("status")
        disposition = raw.get("disposition")
        if claim_status == "supported" or disposition == "supported":
            verdict = "supported"
        elif claim_status == "unsupported" or disposition == "rejected_unsupported_claim":
            verdict = "unsupported"
        else:
            verdict = "unassessable"
        assessable = verdict != "unassessable"
        assessability_reason = (
            None
            if assessable
            else ("; ".join(review_reasons) or f"insufficient_evidence:{claim_status or disposition}")
        )
        # Default claim_verifier.py only returns partial unsupported_claims (not full per-claim verdicts).
        # Preserve any reported unsupported claims without fabricating supported/unassessable counts.
        if isinstance(llm_assessment, dict) and isinstance(llm_assessment.get("unsupported_claims"), list):
            unsup = [str(c) for c in llm_assessment["unsupported_claims"] if str(c).strip()]
            if unsup:
                claim_verdicts = [
                    {"claim": c, "verdict": "unsupported", "reason": llm_assessment.get("reason")}
                    for c in unsup
                ]
                claim_level_coverage = "unavailable_partial_unsupported_only"

    return Observation(
        subject_id=subject_id,
        checker="e6",
        checker_version="e6_claim_verifier_v1",
        checker_settings=settings,
        verification_status="assessed",
        verdict=verdict,
        flags=[{"reason": r} for r in review_reasons],
        claim_counts=claim_counts,
        evidence_modality=modality,
        evidence_refs=refs_meta,
        assessable=assessable,
        assessability_reason=assessability_reason,
        needs_human_review=bool(raw.get("needs_human_review", False)),
        raw_verifier_reply=raw,
        error=None,
        seconds=elapsed,
        citation_protocol_status=stage1_status,
        claim_verdicts=claim_verdicts,
        claim_level_coverage=claim_level_coverage,
    )
