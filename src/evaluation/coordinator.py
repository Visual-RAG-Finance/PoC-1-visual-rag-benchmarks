"""Phase 5.4 experiment coordinator connecting E1-E7 under the Phase 5.2 design.

Retains the unchanged legacy E0 bypass when ``config.execution_path == "legacy"``
and runs Stages 0-7 through injectable adapters when
``config.execution_path == "coordinator"``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from typing import Any

from src.core.config import OCR_SHA256, RESULTS_DIR, ROOT, SUITES, SUITES_DIR, sha256
from src.core.experiment_config import _CHOICES, ExperimentConfig, _StoreOnce
from src.evaluation.coordinator_adapters import (
    build_dense_retriever,
    extract_pages_baseline,
    extract_pages_docling,
    observe_e1,
    observe_e6,
    populate_fts5_from_pages,
    read_evidence,
    retrieve_top_k,
    run_e2_calculator,
    select_evidence,
)
from src.evaluation.coordinator_types import (
    CalculationResult,
    Observation,
    PageEvidence,
    QueryResult,
)
from src.evaluation.external import load_external
from src.finance.docling_compare import build_docling_converter, extract_docling_page
from src.finance.unit_completer import PromptIntegrityError, complete_financial_answer
from src.finance.validator import validate_financial_answer
from src.retrieval.bge_m3_retrieval import unload_embed_model, verify_bge_m3_model
from src.retrieval.claim_verifier import verify_response
from src.retrieval.experiment_provenance import (
    collect_git_provenance,
    lookup_ollama_model_info,
    require_clean_commit,
)
from src.retrieval.page_retrieval import ask_image_pages, ask_text_pages, post_chat
from src.vision.cropper import ask_cropped_image_pages
from src.vision.router import route_and_answer


def build_legacy_benchmark_command(request: dict[str, Any]) -> list[str]:
    """Build the exact CLI invocation for the unchanged legacy benchmark runner.

    Preserves legacy ``benchmark.py`` defaults unless an explicit E0 replay
    option (``legacy_retrieve_only``, ``legacy_answer_mode``,
    ``legacy_image_num_ctx``, ``legacy_top_k``, ``legacy_multiple_pages``)
    is supplied.
    """
    suite = str(request["suite"])
    retrieve_only = bool(request.get("legacy_retrieve_only", False))
    answer_mode = request.get("legacy_answer_mode")
    image_num_ctx = request.get("legacy_image_num_ctx")
    top_k = request.get("legacy_top_k")
    multiple_pages = request.get("legacy_multiple_pages")

    if image_num_ctx is not None:
        if int(image_num_ctx) < 1:
            raise ValueError("legacy_image_num_ctx must be a positive integer.")
        if int(image_num_ctx) != 8192 and (answer_mode != "image" or retrieve_only):
            raise ValueError(
                "Custom legacy_image_num_ctx requires legacy_answer_mode='image' without retrieve_only."
            )

    command = [
        sys.executable,
        "-m",
        "src.evaluation.benchmark",
        "--commit",
        str(request["commit"]),
        "--suite",
        suite,
        "--input-dir",
        str(request["input_dir"]),
    ]
    if request.get("manifest_path") is not None:
        command.extend(("--manifest", str(request["manifest_path"])))
    if request.get("manifest_sha256") is not None:
        command.extend(("--manifest-sha256", str(request["manifest_sha256"])))
    if request.get("case") is not None:
        command.extend(("--case", str(request["case"])))

    if top_k is not None:
        command.extend(("--top-k", str(int(top_k))))
    elif suite in ("capstone", "external"):
        command.extend(("--top-k", "5"))

    if multiple_pages is True or (multiple_pages is None and suite in ("capstone", "external")):
        command.append("--multiple-pages")

    if retrieve_only:
        command.append("--retrieve-only")
    if answer_mode is not None:
        command.extend(("--answer-mode", str(answer_mode)))
    if image_num_ctx is not None:
        command.extend(("--image-num-ctx", str(int(image_num_ctx))))

    return command


def _default_legacy_dispatcher(request: dict[str, Any]) -> dict[str, Any]:
    """Forward legacy all-off requests directly to the unchanged benchmark runner."""
    command = build_legacy_benchmark_command(request)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    return {"exit_code": completed.returncode, "command": command}


@dataclass(frozen=True)
class CoordinatorDependencies:
    """Injectable interfaces for deterministic CPU testing and live execution."""

    legacy_dispatcher: Callable[[dict[str, Any]], dict[str, Any]] = _default_legacy_dispatcher
    docling_converter_factory: Callable[[Path | None], tuple[Any, str]] = build_docling_converter
    docling_page_extractor: Callable[..., dict[str, Any]] = extract_docling_page
    bge_m3_verifier: Callable[[], dict[str, Any]] = verify_bge_m3_model
    bge_m3_embedder: Callable[..., list[list[float]]] | None = None
    bge_m3_unloader: Callable[[], None] = unload_embed_model
    text_reader: Callable[..., dict[str, Any]] = ask_text_pages
    image_reader: Callable[..., dict[str, Any]] = ask_image_pages
    crop_reader: Callable[..., dict[str, Any]] = ask_cropped_image_pages
    router: Callable[..., dict[str, Any]] = route_and_answer
    e2_proposal_caller: Callable[[dict[str, Any]], dict[str, Any]] = post_chat
    e1_validator_fn: Callable[..., Any] = validate_financial_answer
    e6_verifier_fn: Callable[..., dict[str, Any]] = verify_response
    e8a_completer_fn: Callable[..., Any] = complete_financial_answer
    ollama_model_lookup: Callable[[str], dict[str, Any]] = lookup_ollama_model_info
    expected_ocr_sha256: str = OCR_SHA256
    require_clean_git: bool = True


def _load_and_verify_manifest(
    suite: str,
    manifest_path: Path | None,
    manifest_sha256: str | None,
) -> tuple[Path, str, dict[str, Any]]:
    if suite == "external":
        if manifest_path is None or not manifest_sha256:
            raise ValueError("External suite requires --manifest and --manifest-sha256.")
        resolved = manifest_path.resolve()
        raw, data = load_external(resolved, manifest_sha256)
        return resolved, hashlib.sha256(raw).hexdigest(), data

    if manifest_path is not None or manifest_sha256 is not None:
        raise ValueError("Only external runs accept manifest overrides.")
    if suite not in SUITES:
        raise ValueError(f"Unknown suite {suite!r}.")
    resolved = (SUITES_DIR / SUITES[suite]).resolve()
    raw = resolved.read_bytes()
    return resolved, hashlib.sha256(raw).hexdigest(), json.loads(raw)


def _verify_input_hashes(
    suite: str,
    manifest: dict[str, Any],
    input_dir: Path,
    *,
    expected_ocr_sha256: str,
) -> dict[str, str]:
    resolved_dir = input_dir.resolve()
    expected = {
        **{doc["file"]: doc["sha256"] for doc in manifest["documents"]},
        "tessdata/eng.traineddata": expected_ocr_sha256,
    }
    actual: dict[str, str] = {}
    for rel_path, expected_hash in expected.items():
        target = (resolved_dir / rel_path).resolve()
        if suite == "external" and not target.is_relative_to(resolved_dir):
            raise ValueError(f"External input resolves outside input directory: {rel_path}")
        digest = sha256(target)
        if digest != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {rel_path}.")
        actual[rel_path] = digest
    return actual


def _disabled_calculation() -> CalculationResult:
    return CalculationResult(
        execution_status="skipped",
        calculation_status="disabled",
        eligibility_reason="e2_disabled",
        proposal=None,
        operation=None,
        signed_inputs=[],
        scale_conversions=[],
        formula=None,
        substituted_formula=None,
        rounding=None,
        unrounded_result=None,
        result=None,
        result_unit=None,
        formatted_answer=None,
        citations=[],
        errors=[],
        seconds=0.0,
    )


def run_experiment(
    *,
    config: ExperimentConfig,
    suite: str,
    input_dir: Path,
    manifest_path: Path | None = None,
    manifest_sha256: str | None = None,
    commit: str | None = None,
    cases: Sequence[str] | None = None,
    artifacts_path: Path | None = None,
    output_root: Path | None = None,
    cache_dir: Path | None = None,
    legacy_answer_mode: str | None = None,
    legacy_retrieve_only: bool = False,
    legacy_image_num_ctx: int | None = None,
    legacy_top_k: int | None = None,
    legacy_multiple_pages: bool | None = None,
    deps: CoordinatorDependencies | None = None,
) -> dict[str, Any]:
    """Execute either the legacy E0 bypass or the Phase 5.4 coordinator Stages 0-7."""
    active_deps = deps or CoordinatorDependencies()

    has_legacy_overrides = any(
        (
            legacy_answer_mode is not None,
            legacy_retrieve_only,
            legacy_image_num_ctx is not None,
            legacy_top_k is not None,
            legacy_multiple_pages is not None,
        )
    )

    # Dispatch Gate: unchanged legacy bypass runs before any coordinator stages.
    if config.execution_path == "legacy":
        legacy_request = {
            "commit": commit,
            "suite": suite,
            "input_dir": input_dir.resolve(),
            "manifest_path": manifest_path.resolve() if manifest_path is not None else None,
            "manifest_sha256": manifest_sha256,
            "case": cases[0] if cases and len(cases) == 1 else None,
            "legacy_answer_mode": legacy_answer_mode,
            "legacy_retrieve_only": legacy_retrieve_only,
            "legacy_image_num_ctx": legacy_image_num_ctx,
            "legacy_top_k": legacy_top_k,
            "legacy_multiple_pages": legacy_multiple_pages,
        }
        legacy_result = active_deps.legacy_dispatcher(legacy_request)
        return {
            "execution_path": "legacy",
            "run_kind": config.run_kind,
            "configuration_sha256": config.record()["configuration_sha256"],
            **legacy_result,
        }

    if has_legacy_overrides:
        raise ValueError(
            "Legacy E0 forwarding flags (legacy_answer_mode, legacy_retrieve_only, "
            "legacy_image_num_ctx, legacy_top_k, legacy_multiple_pages) are only allowed "
            "when execution_path='legacy'."
        )

    # --- Stage 0: Validate Run (Preflight before any model calls) ---
    git_prov = collect_git_provenance(ROOT)
    if active_deps.require_clean_git:
        if not commit:
            raise ValueError("Coordinator runs require --commit when clean git verification is enabled.")
        require_clean_commit(commit, git_prov)

    resolved_manifest, verified_manifest_sha, manifest = _load_and_verify_manifest(
        suite, manifest_path, manifest_sha256
    )
    resolved_input = input_dir.resolve()
    input_hashes = _verify_input_hashes(
        suite,
        manifest,
        resolved_input,
        expected_ocr_sha256=active_deps.expected_ocr_sha256,
    )

    if cases:
        known_ids = {q["id"] for q in manifest["questions"]}
        unknown = [c for c in cases if c not in known_ids]
        if unknown:
            raise ValueError(f"Unknown case IDs for suite {suite!r}: {unknown}")
        case_set = set(cases)
        questions = [q for q in manifest["questions"] if q["id"] in case_set]
    else:
        questions = list(manifest["questions"])

    # E3 preflight: verify Docling converter/artifacts before inference (never revert).
    if config.e3 == "native_docling":
        active_deps.docling_converter_factory(artifacts_path)

    # --- Stage 1: Extract / Index (Frozen once per configuration) ---
    started = datetime.now(UTC)
    t_extract_start = perf_counter()
    database = sqlite3.connect(":memory:")
    extraction_meta: dict[str, Any] = {}
    pages: list[PageEvidence] = []
    index_stats: list[dict[str, Any]] = []
    dense_by_case: dict[str, list[dict[str, Any]]] | None = None
    retrieval_meta: dict[str, Any] = {"strategy": config.e7}

    try:
        if config.e3 == "native_docling":
            e3_cache = cache_dir or (RESULTS_DIR / "_cache" / "e3_docling")
            pages, extraction_meta = extract_pages_docling(
                manifest["documents"],
                resolved_input,
                cache_dir=e3_cache,
                artifacts_path=artifacts_path,
                converter_factory=active_deps.docling_converter_factory,
                page_extractor=active_deps.docling_page_extractor,
            )
            issuers = {doc["id"]: doc.get("issuer", "") for doc in manifest["documents"]}
            index_stats = populate_fts5_from_pages(database, pages, issuers)
        else:
            pages, index_stats = extract_pages_baseline(database, manifest, resolved_input)
            extraction_meta = {
                "extractor": "pymupdf_tesseract",
                "pymupdf_version": version("PyMuPDF"),
            }
        extraction_seconds = round(perf_counter() - t_extract_start, 6)
        pages_by_id = {page.canonical_page_id: page for page in pages}
        total_pages = len(pages)

        # Pre-compute dense BGE-M3 rankings if E7 != bm25 (unloads bge-m3 before Qwen).
        if config.e7 != "bm25":
            dense_by_case, dense_meta = build_dense_retriever(
                pages,
                questions,
                bge_m3_verifier=active_deps.bge_m3_verifier,
                bge_m3_embedder=active_deps.bge_m3_embedder,
                bge_m3_unloader=active_deps.bge_m3_unloader,
            )
            retrieval_meta.update(dense_meta)

        # Output partitioning: RESULTS_DIR / {formal, diagnostic}
        base_out = (output_root / config.run_kind) if output_root is not None else config.output_root
        base_out.mkdir(parents=True, exist_ok=True)
        run_dir = Path(
            mkdtemp(
                prefix=f"{started:%Y%m%dT%H%M%SZ}-coord-{config.run_kind}-{suite}-",
                dir=base_out,
            )
        )
        responses_path = run_dir / "responses.jsonl"
        documents_map = {doc["id"]: resolved_input / doc["file"] for doc in manifest["documents"]}
        config_record = config.record()

        completed_case_ids: list[str] = []
        blocked_case_id: str | None = None
        observer_failure_count = 0
        prompt_hashes: dict[str, str] = {}

        with responses_path.open("w", encoding="utf-8", newline="\n") as out:
            out.write(
                json.dumps(
                    {
                        "type": "index",
                        "execution_path": config.execution_path,
                        "run_kind": config.run_kind,
                        "configuration_sha256": config_record["configuration_sha256"],
                        "extraction": extraction_meta,
                        "extraction_seconds": extraction_seconds,
                        "page_fingerprints": [
                            {
                                "page_id": p.canonical_page_id,
                                "route": p.route_hint,
                                "body_sha256": p.body_sha256,
                            }
                            for p in pages
                        ],
                        "retrieval": retrieval_meta,
                        "documents": index_stats,
                    }
                )
                + "\n"
            )
            out.flush()

            for case in questions:
                case_id = case["id"]
                question = case["question"]
                q_sha = hashlib.sha256(question.encode("utf-8")).hexdigest()
                stage_timings: dict[str, float] = {}
                errors: list[str] = []

                # --- Stage 2: Retrieve (top-5 ordered ranks) ---
                t2 = perf_counter()
                ranks = retrieve_top_k(
                    config.e7,
                    database,
                    case_id,
                    question,
                    total_pages,
                    dense_by_case=dense_by_case,
                    top_k=5,
                )
                stage_timings["retrieve"] = round(perf_counter() - t2, 6)

                # --- Stage 3: Select Evidence (first 3 ranks -> fixed E1..E3) ---
                t3 = perf_counter()
                evidence_set = select_evidence(ranks, pages_by_id, limit=3)
                stage_timings["select"] = round(perf_counter() - t3, 6)

                # --- Stage 4: Read ---
                t4 = perf_counter()
                reader_result = read_evidence(
                    config,
                    question,
                    evidence_set,
                    documents_map,
                    text_reader=active_deps.text_reader,
                    image_reader=active_deps.image_reader,
                    crop_reader=active_deps.crop_reader,
                    router=active_deps.router,
                )
                stage_timings["read"] = round(perf_counter() - t4, 6)
                if reader_result.prompt_sha256:
                    prompt_hashes[f"{case_id}:reader"] = reader_result.prompt_sha256

                if reader_result.execution_status == "blocked":
                    errors.append(f"reader_blocked:{reader_result.error}")
                    query_record = QueryResult(
                        case_id=case_id,
                        question=question,
                        question_sha256=q_sha,
                        execution_status="blocked",
                        answer_status=None,
                        calculation_status="skipped" if config.e2 == "automatic" else "disabled",
                        verification_status="skipped",
                        ranks=ranks,
                        evidence_set=evidence_set,
                        reader_result=reader_result,
                        calculation_result=_disabled_calculation(),
                        observations=[],
                        final_answer_source="none",
                        final_answer=None,
                        final_citations=[],
                        stage_timings=stage_timings,
                        errors=errors,
                    )
                    out.write(json.dumps(query_record.to_dict()) + "\n")
                    out.flush()
                    blocked_case_id = case_id
                    break

                # --- Stage 5: Calculate (if E2 enabled) ---
                t5 = perf_counter()
                if config.e2 == "automatic":
                    calc_result = run_e2_calculator(
                        question,
                        evidence_set,
                        proposal_caller=active_deps.e2_proposal_caller,
                    )
                else:
                    calc_result = _disabled_calculation()
                stage_timings["calculate"] = round(perf_counter() - t5, 6)

                if calc_result.execution_status == "blocked":
                    errors.append(f"calculator_blocked:{calc_result.eligibility_reason}")
                    query_record = QueryResult(
                        case_id=case_id,
                        question=question,
                        question_sha256=q_sha,
                        execution_status="blocked",
                        answer_status=reader_result.answer_status,
                        calculation_status="blocked",
                        verification_status="skipped",
                        ranks=ranks,
                        evidence_set=evidence_set,
                        reader_result=reader_result,
                        calculation_result=calc_result,
                        observations=[],
                        final_answer_source="none",
                        final_answer=None,
                        final_citations=[],
                        stage_timings=stage_timings,
                        errors=errors,
                    )
                    out.write(json.dumps(query_record.to_dict()) + "\n")
                    out.flush()
                    blocked_case_id = case_id
                    break

                # Fixed final-answer policy (Phase 5.2 Section 2)
                if config.e2 == "automatic" and calc_result.calculation_status == "computed":
                    final_source = "e2"
                    final_answer = calc_result.formatted_answer
                    final_citations = calc_result.citations
                elif config.e2 == "automatic" and calc_result.calculation_status == "abstention":
                    final_source = "e2_abstention"
                    final_answer = None
                    final_citations = []
                else:
                    final_source = "reader"
                    final_answer = reader_result.answer
                    final_citations = reader_result.citations

                # --- Stage 6: Observe with E1 / E8a / E6 ---
                t6 = perf_counter()
                observations: list[Observation] = []
                completion_payload: dict[str, Any] | None = None

                if config.e8a != "off":
                    # 1. Preserve initial E1 observation on original reader answer (non-mutating).
                    initial_e1_raw: dict[str, Any] | None = None
                    if reader_result.answer is not None and reader_result.answer_status != "NOT_COVERED":
                        initial_e1_obs = observe_e1(
                            "reader",
                            question,
                            reader_result.answer,
                            reader_result.evidence_ids,
                            evidence_set,
                            validator_fn=active_deps.e1_validator_fn,
                        )
                        observations.append(initial_e1_obs)
                        if isinstance(initial_e1_obs.raw_verifier_reply, dict):
                            initial_e1_raw = initial_e1_obs.raw_verifier_reply

                    # 2. Run deterministic E8a on answered direct text reads only.
                    t_e8a = perf_counter()
                    executed_route = (
                        (reader_result.routing_trace or {}).get("final_route")
                        if isinstance(reader_result.routing_trace, dict)
                        else ("vision" if reader_result.crops else "text")
                    )
                    try:
                        comp = active_deps.e8a_completer_fn(
                            question=question,
                            answer=reader_result.answer,
                            answer_status=reader_result.answer_status,
                            cited_ids=reader_result.evidence_ids,
                            citations=reader_result.citations,
                            prompt=reader_result.prompt,
                            prompt_sha256=reader_result.prompt_sha256,
                            evidence_pages_meta=evidence_set.to_dict()["pages"],
                            initial_e1_report=initial_e1_raw,
                            executed_route=executed_route,
                            reader_model=reader_result.model,
                            crops=reader_result.crops,
                            final_answer_source=final_source,
                            calculation_status=calc_result.calculation_status,
                            enabled=True,
                            variant=config.e8a,
                        )
                    except PromptIntegrityError as error:
                        stage_timings["complete_e8a"] = round(perf_counter() - t_e8a, 6)
                        errors.append(f"e8a_integrity_error:{error}")
                        query_record = QueryResult(
                            case_id=case_id,
                            question=question,
                            question_sha256=q_sha,
                            execution_status="blocked",
                            answer_status=reader_result.answer_status,
                            calculation_status=calc_result.calculation_status,
                            verification_status="blocked",
                            ranks=ranks,
                            evidence_set=evidence_set,
                            reader_result=reader_result,
                            calculation_result=calc_result,
                            observations=observations,
                            final_answer_source="none",
                            final_answer=None,
                            final_citations=[],
                            stage_timings=stage_timings,
                            errors=errors,
                            completion_result=None,
                        )
                        out.write(json.dumps(query_record.to_dict()) + "\n")
                        out.flush()
                        blocked_case_id = case_id
                        break
                    stage_timings["complete_e8a"] = round(perf_counter() - t_e8a, 6)
                    completion_payload = comp.to_dict() if hasattr(comp, "to_dict") else dict(comp)

                    if comp.answer_changed and comp.completed_answer is not None:
                        final_source = "e8a"
                        final_answer = comp.completed_answer
                        final_citations = list(reader_result.citations)
                        # 3. Recheck edited candidate with E1.
                        observations.append(
                            observe_e1(
                                "e8a_candidate",
                                question,
                                comp.completed_answer,
                                list(comp.preserved_evidence_ids),
                                evidence_set,
                                validator_fn=active_deps.e1_validator_fn,
                            )
                        )
                        # 4. Live E6 verifies ONLY the delivered subject once.
                        observations.append(
                            observe_e6(
                                "e8a_candidate",
                                question,
                                {
                                    "answer": comp.completed_answer,
                                    "evidence_ids": list(comp.preserved_evidence_ids),
                                },
                                evidence_set,
                                e6_verifier=config.e6_verifier,
                                verifier_fn=active_deps.e6_verifier_fn,
                            )
                        )
                    else:
                        # Pass-through / skipped / rejected: live E6 verifies reader once.
                        if reader_result.answer is not None and reader_result.answer_status != "NOT_COVERED":
                            e6_reply: str | dict[str, Any] = {
                                "answer": reader_result.answer,
                                "evidence_ids": reader_result.evidence_ids,
                            }
                            observations.append(
                                observe_e6(
                                    "reader",
                                    question,
                                    e6_reply,
                                    evidence_set,
                                    e6_verifier=config.e6_verifier,
                                    verifier_fn=active_deps.e6_verifier_fn,
                                )
                            )
                        elif reader_result.answer_status == "NOT_COVERED":
                            raw_content = None
                            if isinstance(reader_result.raw_response, dict):
                                msg = reader_result.raw_response.get("message")
                                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                                    raw_content = msg["content"]
                            refusal_payload: str | dict[str, Any] = (
                                raw_content
                                if raw_content is not None
                                else {"answer": "NOT_COVERED", "evidence_ids": []}
                            )
                            observations.append(
                                observe_e6(
                                    "reader",
                                    question,
                                    refusal_payload,
                                    evidence_set,
                                    e6_verifier=config.e6_verifier,
                                    verifier_fn=active_deps.e6_verifier_fn,
                                )
                            )
                else:
                    subjects: list[tuple[str, str | None, list[str], str | dict[str, Any]]] = []
                    if reader_result.answer is not None:
                        subjects.append(
                            (
                                "reader",
                                reader_result.answer,
                                reader_result.evidence_ids,
                                {
                                    "answer": reader_result.answer,
                                    "evidence_ids": reader_result.evidence_ids,
                                },
                            )
                        )
                    elif reader_result.answer_status == "NOT_COVERED":
                        raw_content = None
                        if isinstance(reader_result.raw_response, dict):
                            msg = reader_result.raw_response.get("message")
                            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                                raw_content = msg["content"]
                        refusal_payload = (
                            raw_content
                            if raw_content is not None
                            else {"answer": "NOT_COVERED", "evidence_ids": []}
                        )
                        subjects.append(("reader", None, [], refusal_payload))
                    if calc_result.calculation_status == "computed" and calc_result.formatted_answer:
                        e2_ev_ids = [c["evidence_id"] for c in calc_result.citations if "evidence_id" in c]
                        subjects.append(
                            (
                                "e2_candidate",
                                calc_result.formatted_answer,
                                e2_ev_ids,
                                {
                                    "answer": calc_result.formatted_answer,
                                    "evidence_ids": e2_ev_ids,
                                },
                            )
                        )

                    for subject_id, subj_answer, subj_ids, subj_reply in subjects:
                        if config.e1 == "observe" and subj_answer is not None:
                            observations.append(
                                observe_e1(
                                    subject_id,
                                    question,
                                    subj_answer,
                                    subj_ids,
                                    evidence_set,
                                    validator_fn=active_deps.e1_validator_fn,
                                )
                            )
                        if config.e6 == "observe":
                            observations.append(
                                observe_e6(
                                    subject_id,
                                    question,
                                    subj_reply,
                                    evidence_set,
                                    e6_verifier=config.e6_verifier,
                                    verifier_fn=active_deps.e6_verifier_fn,
                                )
                            )
                stage_timings["observe"] = round(perf_counter() - t6, 6)

                blocked_obs = [o for o in observations if o.verification_status == "blocked"]
                if not observations:
                    verification_status = "skipped"
                elif blocked_obs:
                    verification_status = "blocked"
                    observer_failure_count += len(blocked_obs)
                    errors.extend(f"observer_blocked:{o.checker}:{o.subject_id}:{o.error}" for o in blocked_obs)
                else:
                    verification_status = "assessed"

                stop_on_observer = bool(blocked_obs) and config.observer_failure_policy == "stop"

                query_record = QueryResult(
                    case_id=case_id,
                    question=question,
                    question_sha256=q_sha,
                    execution_status="blocked" if stop_on_observer else "ok",
                    answer_status=reader_result.answer_status,
                    calculation_status=calc_result.calculation_status,
                    verification_status=verification_status,
                    ranks=ranks,
                    evidence_set=evidence_set,
                    reader_result=reader_result,
                    calculation_result=calc_result,
                    observations=observations,
                    final_answer_source=final_source,
                    final_answer=final_answer,
                    final_citations=final_citations,
                    stage_timings=stage_timings,
                    errors=errors,
                    completion_result=completion_payload,
                )
                out.write(json.dumps(query_record.to_dict()) + "\n")
                out.flush()

                if stop_on_observer:
                    blocked_case_id = case_id
                    break
                completed_case_ids.append(case_id)

        # --- Stage 7: Record / Freeze RunContext ---
        exit_code = 1 if blocked_case_id is not None else 0
        run_context = {
            "schema_version": 1,
            "run_id": run_dir.name,
            "run_kind": config.run_kind,
            "execution_path": config.execution_path,
            "commit": commit or git_prov.get("commit"),
            "git_provenance": git_prov,
            "effective_configuration": config_record["effective_configuration"],
            "configuration_sha256": config_record["configuration_sha256"],
            "suite": suite,
            "manifest_path": str(resolved_manifest),
            "manifest_sha256": verified_manifest_sha,
            "input_sha256": input_hashes,
            "extraction": extraction_meta,
            "retrieval": retrieval_meta,
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "pymupdf": version("PyMuPDF"),
                "sqlite": sqlite3.sqlite_version,
            },
            "prompt_hashes": prompt_hashes,
            "started_utc": started.isoformat(),
            "finished_utc": datetime.now(UTC).isoformat(),
            "completed_case_ids": completed_case_ids,
            "blocked_case_id": blocked_case_id,
            "observer_failure_count": observer_failure_count,
            "exit_code": exit_code,
            "responses_sha256": sha256(responses_path),
        }
        (run_dir / "run.json").write_text(
            json.dumps(run_context, indent=2) + "\n", encoding="utf-8"
        )
        return {
            "execution_path": config.execution_path,
            "run_kind": config.run_kind,
            "configuration_sha256": config_record["configuration_sha256"],
            "run_dir": str(run_dir),
            "exit_code": exit_code,
            "completed_case_ids": completed_case_ids,
            "blocked_case_id": blocked_case_id,
        }
    finally:
        database.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the Phase 5.4 experiment coordinator."""
    parser = argparse.ArgumentParser(
        description="Run Story 1 Phase 5.4 experiment coordinator or legacy E0 bypass.",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    parser.add_argument("--commit", help="40-character clean git HEAD SHA.")
    parser.add_argument("--suite", choices=(*SUITES, "external"), required=True)
    parser.add_argument("--manifest", type=Path, help="External runtime manifest JSON.")
    parser.add_argument("--manifest-sha256", help="Reviewed external manifest SHA-256.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Optional question ID filter.")
    parser.add_argument("--artifacts-path", type=Path, help="Local Docling artifacts directory.")
    parser.add_argument("--output-root", type=Path, help="Override results root directory.")
    parser.add_argument(
        "--legacy-answer-mode", choices=("auto", "text", "image"),
        help="Legacy E0 bypass only: forward --answer-mode to benchmark.py.",
    )
    parser.add_argument(
        "--legacy-retrieve-only", action="store_true",
        help="Legacy E0 bypass only: forward --retrieve-only to benchmark.py.",
    )
    parser.add_argument(
        "--legacy-image-num-ctx", type=int,
        help="Legacy E0 bypass only: forward --image-num-ctx (e.g. 16384) to benchmark.py.",
    )
    parser.add_argument(
        "--legacy-top-k", type=int, choices=range(1, 21),
        help="Legacy E0 bypass only: forward --top-k to benchmark.py.",
    )
    parser.add_argument(
        "--legacy-multiple-pages", action="store_true",
        help="Legacy E0 bypass only: forward --multiple-pages to benchmark.py.",
    )
    parser.add_argument(
        "--config", type=Path, action=_StoreOnce,
        help="Phase 5.3 JSON controls file; cannot be combined with control flags.",
    )
    for name, choices in _CHOICES.items():
        parser.add_argument(f"--{name.replace('_', '-')}", choices=choices, action=_StoreOnce)

    raw_args = vars(parser.parse_args(argv))
    config_file = raw_args.pop("config", None)
    control_values = {k: raw_args.pop(k) for k in list(raw_args) if k in _CHOICES}
    if config_file is not None and control_values:
        parser.error("Cannot combine --config with control flags.")

    try:
        config = (
            ExperimentConfig.from_json(config_file.read_text(encoding="utf-8"))
            if config_file is not None
            else ExperimentConfig.from_mapping(control_values)
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))

    try:
        outcome = run_experiment(
            config=config,
            suite=raw_args["suite"],
            input_dir=raw_args["input_dir"],
            manifest_path=raw_args.get("manifest"),
            manifest_sha256=raw_args.get("manifest_sha256"),
            commit=raw_args.get("commit"),
            cases=raw_args.get("case"),
            artifacts_path=raw_args.get("artifacts_path"),
            output_root=raw_args.get("output_root"),
            legacy_answer_mode=raw_args.get("legacy_answer_mode"),
            legacy_retrieve_only=bool(raw_args.get("legacy_retrieve_only", False)),
            legacy_image_num_ctx=raw_args.get("legacy_image_num_ctx"),
            legacy_top_k=raw_args.get("legacy_top_k"),
            legacy_multiple_pages=(
                True if raw_args.get("legacy_multiple_pages") else None
            ),
        )
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"Coordinator preflight/execution error: {error}\n")

    print(json.dumps(outcome, indent=2, sort_keys=True))
    return int(outcome.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
