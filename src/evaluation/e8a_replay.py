"""CPU-only offline replay tool for Story 1 Phase 6B E8a monetary unit completion.

Replays saved coordinator ``responses.jsonl`` records (from a verified private ZIP
archive or run folder) through the exact same reader-visible evidence parser and
``complete_financial_answer`` engine used in live coordinator execution:

- Invokes ZERO models (no Ollama, Qwen, or BGE-M3).
- Performs ZERO fresh PDF extraction (strictly verifies reader-visible prompt and
  ``body_sha256`` hashes on direct text reads).
- Never reuses a prior E6 verdict as verification of changed text.
- Never reads scoring keys, reviewer notes, or sealed holdout datasets.
- Fails closed on any archive, responses, provenance, configuration, or prompt
  integrity error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from src.core.config import ROOT
from src.core.experiment_config import ExperimentConfig
from src.finance.unit_completer import (
    E8A_VARIANT_TO_RULE_VERSION,
    PromptIntegrityError,
    complete_financial_answer,
)
from src.retrieval.experiment_provenance import collect_git_provenance


class ReplayIntegrityError(ValueError):
    """Raised when saved run provenance, hashes, or prompt integrity fail."""


@dataclass(frozen=True)
class ReplayVerificationSpec:
    """Explicit integrity assertions enforced before replaying saved evidence."""

    expected_archive_sha256: str | None = None
    expected_responses_sha256: str | None = None
    expected_run_id: str | None = None
    expected_commit: str | None = None
    expected_configuration_sha256: str | None = None
    expected_case_ids: list[str] | None = None
    require_exit_zero: bool = True
    require_clean_git_provenance: bool = True


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_saved_run(
    *,
    archive_path: Path | None,
    run_dir: Path | None,
    expected_run_id: str | None,
    expected_archive_sha256: str | None,
) -> tuple[dict[str, Any], bytes, str | None, str]:
    """Load ``(run_json, responses_bytes, archive_sha256, source_label)`` read-only."""
    if (archive_path is None) == (run_dir is None):
        raise ReplayIntegrityError("Provide exactly one of archive_path or run_dir.")

    if archive_path is not None:
        resolved = archive_path.resolve()
        if not resolved.is_file():
            raise ReplayIntegrityError(f"Archive not found: {resolved}")
        raw_zip = resolved.read_bytes()
        actual_zip_sha = _sha256_bytes(raw_zip)
        if expected_archive_sha256 and actual_zip_sha != expected_archive_sha256:
            raise ReplayIntegrityError(
                f"archive_sha256 mismatch: expected {expected_archive_sha256}, "
                f"computed {actual_zip_sha}."
            )
        with zipfile.ZipFile(resolved, "r") as zf:
            names = zf.namelist()
            if expected_run_id:
                run_json_entry = f"{expected_run_id}/run.json"
                resp_entry = f"{expected_run_id}/responses.jsonl"
            else:
                run_candidates = [n for n in names if n.endswith("/run.json") or n == "run.json"]
                resp_candidates = [
                    n for n in names if n.endswith("/responses.jsonl") or n == "responses.jsonl"
                ]
                if len(run_candidates) != 1 or len(resp_candidates) != 1:
                    raise ReplayIntegrityError(
                        "Archive must contain exactly one run.json and one responses.jsonl "
                        "(or specify expected_run_id)."
                    )
                run_json_entry = run_candidates[0]
                resp_entry = resp_candidates[0]
            if run_json_entry not in names:
                raise ReplayIntegrityError(f"Missing {run_json_entry} in archive.")
            if resp_entry not in names:
                raise ReplayIntegrityError(f"Missing {resp_entry} in archive.")
            run_meta = json.loads(zf.read(run_json_entry).decode("utf-8"))
            resp_bytes = zf.read(resp_entry)
        return run_meta, resp_bytes, actual_zip_sha, resolved.name

    assert run_dir is not None
    resolved_dir = run_dir.resolve()
    run_json_path = resolved_dir / "run.json"
    resp_path = resolved_dir / "responses.jsonl"
    if not run_json_path.is_file() or not resp_path.is_file():
        raise ReplayIntegrityError(f"Run directory missing run.json or responses.jsonl: {resolved_dir}")
    run_meta = json.loads(run_json_path.read_text(encoding="utf-8"))
    resp_bytes = resp_path.read_bytes()
    return run_meta, resp_bytes, None, resolved_dir.name


def _extract_prior_observations(record: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return ``(prior_e1_raw_reply, prior_e6_observation)`` for subject ``reader``."""
    prior_e1: dict[str, Any] | None = None
    prior_e6: dict[str, Any] | None = None
    for obs in record.get("observations") or []:
        if not isinstance(obs, dict):
            continue
        if obs.get("subject_id") == "reader" and obs.get("checker") == "e1":
            if isinstance(obs.get("raw_verifier_reply"), dict):
                prior_e1 = obs["raw_verifier_reply"]
        if obs.get("subject_id") == "reader" and obs.get("checker") == "e6":
            prior_e6 = obs
    return prior_e1, prior_e6


def replay_saved_responses(
    *,
    output_dir: Path,
    archive_path: Path | None = None,
    run_dir: Path | None = None,
    spec: ReplayVerificationSpec | None = None,
    variant: str = "deterministic_complete",
) -> dict[str, Any]:
    """Replay all saved coordinator query records offline through E8a once."""
    if variant not in E8A_VARIANT_TO_RULE_VERSION:
        raise ReplayIntegrityError(
            f"Unknown E8a variant {variant!r}; expected one of {tuple(E8A_VARIANT_TO_RULE_VERSION)}."
        )
    active_rule_version = E8A_VARIANT_TO_RULE_VERSION[variant]
    e8a_cfg_record = ExperimentConfig(
        execution_path="coordinator",
        run_kind="formal",
        reader="auto",
        e1="observe",
        e2="off",
        e3="baseline",
        e4="full_page",
        e5="selective_text_first",
        e6="observe",
        e6_verifier="local_llm",
        e7="hybrid_rrf",
        observer_failure_policy="stop",
        e8a=variant,
    ).record()
    t_replay_start = perf_counter()
    active_spec = spec or ReplayVerificationSpec()
    run_meta, resp_bytes, archive_sha, source_label = _load_saved_run(
        archive_path=archive_path,
        run_dir=run_dir,
        expected_run_id=active_spec.expected_run_id,
        expected_archive_sha256=active_spec.expected_archive_sha256,
    )

    # --- Strict Provenance & Integrity Verification ---
    actual_resp_sha = _sha256_bytes(resp_bytes)
    if active_spec.expected_responses_sha256 and actual_resp_sha != active_spec.expected_responses_sha256:
        raise ReplayIntegrityError(
            f"responses_sha256 mismatch: expected {active_spec.expected_responses_sha256}, "
            f"computed {actual_resp_sha}."
        )
    if run_meta.get("responses_sha256") != actual_resp_sha:
        raise ReplayIntegrityError(
            f"run.json responses_sha256 ({run_meta.get('responses_sha256')}) does not match "
            f"actual responses.jsonl ({actual_resp_sha})."
        )
    if active_spec.expected_run_id and run_meta.get("run_id") != active_spec.expected_run_id:
        raise ReplayIntegrityError(
            f"run_id mismatch: expected {active_spec.expected_run_id!r}, got {run_meta.get('run_id')!r}."
        )
    if active_spec.expected_commit and run_meta.get("commit") != active_spec.expected_commit:
        raise ReplayIntegrityError(
            f"commit mismatch: expected {active_spec.expected_commit!r}, got {run_meta.get('commit')!r}."
        )
    if active_spec.expected_configuration_sha256 and (
        run_meta.get("configuration_sha256") != active_spec.expected_configuration_sha256
    ):
        raise ReplayIntegrityError(
            f"configuration_sha256 mismatch: expected {active_spec.expected_configuration_sha256!r}, "
            f"got {run_meta.get('configuration_sha256')!r}."
        )
    if active_spec.require_exit_zero:
        if run_meta.get("exit_code") != 0 or run_meta.get("blocked_case_id") is not None:
            raise ReplayIntegrityError(
                f"Source run is not clean exit 0 (exit_code={run_meta.get('exit_code')}, "
                f"blocked_case_id={run_meta.get('blocked_case_id')})."
            )
    if active_spec.require_clean_git_provenance:
        git_prov = run_meta.get("git_provenance") or {}
        if git_prov.get("dirty") is not False:
            raise ReplayIntegrityError(
                f"Source run lacks clean git provenance (dirty={git_prov.get('dirty')!r})."
            )

    records = [
        json.loads(line)
        for line in resp_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if not records or records[0].get("type") != "index":
        raise ReplayIntegrityError("responses.jsonl must begin with an index record.")
    queries = records[1:]
    if any(not isinstance(r, dict) or r.get("type") != "query" for r in queries):
        raise ReplayIntegrityError("Expected only query records after the index record.")

    seen_ids: list[str] = []
    for q in queries:
        cid = q.get("case_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ReplayIntegrityError("Query record missing valid string case_id.")
        if cid in seen_ids:
            raise ReplayIntegrityError(f"Duplicate case_id in responses.jsonl: {cid}")
        seen_ids.append(cid)

    if active_spec.expected_case_ids is not None:
        if sorted(seen_ids) != sorted(active_spec.expected_case_ids):
            raise ReplayIntegrityError(
                f"Case ID set mismatch: expected {sorted(active_spec.expected_case_ids)}, "
                f"got {sorted(seen_ids)}."
            )

    # --- Replay All Saved Cases Offline (Zero Models, Zero PDF Extraction) ---
    started_utc = datetime.now(UTC).isoformat()
    audit_records: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    case_status_counts: Counter[str] = Counter()
    eligibility_counts: Counter[str] = Counter()
    activation_source_counts: Counter[str] = Counter()
    shared_limitations_seen: set[str] = set()

    field_counts = {
        "evaluated_monetary_fields": 0,
        "detected_currency_omissions": 0,
        "detected_scale_omissions": 0,
        "proposed_currency_edits": 0,
        "proposed_scale_edits": 0,
        "accepted_currency_edits": 0,
        "accepted_scale_edits": 0,
        "skipped_currency_omissions": 0,
        "skipped_scale_omissions": 0,
        "rejected_currency_edits": 0,
        "rejected_scale_edits": 0,
        "remaining_currency_omissions": 0,
        "remaining_scale_omissions": 0,
        "fields_applied": 0,
        "fields_skipped": 0,
        "fields_rejected": 0,
        "fields_not_needed": 0,
    }

    for rec in queries:
        case_id = rec["case_id"]
        question = rec["question"]
        reader_res = rec.get("reader_result") or {}
        calc_res = rec.get("calculation_result") or {}
        ev_pages_meta = list((rec.get("evidence_set") or {}).get("pages") or [])
        prior_e1_raw, prior_e6_obs = _extract_prior_observations(rec)

        routing_trace = reader_res.get("routing_trace")
        executed_route = (
            routing_trace.get("final_route")
            if isinstance(routing_trace, dict)
            else ("vision" if reader_res.get("crops") else "text")
        )

        try:
            comp = complete_financial_answer(
                question=question,
                answer=reader_res.get("answer"),
                answer_status=reader_res.get("answer_status"),
                cited_ids=list(reader_res.get("evidence_ids") or []),
                citations=list(reader_res.get("citations") or []),
                prompt=reader_res.get("prompt"),
                prompt_sha256=reader_res.get("prompt_sha256"),
                evidence_pages_meta=ev_pages_meta,
                initial_e1_report=prior_e1_raw,
                executed_route=executed_route,
                reader_model=reader_res.get("model"),
                crops=list(reader_res.get("crops") or []),
                final_answer_source=str(rec.get("final_answer_source") or "reader"),
                calculation_status=str(calc_res.get("calculation_status") or "disabled"),
                enabled=True,
                variant=variant,
            )
        except PromptIntegrityError as error:
            raise ReplayIntegrityError(f"Case {case_id} failed prompt/evidence integrity: {error}") from error

        case_status_counts[comp.completion_status] += 1
        eligibility_counts[comp.eligibility_reason] += 1
        for src in comp.activation_sources:
            activation_source_counts[src] += 1
        shared_limitations_seen.update(comp.shared_validator_limitations)

        prior_e6_verdict = prior_e6_obs.get("verdict") if isinstance(prior_e6_obs, dict) else None
        if comp.answer_changed:
            delivered_source = "e8a"
            e6_status = "not_reused_text_changed"
        else:
            delivered_source = str(rec.get("final_answer_source") or "reader")
            e6_status = "unchanged_passthrough_prior_e6_preserved"

        for fd in comp.field_decisions:
            if fd.quantity_class in ("monetary", "per_share"):
                field_counts["evaluated_monetary_fields"] += 1
            if fd.currency_missing_detected:
                field_counts["detected_currency_omissions"] += 1
            if fd.scale_missing_detected:
                field_counts["detected_scale_omissions"] += 1

            if fd.currency_decision in ("applied", "rejected"):
                field_counts["proposed_currency_edits"] += 1
            if fd.scale_decision in ("applied", "rejected"):
                field_counts["proposed_scale_edits"] += 1

            if fd.currency_decision == "applied":
                field_counts["accepted_currency_edits"] += 1
            elif fd.currency_decision == "skipped":
                field_counts["skipped_currency_omissions"] += 1
            elif fd.currency_decision == "rejected":
                field_counts["rejected_currency_edits"] += 1

            if fd.scale_decision == "applied":
                field_counts["accepted_scale_edits"] += 1
            elif fd.scale_decision == "skipped":
                field_counts["skipped_scale_omissions"] += 1
            elif fd.scale_decision == "rejected":
                field_counts["rejected_scale_edits"] += 1

            if fd.remaining_currency_omission:
                field_counts["remaining_currency_omissions"] += 1
            if fd.remaining_scale_omission:
                field_counts["remaining_scale_omissions"] += 1

            if fd.decision == "applied":
                field_counts["fields_applied"] += 1
            elif fd.decision == "skipped":
                field_counts["fields_skipped"] += 1
            elif fd.decision == "rejected":
                field_counts["fields_rejected"] += 1
            else:
                field_counts["fields_not_needed"] += 1

            # Include every monetary/per_share or acted-upon field in the field-level CSV
            if (
                fd.quantity_class in ("monetary", "per_share")
                or fd.currency_missing_detected
                or fd.scale_missing_detected
                or fd.decision != "not_needed"
            ):
                row_dict: dict[str, Any] = {
                    "case_id": case_id,
                    "variant": variant,
                    "rule_version": active_rule_version,
                    "case_status": comp.completion_status,
                    "field_id": fd.field_id,
                    "quantity_class": fd.quantity_class,
                    "numeric_raw": fd.numeric_raw,
                    "before": fd.before,
                    "after": fd.after,
                    "answer_span_start": fd.answer_span[0],
                    "answer_span_end": fd.answer_span[1],
                    "currency_missing_detected": fd.currency_missing_detected,
                    "currency_decision": fd.currency_decision,
                    "added_currency": fd.added_currency or "",
                    "currency_inheritance_mode": fd.currency_inheritance_mode or "",
                    "scale_missing_detected": fd.scale_missing_detected,
                    "scale_decision": fd.scale_decision,
                    "added_scale": fd.added_scale or "",
                    "decision": fd.decision,
                    "reason": fd.reason or "",
                    "evidence_id": fd.evidence_id or "",
                    "evidence_span": fd.evidence_span or "",
                    "evidence_offset_start": fd.evidence_offsets[0] if fd.evidence_offsets else "",
                    "evidence_offset_end": fd.evidence_offsets[1] if fd.evidence_offsets else "",
                    "label_span": fd.label_span or "",
                    "label_offset_start": fd.label_offsets[0] if fd.label_offsets else "",
                    "label_offset_end": fd.label_offsets[1] if fd.label_offsets else "",
                    "amount_span": fd.amount_span or "",
                    "amount_offset_start": fd.amount_offsets[0] if fd.amount_offsets else "",
                    "amount_offset_end": fd.amount_offsets[1] if fd.amount_offsets else "",
                    "period_span": fd.period_span or "",
                    "period_offset_start": fd.period_offsets[0] if fd.period_offsets else "",
                    "period_offset_end": fd.period_offsets[1] if fd.period_offsets else "",
                    "header_span": fd.header_span or "",
                    "header_offset_start": fd.header_offsets[0] if fd.header_offsets else "",
                    "header_offset_end": fd.header_offsets[1] if fd.header_offsets else "",
                    "currency_source_span": fd.currency_source_span or "",
                    "currency_source_offset_start": fd.currency_source_offsets[0] if fd.currency_source_offsets else "",
                    "currency_source_offset_end": fd.currency_source_offsets[1] if fd.currency_source_offsets else "",
                    "scale_source_span": fd.scale_source_span or "",
                    "scale_source_offset_start": fd.scale_source_offsets[0] if fd.scale_source_offsets else "",
                    "scale_source_offset_end": fd.scale_source_offsets[1] if fd.scale_source_offsets else "",
                    "anchor_above_span": fd.anchor_above_span or "",
                    "anchor_above_offset_start": fd.anchor_above_offsets[0] if fd.anchor_above_offsets else "",
                    "anchor_above_offset_end": fd.anchor_above_offsets[1] if fd.anchor_above_offsets else "",
                    "anchor_below_span": fd.anchor_below_span or "",
                    "anchor_below_offset_start": fd.anchor_below_offsets[0] if fd.anchor_below_offsets else "",
                    "anchor_below_offset_end": fd.anchor_below_offsets[1] if fd.anchor_below_offsets else "",
                    "remaining_currency_omission": fd.remaining_currency_omission,
                    "remaining_scale_omission": fd.remaining_scale_omission,
                    "activation_sources": ";".join(comp.activation_sources),
                    "human_review_currency_supported": "",
                    "human_review_scale_supported": "",
                    "human_review_notes": "",
                }
                if variant in ("v3c_contextual", "v3bc_bracket_and_contextual"):
                    row_dict.update(
                        {
                            "scale_inheritance_mode": fd.scale_inheritance_mode or "",
                            "period_inheritance_mode": fd.period_inheritance_mode or "",
                            "context_source_span": fd.context_source_span or "",
                            "context_source_offset_start": (
                                fd.context_source_offsets[0] if fd.context_source_offsets else ""
                            ),
                            "context_source_offset_end": (
                                fd.context_source_offsets[1] if fd.context_source_offsets else ""
                            ),
                            "context_scope": fd.context_scope or "",
                        }
                    )
                csv_rows.append(row_dict)

        audit_records.append(
            {
                "type": "e8a_replay_audit",
                "case_id": case_id,
                "source_run_id": run_meta.get("run_id"),
                "variant": variant,
                "rule_version": active_rule_version,
                "e8a_configuration_sha256": e8a_cfg_record["configuration_sha256"],
                "executed_route": executed_route,
                "reader_model": reader_res.get("model"),
                "original_answer_status": reader_res.get("answer_status"),
                "original_final_answer_source": rec.get("final_answer_source"),
                "delivered_final_answer_source": delivered_source,
                "original_answer": comp.original_answer,
                "delivered_answer": comp.delivered_answer,
                "answer_changed": comp.answer_changed,
                "citations": comp.citations,
                "preserved_evidence_ids": comp.preserved_evidence_ids,
                "e1_flags_before": comp.e1_flags_before,
                "e1_flags_after": comp.e1_flags_after,
                "activation_sources": comp.activation_sources,
                "remaining_currency_omission_count": comp.remaining_currency_omission_count,
                "remaining_scale_omission_count": comp.remaining_scale_omission_count,
                "prior_e6_verdict": prior_e6_verdict,
                "e6_verification_status": e6_status,
                "completion_result": comp.to_dict(),
                "seconds": comp.seconds,
            }
        )

    # --- Write Private Output Artifacts ---
    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    audit_path = out_dir / "e8a_replay_audit.jsonl"
    with audit_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in audit_records:
            f.write(json.dumps(row) + "\n")

    csv_path = out_dir / "e8a_field_decisions.csv"
    csv_fieldnames = [
        "case_id",
        "variant",
        "rule_version",
        "case_status",
        "field_id",
        "quantity_class",
        "numeric_raw",
        "before",
        "after",
        "answer_span_start",
        "answer_span_end",
        "currency_missing_detected",
        "currency_decision",
        "added_currency",
        "currency_inheritance_mode",
        "scale_missing_detected",
        "scale_decision",
        "added_scale",
        "decision",
        "reason",
        "evidence_id",
        "evidence_span",
        "evidence_offset_start",
        "evidence_offset_end",
        "label_span",
        "label_offset_start",
        "label_offset_end",
        "amount_span",
        "amount_offset_start",
        "amount_offset_end",
        "period_span",
        "period_offset_start",
        "period_offset_end",
        "header_span",
        "header_offset_start",
        "header_offset_end",
        "currency_source_span",
        "currency_source_offset_start",
        "currency_source_offset_end",
        "scale_source_span",
        "scale_source_offset_start",
        "scale_source_offset_end",
        "anchor_above_span",
        "anchor_above_offset_start",
        "anchor_above_offset_end",
        "anchor_below_span",
        "anchor_below_offset_start",
        "anchor_below_offset_end",
        "remaining_currency_omission",
        "remaining_scale_omission",
        "activation_sources",
        "human_review_currency_supported",
        "human_review_scale_supported",
        "human_review_notes",
    ]
    if variant in ("v3c_contextual", "v3bc_bracket_and_contextual"):
        csv_fieldnames.extend(
            [
                "scale_inheritance_mode",
                "period_inheritance_mode",
                "context_source_span",
                "context_source_offset_start",
                "context_source_offset_end",
                "context_scope",
            ]
        )
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fieldnames)
        writer.writeheader()
        for crow in csv_rows:
            writer.writerow(crow)

    code_git = collect_git_provenance(ROOT)
    finished_utc = datetime.now(UTC).isoformat()
    elapsed_seconds = round(perf_counter() - t_replay_start, 6)
    summary: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "E8a_offline_replay",
        "variant": variant,
        "rule_version": active_rule_version,
        "e8a_configuration_sha256": e8a_cfg_record["configuration_sha256"],
        "e8a_effective_configuration": e8a_cfg_record["effective_configuration"],
        "models_invoked": 0,
        "fresh_pdf_extraction": False,
        "elapsed_seconds": elapsed_seconds,
        "code_provenance": code_git,
        "source_provenance": {
            "source_label": source_label,
            "archive_sha256": archive_sha,
            "run_id": run_meta.get("run_id"),
            "commit": run_meta.get("commit"),
            "configuration_sha256": run_meta.get("configuration_sha256"),
            "manifest_sha256": run_meta.get("manifest_sha256"),
            "responses_sha256": actual_resp_sha,
            "exit_code": run_meta.get("exit_code"),
            "git_dirty": (run_meta.get("git_provenance") or {}).get("dirty"),
        },
        "total_cases_replayed": len(audit_records),
        "case_ids": seen_ids,
        "cases_changed": sum(1 for r in audit_records if r["answer_changed"]),
        "cases_unchanged": sum(1 for r in audit_records if not r["answer_changed"]),
        "case_status_counts": dict(case_status_counts),
        "eligibility_counts": dict(eligibility_counts),
        "activation_source_counts": dict(activation_source_counts),
        "field_counts": field_counts,
        "shared_validator_limitations": sorted(shared_limitations_seen),
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "outputs": {
            "audit_jsonl": audit_path.name,
            "field_csv": csv_path.name,
            "summary_json": "e8a_replay_summary.json",
            "checksums_file": "CHECKSUMS.sha256",
        },
    }

    summary_path = out_dir / "e8a_replay_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    checksum_lines = [
        f"{_sha256_bytes(audit_path.read_bytes())}  {audit_path.name}",
        f"{_sha256_bytes(csv_path.read_bytes())}  {csv_path.name}",
        f"{_sha256_bytes(summary_path.read_bytes())}  {summary_path.name}",
    ]
    if archive_sha:
        checksum_lines.append(f"{archive_sha}  {source_label} (input_archive)")
    checksum_lines.append(f"{actual_resp_sha}  {run_meta.get('run_id')}/responses.jsonl (input_responses)")
    (out_dir / "CHECKSUMS.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8", newline="\n"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for CPU-only E8a offline replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--archive", type=Path, help="Private ZIP archive containing a saved coordinator run.")
    src_group.add_argument("--run-dir", type=Path, help="Extracted saved coordinator run directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for private E8a replay artifacts.")
    parser.add_argument(
        "--variant",
        choices=tuple(E8A_VARIANT_TO_RULE_VERSION),
        default="deterministic_complete",
        help=(
            "E8a variant to execute (deterministic_complete, v3a_explicit, "
            "v3b_bracket_dollar, v3c_contextual, v3bc_bracket_and_contextual)."
        ),
    )
    parser.add_argument("--expected-archive-sha256", help="Expected 64-char SHA-256 of the input ZIP archive.")
    parser.add_argument("--expected-responses-sha256", help="Expected 64-char SHA-256 of responses.jsonl.")
    parser.add_argument("--expected-run-id", help="Expected run_id inside the archive/run.json.")
    parser.add_argument("--expected-commit", help="Expected 40-char commit SHA recorded in run.json.")
    parser.add_argument("--expected-configuration-sha256", help="Expected configuration_sha256 recorded in run.json.")
    parser.add_argument("--expected-case-count", type=int, help="Optional expected Q01..QNN case count.")
    parser.add_argument("--allow-dirty-source", action="store_true", help="Disable clean git provenance check (synthetic tests only).")
    args = parser.parse_args(argv)

    expected_cases = (
        [f"Q{i:02d}" for i in range(1, args.expected_case_count + 1)]
        if args.expected_case_count
        else None
    )
    spec = ReplayVerificationSpec(
        expected_archive_sha256=args.expected_archive_sha256,
        expected_responses_sha256=args.expected_responses_sha256,
        expected_run_id=args.expected_run_id,
        expected_commit=args.expected_commit,
        expected_configuration_sha256=args.expected_configuration_sha256,
        expected_case_ids=expected_cases,
        require_exit_zero=True,
        require_clean_git_provenance=not args.allow_dirty_source,
    )
    try:
        summary = replay_saved_responses(
            archive_path=args.archive,
            run_dir=args.run_dir,
            output_dir=args.output_dir,
            spec=spec,
            variant=args.variant,
        )
    except ReplayIntegrityError as error:
        parser.exit(2, f"E8a replay integrity error: {error}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
