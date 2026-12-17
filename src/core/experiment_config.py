"""Phase 5.3 configuration only; deliberately not imported by legacy runners.

Static acceptance does not establish runtime readiness. Policies below are the
versioned contract for later adapters, not a claim those adapters enforce it yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.core.config import RESULTS_DIR

_CHOICES = {
    "execution_path": ("legacy", "coordinator"),
    "run_kind": ("formal", "diagnostic"),
    "reader": ("legacy", "text", "image", "auto"),
    "e1": ("off", "observe"),
    "e2": ("off", "automatic"),
    "e3": ("baseline", "native_docling"),
    "e4": ("full_page", "crop_replacement"),
    "e5": ("off", "selective_text_first"),
    "e6": ("off", "observe"),
    "e7": ("bm25", "dense_bge_m3", "hybrid_rrf"),
    "e6_verifier": ("local_llm", "deterministic_only"),
    "observer_failure_policy": ("stop", "continue_observers"),
    "e8a": (
        "off",
        "deterministic_complete",
        "v3a_explicit",
        "v3b_bracket_dollar",
        "v3c_contextual",
        "v3bc_bracket_and_contextual",
    ),
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Independent experiment controls; defaults describe the legacy bypass."""

    execution_path: str = "legacy"
    run_kind: str = "formal"
    reader: str = "legacy"
    e1: str = "off"
    e2: str = "off"
    e3: str = "baseline"
    e4: str = "full_page"
    e5: str = "off"
    e6: str = "off"
    e7: str = "bm25"
    e6_verifier: str = "local_llm"
    observer_failure_policy: str = "stop"
    e8a: str = "off"

    def __post_init__(self) -> None:
        for name, choices in _CHOICES.items():
            value = getattr(self, name)
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{name} must be one of {choices}; found {value!r}.")

        if self.execution_path == "legacy":
            baseline = {
                "e1": "off", "e2": "off", "e3": "baseline", "e4": "full_page",
                "e5": "off", "e6": "off", "e7": "bm25", "e8a": "off",
            }
            if any(getattr(self, key) != value for key, value in baseline.items()):
                raise ValueError("legacy execution requires all E1–E8a improvements disabled.")
            if self.reader != "legacy":
                raise ValueError("legacy reader settings belong to the unchanged legacy CLI.")
        elif self.e5 == "selective_text_first":
            if self.reader != "auto":
                raise ValueError("E5 requires reader='auto'; a forced reader contradicts routing.")
        elif self.reader not in ("text", "image"):
            raise ValueError("coordinator with E5 off requires reader='text' or 'image'.")

        if self.e4 == "crop_replacement" and self.reader == "text":
            raise ValueError("E4 crop replacement requires image reading or E5 selective routing.")
        if self.e6_verifier == "deterministic_only":
            if self.run_kind != "diagnostic":
                raise ValueError("deterministic_only verification requires a diagnostic run.")
            if self.e6 != "observe":
                raise ValueError("deterministic_only requires E6 observe; it is not E6 off.")
        if self.observer_failure_policy == "continue_observers":
            if self.run_kind != "diagnostic":
                raise ValueError("continuing after observer failure requires a diagnostic run.")
            if self.e1 != "observe" and self.e6 != "observe":
                raise ValueError("continue_observers requires an enabled E1 or E6 observer.")

        if self.e8a != "off":
            required_p3 = {
                "execution_path": "coordinator",
                "run_kind": "formal",
                "reader": "auto",
                "e1": "observe",
                "e2": "off",
                "e3": "baseline",
                "e4": "full_page",
                "e5": "selective_text_first",
                "e6": "observe",
                "e6_verifier": "local_llm",
                "e7": "hybrid_rrf",
                "observer_failure_policy": "stop",
            }
            mismatched = {
                k: (getattr(self, k), v)
                for k, v in required_p3.items()
                if getattr(self, k) != v
            }
            if mismatched:
                raise ValueError(
                    f"E8a {self.e8a} requires formal coordinator P3 settings "
                    f"(mismatched: {mismatched})."
                )

    def to_dict(self) -> dict[str, str]:
        """Return a detached JSON-compatible configuration.

        Omits ``e8a`` when ``off`` so canonical JSON and configuration digests for
        all disabled configurations remain byte-identical to Phase 5.3/6.
        """
        data = asdict(self)
        if data.get("e8a") == "off":
            data.pop("e8a", None)
        return data

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> ExperimentConfig:
        """Parse only approved controls; never coerce values or discard typos."""
        if not isinstance(values, Mapping):
            raise ValueError("Experiment configuration must be an object.")
        unknown = values.keys() - _CHOICES.keys()
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(map(str, unknown))}.")
        return cls(**values)

    @classmethod
    def from_json(cls, raw: str) -> ExperimentConfig:
        """Parse JSON with duplicate fields and non-finite numbers forbidden."""
        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate configuration field: {key}.")
                result[key] = value
            return result

        def reject_constant(value: str) -> None:
            raise ValueError(f"Non-finite JSON value: {value}.")

        return cls.from_mapping(json.loads(
            raw, object_pairs_hook=unique_object, parse_constant=reject_constant,
        ))

    @property
    def output_root(self) -> Path:
        """Prospective output root; does not create folders or alter old runners."""
        return RESULTS_DIR / self.run_kind

    def _effective_configuration(self) -> dict[str, Any]:
        requirements = [
            "reviewed_clean_commit", "approved_manifest_and_input_hashes",
            "model_digests_and_runtime_versions", "prompt_hashes",
            "unique_valid_evidence_ids", "no_runtime_scoring_references",
        ]
        policies: dict[str, Any] = {
            "failures": {
                "observer_execution": self.observer_failure_policy,
                "input_identity_privacy_configuration": "stop",
                "reader_calculator_execution": "stop",
                "retain_observer_errors_and_coverage": True,
            },
            "outputs": {
                "partition": self.run_kind,
                "summary_label": self.run_kind,
                "formal_aggregation": (
                    "reject" if self.run_kind == "diagnostic" else "require_complete_formal_run"
                ),
            },
        }
        if self.execution_path == "legacy":
            policies["legacy_settings"] = "unchanged_legacy_cli"
            requirements.append("unchanged_legacy_requests_and_settings")
        else:
            policies.update({
                "selection": {"ranked_pages": 5, "reader_pages": 3},
                "readers": {
                    "text": {"model": "qwen3:4b", "num_ctx": 8192},
                    "image": {"model": "qwen2.5vl:3b", "num_ctx": 16384, "dpi": 160},
                },
            })
            if self.e2 == "automatic":
                policies["e2"] = {
                    "proposal_model": "qwen3:4b", "proposal_num_ctx": 8192,
                    "operand_grounding": "exact_spans_in_hashed_selected_text",
                    "operations": ["difference", "pct_change", "ratio", "sum", "variance"],
                    "rounding": {"mode": "ROUND_HALF_UP", "decimal_places": 2},
                    "arithmetic_policy": "finance_calculator_defaults_v1",
                    "invalid_operands": "calculation_abstention",
                    "valid_calculation": "final_answer_preserve_reader",
                    "non_calculation": "retain_reader_answer",
                }
                requirements.append("validated_automatic_operand_spans_units_periods")
            if self.e3 == "native_docling":
                policies["e3_effect"] = "extraction_and_downstream_retrieval_and_qa"
                requirements.append("verified_local_docling_artifacts")
            if self.e4 == "crop_replacement":
                policies["e4"] = {
                    "mode": "replacement", "fallback": "full_page_with_reason",
                    "query_exercise": "record_actual_vision_use",
                }
            if self.e1 == "observe" or self.e6 == "observe":
                policies["observers"] = {
                    "answer_action": "preserve", "subjects": "reader_and_e2_candidate_separately",
                    "e6_modality": "text_only", "missing_modality": "unassessable",
                }
                if self.e6 == "observe" and self.e6_verifier == "local_llm":
                    policies["observers"]["e6_model"] = "qwen3:4b"
                    policies["observers"]["e6_num_ctx"] = 8192
            if self.e7 != "bm25":
                policies["e7"] = {"model": "bge-m3", "rrf_k": 60, "reranker": False}
                requirements.append("verified_local_bge_m3")
            if self.e8a == "deterministic_complete":
                policies["e8a"] = {
                    "mode": "deterministic_complete",
                    "rule_version": "e8a_v1",
                    "placement": "inline",
                    "scope": "answered_direct_text_reads_only",
                    "e6_subject": "delivered_subject_once",
                }
                requirements.append("verified_reader_visible_prompt_and_evidence_hashes")
            elif self.e8a == "v3a_explicit":
                policies["e8a"] = {
                    "mode": "v3a_explicit",
                    "rule_version": "e8a_v3a",
                    "placement": "inline",
                    "scope": "answered_direct_text_reads_only",
                    "e6_subject": "delivered_subject_once",
                    "table_reconstruction": True,
                    "dollar_anchor_inheritance": False,
                }
                requirements.append("verified_reader_visible_prompt_and_evidence_hashes")
            elif self.e8a == "v3b_bracket_dollar":
                policies["e8a"] = {
                    "mode": "v3b_bracket_dollar",
                    "rule_version": "e8a_v3b",
                    "placement": "inline",
                    "scope": "answered_direct_text_reads_only",
                    "e6_subject": "delivered_subject_once",
                    "table_reconstruction": True,
                    "dollar_anchor_inheritance": True,
                }
                requirements.append("verified_reader_visible_prompt_and_evidence_hashes")
            elif self.e8a == "v3c_contextual":
                policies["e8a"] = {
                    "mode": "v3c_contextual",
                    "rule_version": "e8a_v3c",
                    "placement": "inline",
                    "scope": "answered_direct_text_reads_only",
                    "e6_subject": "delivered_subject_once",
                    "table_reconstruction": True,
                    "dollar_anchor_inheritance": False,
                    "contextual_inheritance": True,
                }
                requirements.append("verified_reader_visible_prompt_and_evidence_hashes")
            elif self.e8a == "v3bc_bracket_and_contextual":
                policies["e8a"] = {
                    "mode": "v3bc_bracket_and_contextual",
                    "rule_version": "e8a_v3bc",
                    "placement": "inline",
                    "scope": "answered_direct_text_reads_only",
                    "e6_subject": "delivered_subject_once",
                    "table_reconstruction": True,
                    "dollar_anchor_inheritance": True,
                    "contextual_inheritance": True,
                }
                requirements.append("verified_reader_visible_prompt_and_evidence_hashes")
        return {
            "schema_version": 1, "controls": self.to_dict(),
            "policies": policies, "runtime_requirements": requirements,
        }

    def canonical_json(self) -> str:
        """Serialize effective defaults and policies, independent of input ordering."""
        return json.dumps(
            self._effective_configuration(), sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        )

    def record(self) -> dict[str, Any]:
        """Return reproducible metadata, explicitly labelled as statically validated."""
        canonical = self.canonical_json()
        return {
            "effective_configuration": json.loads(canonical),
            "configuration_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            "validation_status": "static_only",
        }


class _StoreOnce(argparse.Action):
    """Reject repeated configuration options instead of overwriting their values."""

    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: str | None = None) -> None:
        # SUPPRESS leaves attributes absent until their first explicit occurrence.
        if hasattr(namespace, self.dest):
            raise argparse.ArgumentError(self, "Duplicate configuration flag.")
        setattr(namespace, self.dest, values)


def main(argv: Sequence[str] | None = None) -> int:
    """Validate and print configuration metadata only; never execute a run."""
    parser = argparse.ArgumentParser(
        description="Validate Phase 5.3 configuration only (no models or benchmark execution).",
        argument_default=argparse.SUPPRESS,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config", type=Path, action=_StoreOnce,
        help="JSON controls file; use instead of flags.",
    )
    for name, choices in _CHOICES.items():
        parser.add_argument(f"--{name.replace('_', '-')}", choices=choices, action=_StoreOnce)
    values = vars(parser.parse_args(argv))
    path = values.pop("config", None)
    if path is not None and values:
        parser.error("Cannot combine --config with control flags.")
    try:
        config = (
            ExperimentConfig.from_json(path.read_text(encoding="utf-8"))
            if path is not None else ExperimentConfig.from_mapping(values)
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(config.record(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
