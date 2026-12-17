"""CPU-only contracts for Phase 5.3; no experiment adapters are executed."""

import hashlib
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from itertools import product

import pytest

from src.core.experiment_config import ExperimentConfig


def test_default_configuration_preserves_legacy_path_and_disabled_improvements():
    config = ExperimentConfig()
    assert config.to_dict() == {
        "execution_path": "legacy",
        "run_kind": "formal",
        "reader": "legacy",
        "e1": "off",
        "e2": "off",
        "e3": "baseline",
        "e4": "full_page",
        "e5": "off",
        "e6": "off",
        "e7": "bm25",
        "e6_verifier": "local_llm",
        "observer_failure_policy": "stop",
    }


def test_coordinator_all_off_requires_explicit_reader_and_stays_distinct_from_legacy():
    config = ExperimentConfig(execution_path="coordinator", reader="text")
    assert config.execution_path == "coordinator"
    assert config != ExperimentConfig()
    with pytest.raises(ValueError, match="reader"):
        ExperimentConfig(execution_path="coordinator")


@pytest.mark.parametrize("reader", ["text", "image"])
@pytest.mark.parametrize("field,value", [
    ("e1", "observe"), ("e2", "automatic"), ("e3", "native_docling"),
    ("e3", "docling_tesseract_ocr"), ("e6", "observe"),
    ("e7", "dense_bge_m3"), ("e7", "hybrid_rrf"),
])
def test_each_control_can_be_enabled_without_other_improvements(reader, field, value):
    config = ExperimentConfig(execution_path="coordinator", reader=reader, **{field: value})
    assert config.to_dict()[field] == value
    assert config.e5 == "off"
    if field == "e2":
        assert config.e1 == config.e6 == "off"


def test_crops_work_with_forced_image_or_selective_routing():
    assert ExperimentConfig(execution_path="coordinator", reader="image", e4="crop_replacement")
    assert ExperimentConfig(
        execution_path="coordinator", reader="auto", e5="selective_text_first",
        e4="crop_replacement",
    )


@pytest.mark.parametrize("field,value", [
    ("e1", "observe"), ("e2", "automatic"), ("e3", "native_docling"),
    ("e3", "docling_tesseract_ocr"), ("e4", "crop_replacement"),
    ("e5", "selective_text_first"), ("e6", "observe"),
    ("e7", "dense_bge_m3"), ("e7", "hybrid_rrf"),
])
def test_legacy_rejects_every_improvement(field, value):
    with pytest.raises(ValueError, match="legacy"):
        ExperimentConfig(**{field: value})


@pytest.mark.parametrize("settings,reason", [
    ({"reader": "text", "e4": "crop_replacement"}, "E4"),
    ({"reader": "text", "e5": "selective_text_first"}, "E5"),
    ({"reader": "image", "e5": "selective_text_first"}, "E5"),
    ({"reader": "auto"}, "reader"),
    ({"reader": "image", "e4": "full_page_plus_crop"}, "e4"),
    ({"reader": "text", "e7": "hybrid_reranked"}, "e7"),
    ({"reader": "text", "e6": "observe", "e6_verifier": "deterministic_only"}, "diagnostic"),
    ({"reader": "text", "run_kind": "diagnostic", "e6_verifier": "deterministic_only"}, "E6"),
    ({"reader": "text", "e1": "observe", "observer_failure_policy": "continue_observers"},
     "diagnostic"),
    ({"reader": "text", "run_kind": "diagnostic",
      "observer_failure_policy": "continue_observers"}, "observer"),
])
def test_invalid_combinations_fail_explicitly(settings, reason):
    with pytest.raises(ValueError, match=reason):
        ExperimentConfig(execution_path="coordinator", **settings)


def test_diagnostic_observers_have_explicit_continuation_and_verifier_controls():
    config = ExperimentConfig(
        execution_path="coordinator", reader="image", run_kind="diagnostic", e6="observe",
        e6_verifier="deterministic_only", observer_failure_policy="continue_observers",
    )
    assert config.e6 == "observe"
    assert config.observer_failure_policy == "continue_observers"
    assert ExperimentConfig(run_kind="diagnostic").observer_failure_policy == "stop"


@pytest.mark.parametrize("value", [True, False, 1, None, [], {}, "ON", " observe "])
def test_controls_reject_coercion_and_noncanonical_values(value):
    with pytest.raises(ValueError, match="e1"):
        ExperimentConfig(e1=value)


def test_configuration_is_immutable():
    config = ExperimentConfig()
    with pytest.raises(FrozenInstanceError):
        config.e1 = "observe"


def test_all_240_compatible_coordinator_combinations_keep_controls_independent():
    for e1, e2, e3, e6, e7 in product(
        ("off", "observe"), ("off", "automatic"), ("baseline", "native_docling"),
        ("off", "observe"), ("bm25", "dense_bge_m3", "hybrid_rrf"),
    ):
        for reader, e5, e4 in (
            ("text", "off", "full_page"), ("image", "off", "full_page"),
            ("image", "off", "crop_replacement"),
            ("auto", "selective_text_first", "full_page"),
            ("auto", "selective_text_first", "crop_replacement"),
        ):
            config = ExperimentConfig(
                execution_path="coordinator", reader=reader,
                e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, e6=e6, e7=e7,
            )
            actual = (config.e1, config.e2, config.e3, config.e4, config.e5, config.e6, config.e7)
            assert actual == (
                e1, e2, e3, e4, e5, e6, e7,
            )


def test_mapping_and_json_resolve_the_same_defaults():
    assert ExperimentConfig.from_mapping({}) == ExperimentConfig()
    raw = '{"reader":"image","execution_path":"coordinator"}'
    assert ExperimentConfig.from_json(raw) == (
        ExperimentConfig(execution_path="coordinator", reader="image")
    )


@pytest.mark.parametrize("payload", [
    [], None, "text", {"E1": "observe"}, {"e1": True},
    {"scoring_key": "private.json"}, {"operands": ["correct_value"]},
    {"prompt": "changed"}, {"image_num_ctx": 4096}, {"reranker": True},
    {"docling_fallback": "baseline"}, {"e2_model": "cloud"},
])
def test_mapping_rejects_unknown_fields_scoring_operands_and_unapproved_overrides(payload):
    with pytest.raises(ValueError):
        ExperimentConfig.from_mapping(payload)


@pytest.mark.parametrize("payload", [
    "{", "[]", "null", '{"e1":"off","e1":"observe"}',
    '{"e1":NaN}', '{"e1":Infinity}', '{"e1":-Infinity}',
])
def test_json_rejects_ambiguous_or_malformed_inputs(payload):
    with pytest.raises(ValueError):
        ExperimentConfig.from_json(payload)


def test_record_is_canonical_roundtrippable_and_includes_effective_defaults():
    config = ExperimentConfig(execution_path="coordinator", reader="text", e2="automatic")
    record = config.record()
    effective = record["effective_configuration"]
    assert effective["schema_version"] == 1
    assert effective["controls"]["e1"] == "off"
    assert effective["controls"]["reader"] == "text"
    assert ExperimentConfig.from_mapping(effective["controls"]) == config
    canonical = json.dumps(effective, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert config.canonical_json() == canonical
    assert record["configuration_sha256"] == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert record["validation_status"] == "static_only"
    assert ExperimentConfig.from_json(json.dumps(config.to_dict(), indent=4)).record() == record
    record["effective_configuration"]["controls"]["e1"] = "observe"
    assert config.record()["effective_configuration"]["controls"]["e1"] == "off"


def test_digests_distinguish_execution_paths_modes_and_each_effective_switch():
    legacy = ExperimentConfig().record()["configuration_sha256"]
    control = ExperimentConfig(execution_path="coordinator", reader="image")
    variants = [control, ExperimentConfig(run_kind="diagnostic")]
    for field, value in (
        ("e1", "observe"), ("e2", "automatic"), ("e3", "native_docling"),
        ("e3", "docling_tesseract_ocr"), ("e4", "crop_replacement"), ("e6", "observe"),
        ("e7", "dense_bge_m3"), ("e7", "hybrid_rrf"),
    ):
        variants.append(ExperimentConfig(
            execution_path="coordinator", reader="image", **{field: value},
        ))
    variants.append(ExperimentConfig(
        execution_path="coordinator", reader="auto", e5="selective_text_first",
    ))
    variants.append(ExperimentConfig(execution_path="coordinator", reader="text"))
    digests = [legacy, *(config.record()["configuration_sha256"] for config in variants)]
    assert len(set(digests)) == len(digests)


def test_coordinator_policies_pin_selection_and_calculation_without_loading_adapters():
    config = ExperimentConfig(
        execution_path="coordinator", reader="auto", e1="observe", e2="automatic",
        e3="native_docling", e4="crop_replacement", e5="selective_text_first",
        e6="observe", e7="hybrid_rrf",
    )
    policies = config.record()["effective_configuration"]["policies"]
    assert policies["selection"] == {"ranked_pages": 5, "reader_pages": 3}
    assert policies["e2"]["proposal_model"] == "qwen3:4b"
    assert policies["e2"]["proposal_num_ctx"] == 8192
    assert policies["e2"]["operand_grounding"] == "exact_spans_in_hashed_selected_text"
    assert policies["e2"]["operations"] == ["difference", "pct_change", "ratio", "sum", "variance"]
    assert policies["e2"]["rounding"] == {"mode": "ROUND_HALF_UP", "decimal_places": 2}
    assert policies["e2"]["invalid_operands"] == "calculation_abstention"
    assert policies["e3_effect"] == "extraction_and_downstream_retrieval_and_qa"
    assert policies["e4"] == {
        "mode": "replacement", "fallback": "full_page_with_reason",
        "query_exercise": "record_actual_vision_use",
    }
    assert policies["e7"] == {"model": "bge-m3", "rrf_k": 60, "reranker": False}
    assert policies["observers"]["answer_action"] == "preserve"
    assert policies["observers"]["e6_modality"] == "text_only"
    assert policies["observers"]["missing_modality"] == "unassessable"


def test_static_record_lists_runtime_obligations_instead_of_claiming_readiness():
    control = ExperimentConfig(execution_path="coordinator", reader="text")
    required = control.record()["effective_configuration"]["runtime_requirements"]
    assert "reviewed_clean_commit" in required
    assert "approved_manifest_and_input_hashes" in required
    assert "model_digests_and_runtime_versions" in required
    assert "unique_valid_evidence_ids" in required
    assert "no_runtime_scoring_references" in required
    assert "verified_local_docling_artifacts" not in required
    assert "verified_local_bge_m3" not in required
    enhanced = ExperimentConfig(
        execution_path="coordinator", reader="image", e2="automatic",
        e3="native_docling", e7="dense_bge_m3",
    ).record()["effective_configuration"]["runtime_requirements"]
    assert "verified_local_docling_artifacts" in enhanced
    assert "verified_local_bge_m3" in enhanced
    assert "validated_automatic_operand_spans_units_periods" in enhanced
    assert "unchanged_legacy_requests_and_settings" in (
        ExperimentConfig().record()["effective_configuration"]["runtime_requirements"]
    )


def test_diagnostic_continuation_cannot_relax_nonobserver_failures_or_enter_formal_totals():
    diagnostic = ExperimentConfig(
        execution_path="coordinator", reader="text", e1="observe", run_kind="diagnostic",
        observer_failure_policy="continue_observers",
    )
    formal = ExperimentConfig(execution_path="coordinator", reader="text", e1="observe")
    policies = diagnostic.record()["effective_configuration"]["policies"]
    assert policies["failures"] == {
        "observer_execution": "continue_observers",
        "input_identity_privacy_configuration": "stop",
        "reader_calculator_execution": "stop",
        "retain_observer_errors_and_coverage": True,
    }
    assert policies["outputs"] == {
        "partition": "diagnostic", "summary_label": "diagnostic",
        "formal_aggregation": "reject",
    }
    assert diagnostic.output_root.name == "diagnostic"
    assert formal.output_root.name == "formal"
    assert diagnostic.output_root != formal.output_root
    assert formal.record()["effective_configuration"]["policies"]["outputs"][
        "formal_aggregation"
    ] == "require_complete_formal_run"
    assert ExperimentConfig().record()["effective_configuration"]["policies"][
        "legacy_settings"
    ] == "unchanged_legacy_cli"


def test_configuration_module_import_does_not_load_runtime_or_optional_dependencies():
    script = (
        "import sys; from src.core.experiment_config import ExperimentConfig; "
        "ExperimentConfig().record(); "
        "assert not any(n.startswith(('src.retrieval', 'src.finance', 'src.vision', "
        "'pymupdf', 'docling', 'torch')) for n in sys.modules)"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def run_config_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "src.core.experiment_config", *args],
        capture_output=True, text=True,
    )


def test_config_only_cli_defaults_and_flags_match_api_records():
    default = run_config_cli()
    assert default.returncode == 0, default.stderr
    assert json.loads(default.stdout) == ExperimentConfig().record()
    image = run_config_cli(
        "--execution-path", "coordinator", "--reader", "image", "--e4", "crop_replacement",
    )
    assert image.returncode == 0, image.stderr
    assert json.loads(image.stdout) == ExperimentConfig(
        execution_path="coordinator", reader="image", e4="crop_replacement",
    ).record()


def test_config_only_cli_reads_one_config_file_without_creating_run_outputs(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"execution_path":"coordinator","reader":"text"}', encoding="utf-8")
    result = run_config_cli("--config", str(path))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ExperimentConfig(
        execution_path="coordinator", reader="text",
    ).record()
    assert sorted(item.name for item in tmp_path.iterdir()) == ["config.json"]


@pytest.mark.parametrize("args,reason", [
    (["--execution-path", "coordinator", "--reader", "text", "--e4", "crop_replacement"], "E4"),
    (["--execution-path", "coordinator", "--reader", "image", "--e5", "selective_text_first"],
     "E5"),
    (["--e1", "observe"], "legacy"),
    (["--execution-path", "E0"], "invalid choice"),
    (["--e7", "hybrid_reranked"], "invalid choice"),
    (["--scoring-key", "private.json"], "unrecognized arguments"),
])
def test_cli_invalid_configurations_return_errors_without_a_record(args, reason):
    result = run_config_cli(*args)
    assert result.returncode == 2
    assert reason in result.stderr
    assert not result.stdout


def test_config_file_and_flags_cannot_silently_override_each_other(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{}", encoding="utf-8")
    result = run_config_cli("--config", str(path), "--e1", "off")
    assert result.returncode == 2
    assert "combine" in result.stderr


def test_cli_reports_missing_or_malformed_config_file(tmp_path):
    path = tmp_path / "config.json"
    missing = run_config_cli("--config", str(path))
    assert missing.returncode == 2
    path.write_text('{"e1":"off","e1":"observe"}', encoding="utf-8")
    duplicate = run_config_cli("--config", str(path))
    assert duplicate.returncode == 2
    assert "Duplicate" in duplicate.stderr
    assert not duplicate.stdout


@pytest.mark.parametrize("identical", [False, True], ids=["conflicting", "identical"])
@pytest.mark.parametrize("flag,first,second,base", [
    ("--execution-path", "legacy", "coordinator", ["--reader", "text"]),
    ("--run-kind", "diagnostic", "formal", ["--execution-path", "coordinator", "--reader", "text"]),
    ("--reader", "image", "text", ["--execution-path", "coordinator"]),
    ("--e1", "off", "observe", ["--execution-path", "coordinator", "--reader", "text"]),
    ("--e2", "off", "automatic", ["--execution-path", "coordinator", "--reader", "text"]),
    ("--e3", "baseline", "native_docling",
     ["--execution-path", "coordinator", "--reader", "text"]),
    ("--e4", "full_page", "crop_replacement",
     ["--execution-path", "coordinator", "--reader", "image"]),
    ("--e5", "off", "selective_text_first",
     ["--execution-path", "coordinator", "--reader", "auto"]),
    ("--e6", "off", "observe", ["--execution-path", "coordinator", "--reader", "text"]),
    ("--e7", "dense_bge_m3", "hybrid_rrf",
     ["--execution-path", "coordinator", "--reader", "text"]),
    ("--e6-verifier", "deterministic_only", "local_llm",
     ["--execution-path", "coordinator", "--reader", "text", "--run-kind", "diagnostic",
      "--e6", "observe"]),
    ("--observer-failure-policy", "stop", "continue_observers",
     ["--execution-path", "coordinator", "--reader", "text", "--run-kind", "diagnostic",
      "--e6", "observe"]),
])
def test_cli_rejects_duplicate_control_flags_even_when_values_match(flag, first, second, base,
                                                                 identical):
    result = run_config_cli(*base, flag, second if identical else first, flag, second)
    assert result.returncode == 2
    assert "Duplicate" in result.stderr
    assert flag in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("identical", [False, True], ids=["conflicting", "identical"])
def test_cli_rejects_duplicate_config_file_arguments(tmp_path, identical):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text('{"run_kind":"diagnostic"}', encoding="utf-8")
    second.write_text("{}", encoding="utf-8")
    result = run_config_cli("--config", str(second if identical else first),
                            "--config", str(second))
    assert result.returncode == 2
    assert "Duplicate" in result.stderr
    assert "--config" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("identical", [False, True], ids=["conflicting", "identical"])
@pytest.mark.parametrize("mixed", [False, True], ids=["equals", "mixed"])
def test_cli_rejects_duplicate_flags_with_equals_or_mixed_syntax(identical, mixed):
    first = "formal" if identical else "diagnostic"
    args = ["--run-kind", first] if mixed else [f"--run-kind={first}"]
    result = run_config_cli(*args, "--run-kind=formal")
    assert result.returncode == 2
    assert "Duplicate" in result.stderr
    assert "--run-kind" in result.stderr
    assert not result.stdout


def test_e3b_docling_tesseract_ocr_config_policies_digests_and_cli_parity():
    baseline = ExperimentConfig(execution_path="coordinator", reader="text", e3="baseline")
    native = ExperimentConfig(execution_path="coordinator", reader="text", e3="native_docling")
    e3b = ExperimentConfig(execution_path="coordinator", reader="text", e3="docling_tesseract_ocr")
    e3b_auto = ExperimentConfig(
        execution_path="coordinator",
        reader="auto",
        e5="selective_text_first",
        e3="docling_tesseract_ocr",
        e1="observe",
        e2="automatic",
        e4="crop_replacement",
        e6="observe",
        e7="hybrid_rrf",
    )
    assert e3b_auto.e3 == "docling_tesseract_ocr"

    # Regression guard: baseline and native_docling records remain untouched.
    native_eff = native.record()["effective_configuration"]
    assert native_eff["policies"]["e3_effect"] == "extraction_and_downstream_retrieval_and_qa"
    assert "e3_ocr" not in native_eff["policies"]
    assert "verified_local_tesseract_ocr" not in native_eff["runtime_requirements"]
    assert "verified_local_docling_artifacts" in native_eff["runtime_requirements"]

    e3b_rec = e3b.record()
    e3b_eff = e3b_rec["effective_configuration"]
    assert e3b_eff["policies"]["e3_effect"] == "extraction_and_downstream_retrieval_and_qa"
    assert e3b_eff["policies"]["e3_ocr"] == {
        "do_ocr": True,
        "engine": "tesseract_cli",
        "lang": ["eng"],
        "mode": "default",
        "scale": 3.0,
        "tableformer_mode": "accurate",
        "device": "cpu",
    }
    assert "verified_local_docling_artifacts" in e3b_eff["runtime_requirements"]
    assert "verified_local_tesseract_ocr" in e3b_eff["runtime_requirements"]

    digests = {
        baseline.record()["configuration_sha256"],
        native.record()["configuration_sha256"],
        e3b_rec["configuration_sha256"],
    }
    assert len(digests) == 3

    cli_res = run_config_cli(
        "--execution-path", "coordinator", "--reader", "text", "--e3", "docling_tesseract_ocr",
    )
    assert cli_res.returncode == 0, cli_res.stderr
    assert json.loads(cli_res.stdout) == e3b_rec

    dup_res = run_config_cli(
        "--execution-path", "coordinator", "--reader", "text",
        "--e3", "docling_tesseract_ocr", "--e3", "docling_tesseract_ocr",
    )
    assert dup_res.returncode == 2
    assert "Duplicate" in dup_res.stderr
