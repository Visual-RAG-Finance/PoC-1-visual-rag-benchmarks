# Phase 5.3 — Independent feature configuration

This phase adds a standalone configuration contract in
`src/core/experiment_config.py`. It validates choices and records their effective
defaults and policies. It does not execute the coordinator, dispatch to a runner,
read datasets, contact Ollama, or load optional model/extraction libraries.
The existing benchmark and experiment entrypoints do not consume these controls.

The requirements below capture the approved Phase 5.2 integration design's
configuration contract for Phase 5.3. Teammates can use this document and the
repository code without a separate local handoff file.
The feature branch starts at `ff958905a1c069c9e3daa01c6c473d5c966f2960`, the same
commit as the design audit; there were no intervening main changes at creation.

## Execution paths and defaults

An empty configuration represents the **legacy bypass**: formal, all improvements
disabled, stop on failure, with `reader=legacy`. The reader sentinel delegates
actual answer mode, context, prompts and selection to the unchanged legacy CLI.
It does not relabel legacy automatic routing as E5 or replace the legacy image
context default of 8192 with the development E0 run's explicitly chosen 16384.
This module rejects legacy reader/settings overrides and all enabled improvements.

A **coordinator control** explicitly sets `execution_path=coordinator` and
`reader=text` or `image`, with E1–E7 disabled. It remains a coordinator control;
the later dispatcher must not redirect it to legacy. With E5 enabled, use
`reader=auto`. Historical E0 is frozen evidence at `6f98361`, not a selectable mode
or a score inherited by either execution path.

## Controls

All inputs are canonical, case-sensitive strings. Omitted fields receive defaults.

| Field | Default | Other values / constraint |
| --- | --- | --- |
| `execution_path` | `legacy` | `coordinator` |
| `run_kind` | `formal` | `diagnostic` |
| `reader` | `legacy` | Coordinator: `text`, `image`; `auto` requires E5 |
| `e1` | `off` | `observe`, independently |
| `e2` | `off` | `automatic`, independently of E1/E6 |
| `e3` | `baseline` | `native_docling`, affects extraction and downstream retrieval/QA |
| `e4` | `full_page` | `crop_replacement`, requires image reader or E5 |
| `e5` | `off` | `selective_text_first`, requires `reader=auto` |
| `e6` | `off` | `observe`, independently |
| `e7` | `bm25` | `dense_bge_m3`, `hybrid_rrf`; no reranker |
| `e6_verifier` | `local_llm` | `deterministic_only` requires diagnostic + E6 observe |
| `observer_failure_policy` | `stop` | `continue_observers` requires diagnostic + E1 or E6 observe |

E4 rejects forced text even in diagnostic mode. Full-page-plus-crop, silent Docling
fallback, scoring references, manual operands and unapproved setting overrides
have no accepted configuration fields. Unknown fields, booleans, duplicate JSON
keys, non-finite numbers and malformed JSON fail explicitly.

## Configuration-only usage

These commands validate and print metadata; they do not run experiments. Use the
repository virtual environment's `python` (e.g., `.venv/bin/python` on
Linux/macOS or `.venv\Scripts\python.exe` on Windows).

```sh
# Valid: legacy defaults
python -m src.core.experiment_config

# Valid: distinct coordinator all-off control
python -m src.core.experiment_config --execution-path coordinator --reader text

# Valid: E4 independently of E5
python -m src.core.experiment_config --execution-path coordinator --reader image --e4 crop_replacement

# Valid: independent E2 + E6, diagnostic observer continuation
python -m src.core.experiment_config --execution-path coordinator --reader text --e2 automatic --e6 observe --run-kind diagnostic --observer-failure-policy continue_observers

# Invalid: E4 cannot affect a forced text reader
python -m src.core.experiment_config --execution-path coordinator --reader text --e4 crop_replacement

# Invalid: E5 contradicts a forced reader
python -m src.core.experiment_config --execution-path coordinator --reader image --e5 selective_text_first

# Invalid: improvements on legacy execution
python -m src.core.experiment_config --e1 observe
```

Alternatively use `--config path/to/config.json` with a flat object of the fields
above. File input and control flags cannot be combined. Each configuration flag,
including `--config`, may appear only once, even when repeated values are identical.
This applies to both `--flag value` and `--flag=value` syntax. Invalid CLI inputs
exit 2 and emit no configuration record. The Python API provides `ExperimentConfig`,
`from_mapping`, `from_json`, `to_dict`, `canonical_json`, `record` and `output_root`.
Instances are frozen; returned dictionaries are detached copies.

## Recording and reproducibility

`record()` contains `effective_configuration`, `configuration_sha256`, and
`validation_status=static_only`. The effective configuration includes schema
version 1, every resolved control, applicable fixed policies and pending runtime
requirements. SHA-256 covers its UTF-8 canonical JSON: sorted keys, compact
separators, ASCII escaping and no non-finite numbers. Input field ordering and
whitespace do not affect the digest. Changes to execution path, run kind, controls
or recorded policies do. To reconstruct controls from a record, pass
`record["effective_configuration"]["controls"]` to `from_mapping`.

Coordinator policy records pin five ranks / first three reader pages, local
Qwen readers (text 8192; image 16384 at 160 DPI), E2 proposal `qwen3:4b` at 8192,
textual-span grounding, and the existing calculator's five-operation allowlist.
The fixed arithmetic policy adopts existing calculator defaults: two decimal
places and `ROUND_HALF_UP`; it has no per-case override. Phase 5.4 must enforce
this policy and record actual requests, formulas, units, periods and results.
The config neither proposes operands nor performs arithmetic.

Formal and diagnostic policies declare separate prospective roots
`RESULTS_DIR/formal` and `RESULTS_DIR/diagnostic` and matching summary labels.
Diagnostic continuation applies only to E1/E6 execution failures, retaining errors
and coverage; input/privacy/configuration and reader/calculator failures still
stop. Deterministic E6 diagnostics remain E6-enabled. Diagnostic inputs must be
rejected from formal totals; formal evidence must be complete. These are recorded
obligations for later execution/aggregation, not new runner behavior in this phase.

## Verification and review limits

`tests/test_experiment_config.py` tests defaults, both all-off paths, independent
controls, all 240 compatible formal coordinator switch combinations, invalid
dependencies, parser failures, diagnostic policies, canonical records and the
configuration-only CLI. Import isolation checks that configuration recording
does not import retrieval, finance, vision, PyMuPDF, Docling or Torch.

Backward compatibility here means the old entrypoints and modules are unchanged
and their CPU tests continue to pass. It does not establish coordinator-vs-legacy
runtime equivalence, overhead, model availability or benchmark accuracy.

Before later execution, validate the reviewed clean commit, approved input and
OCR hashes, model digests/artifacts, versions, prompt hashes and evidence identities.
E3 requires verified local Docling; dense/hybrid E7 requires verified local BGE-M3.
E2 still needs automatic proposal and span/unit/period validation. E6 still needs
the approved modality-aware observation adapter. Separate execution/answer/
calculation/verification statuses, error retention and formal aggregation guards
remain runner/adapter work. The configuration digest supplements, rather than
replaces, full RunContext provenance and saved request/response evidence.

The connected Jira site's SCRUM-198–201 keys resolved to unrelated service-work
issues on 16 December 2026. No Jira changes were made. Confirm the intended site
before syncing project status. Local Docling/BGE-M3 artifact and version availability,
and coordinator runtime readiness, remain unverified; no dataset or local model
checks were attempted.
