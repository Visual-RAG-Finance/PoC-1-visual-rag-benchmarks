# Project Structure & Responsibility Guide

This repository hosts **PoC 1 — Visual Reading & Full-PDF Page Retrieval Benchmarks** (`SCRUM-195`). It evaluates where `PyMuPDF` + `Docling TableFormer` + `Tesseract OCR` paired with text-only `Qwen3` (`4b`/`8b`) works cleanly on English financial PDFs, versus where cropped or full-page images sent to `Qwen2.5-VL` (`3b`/`7b`) are required.

The repository layout follows the same `src/` / `data/` / `docs/` / `results/` / `tests/` convention as PoC 3 (`poc-vision-rag`) so teammates can switch between PoCs without re-learning where code, manifests, or outputs live.

---

## Folder Tree

```text
PoC-1-visual-rag-benchmarks/
├── .gitattributes
├── .gitignore
├── AGENTS.md                            # Shared team & AI agent context, rules, Jira status & pipeline ownership
├── pyproject.toml                       # Project metadata, ruff lint rules, pytest config
├── README.md                            # Setup, approved benchmark run workflow & PR rules
├── requirements.txt                     # Runtime dependency (PyMuPDF)
├── requirements-dev.txt                 # Dev/test dependencies (pytest)
├── run_benchmark.py                     # Root CLI shim -> src.evaluation.benchmark:main
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py                    # Canonical repo paths, suite map, OCR SHA-256, sha256()
│   ├── indexing/                        # Offline PDF prep, crops, tilted scan & Docling extraction
│   │   ├── __init__.py
│   │   ├── prepare_case.py              # Render page PNG + table/chart crop from a case JSON
│   │   ├── make_tilted_scan.py          # Generate synthetic tilted image-only scan PDF
│   │   └── extract_docling.py           # Extract digital PDF pages to Markdown via Docling TableFormer
│   ├── retrieval/                       # Full-PDF indexing, search, routing & citation verification
│   │   ├── __init__.py
│   │   └── page_retrieval.py            # PyMuPDF/Tesseract FTS5 BM25 + Ollama text/VLM routing
│   └── evaluation/                      # Benchmark entrypoints & holdout evaluation
│       ├── __init__.py
│       ├── benchmark.py                 # Clean-checkout, checksum-verified runner writing to results/
│       └── holdout_retest.py            # Legacy page-given retest runner (2 holdout cases)
├── data/
│   ├── cases/                           # 8 single-case edge-case manifests (*-case.json)
│   │   └── storage/                     # (gitignored) Local PDFs, PNG crops, docling.md/.json outputs
│   ├── suites/                          # Full-PDF benchmark manifests
│   │   ├── pilot.json                   # 4-PDF / 4-question pilot suite
│   │   └── regression.json              # 4-PDF / 4-question regression suite
│   ├── holdout/                         # Legacy page-given holdout manifest
│   │   ├── cases.json                   # 2 holdout sources / 6 page-given questions
│   │   ├── source-pdfs/                 # (gitignored) Holdout PDFs
│   │   └── tessdata/                    # (gitignored) Holdout Tesseract eng.traineddata
│   ├── pdfs/                            # Local source PDFs (*.pdf gitignored; .gitkeep tracked)
│   ├── pilot/                           # (gitignored) Pilot pack source-pdfs/ & tessdata/
│   └── regression/                      # (gitignored) Regression pack source-pdfs/ & tessdata/
├── docs/
│   ├── HEM-AGENT-PROMPT.md              # Agent instructions for running reviewed-commit benchmarks
│   └── PROJECT_STRUCTURE.md             # This architecture & teammate contribution guide
├── results/
│   └── .gitkeep                         # Benchmark run folders written here (outputs gitignored)
└── tests/
    ├── test_visual_docling_extract.py   # Unit tests for Docling extraction script
    ├── test_visual_holdout_retest.py    # Unit tests for holdout scan retry & verification logic
    └── test_visual_page_retrieval.py    # Unit tests for citations, FTS5 ranking, scan units & paths
```

---

## Folder Responsibilities

| Folder / File | Responsibility | Tracked in Git? |
| --- | --- | --- |
| `AGENTS.md` | Shared teammate & AI-agent context: PoC 1 mission, Eraser pipeline ownership, Jira status (`SCRUM-198`–`201`), and non-negotiable rules. | Yes |
| `run_benchmark.py` | Thin root CLI entrypoint forwarding directly to `src.evaluation.benchmark`. Keeps root invocations simple. | Yes |
| `src/core/` | Shared repository path constants (`ROOT`, `DATA_DIR`, `CASES_DIR`, `SUITES_DIR`, `HOLDOUT_DIR`, `RESULTS_DIR`), suite registry, and checksum helpers. | Yes |
| `src/indexing/` | Offline per-case preparation: rendering page/crop PNGs, generating the tilted scan fixture, and extracting digital PDFs with Docling TableFormer. | Yes |
| `src/retrieval/` | Full-PDF retrieval and grounded QA: PyMuPDF text extraction, Tesseract OCR fallback, SQLite FTS5 BM25 ranking, text-vs-VLM routing, and strict citation/unit verification. | Yes |
| `src/evaluation/` | Benchmark orchestration (`benchmark.py`) and legacy page-given holdout retesting (`holdout_retest.py`). | Yes |
| `data/cases/` | Single-case manifests (`*-case.json`) describing PDF hashes, target pages, crop coordinates, and scan metadata. | Yes (`*.json` only; `storage/` ignored) |
| `data/suites/` | Full-PDF multi-document benchmark suites (`pilot.json`, `regression.json`) with document SHA-256s and questions. | Yes |
| `data/holdout/` | Legacy page-given holdout manifest (`cases.json`). | Yes (`cases.json` only; PDFs/OCR ignored) |
| `data/pdfs/` | Seven shared source PDFs tracked with Git LFS. The pilot and regression runners use the separate input packs listed below. | Git LFS pointers and PDF objects |
| `data/pilot/`, `data/regression/` | Runtime dataset packs (`source-pdfs/` and `tessdata/eng.traineddata`) required when running `run_benchmark.py`. | No (gitignored) |
| `docs/` | Operator/agent instructions (`HEM-AGENT-PROMPT.md`), architecture guides, and future PoC findings reports. | Yes |
| `results/` | Timestamped benchmark run directories (`run.json`, `runner.log`, `responses.jsonl`) created by `src.evaluation.benchmark`. | `.gitkeep` only (`results/*` ignored) |
| `tests/` | Fast, CPU-only `pytest` suite (mocked Ollama/Docling) verifying retrieval, validation, extraction, and repo paths. | Yes |

---

## Module Breakdown (`src/`) & Jira Mapping

| Module | Jira Task | Responsibility | Key Inputs & Outputs | CLI Invocation |
| --- | --- | --- | --- | --- |
| `src/core/config.py` | Shared | Single source of truth for directory paths, `SUITES` map, `OCR_SHA256`, and `sha256()`. | Imported by `src.evaluation.benchmark` and `tests/`. | — |
| `src/indexing/prepare_case.py` | `SCRUM-198` | Verifies source PDF SHA-256 and renders full-page + cropped PNGs (`table-crop.png` / `chart-crop.png`). | Reads `data/cases/<case>.json` + `data/cases/storage/<pdf>`; writes PNGs into `data/cases/storage/<case_id>/`. | `python -m src.indexing.prepare_case data/cases/<case>.json` |
| `src/indexing/make_tilted_scan.py` | `SCRUM-198` | Builds the controlled 5-degree clockwise tilted image-only PDF fixture from the clean MDF scan and verifies output SHA-256. | Reads `data/cases/mdf-fy2024-tilted-scan-case.json` + clean PDF; writes `data/cases/storage/mdf-fy2024-tilted-scan.pdf`. | `python -m src.indexing.make_tilted_scan data/cases/mdf-fy2024-tilted-scan-case.json` |
| `src/indexing/extract_docling.py` | `SCRUM-199` | Runs Docling TableFormer (`ACCURATE`, CPU, `do_ocr=False`) on digital case PDFs to produce Markdown evidence + metadata hash. | Reads `data/cases/*-case.json` (non-scan cases); writes `docling.md` + `docling.json` under `data/cases/storage/<case_id>/`. | `python -m src.indexing.extract_docling [cases...]` |
| `src/retrieval/page_retrieval.py` | `SCRUM-199` / `SCRUM-200` | Indexes PDFs into in-memory SQLite FTS5 (PyMuPDF text + Tesseract OCR fallback), ranks candidate pages via BM25 + statement heading boost, routes text to `qwen3:4b` and image/scan pages to `qwen2.5vl:3b`, and enforces citation & scan-unit checks. | Reads suite manifest + `--input-dir` (`source-pdfs/`, `tessdata/`); writes JSONL records (`index` + per-case `query` results). | `python -m src.retrieval.page_retrieval --manifest ... --input-dir ... --output ...` |
| `src/evaluation/benchmark.py` | `SCRUM-195` | Enforces clean git checkout, exact 40-char HEAD commit SHA, and PDF/Tesseract SHA-256 verification before invoking `page_retrieval.py`. | Reads `data/suites/<suite>.json` + `--input-dir`; creates `results/<timestamp>-<suite>-*/{run.json, runner.log, responses.jsonl}`. | `python run_benchmark.py --commit <SHA> --suite pilot --input-dir data/pilot` (or `python -m src.evaluation.benchmark ...`) |
| `src/evaluation/holdout_retest.py` | `SCRUM-200` | Legacy page-given retest runner for `cambodia-health-budget-variance` (verified PDF cell arithmetic) and `cambodia-scan-ending-cash` (OCR unit header check + VLM crop retry). | Reads `data/holdout/cases.json` + `--input-dir`; writes JSONL to `--output`. | `python -m src.evaluation.holdout_retest --manifest data/holdout/cases.json --input-dir data/holdout --output results/holdout.jsonl` |

---

## Pipeline Scope (Where PoC 1 Fits in the Team Architecture)

Across the team's two architecture flows (see [AGENTS.md](../AGENTS.md#2-where-poc-1-fits-in-the-team-architecture-eraser-flows) for the full breakdown):
- **Ingestion Flow (`RQ Worker`):** PoC 1 owns **Step 1** (`PyMuPDF: pages, scan check, PNGs`), **Step 2** (`Docling, Tesseract: layout, OCR`), and **Step 4** (`VLM: describe figures` / crop reading). Chunking + `BGE-M3` belong to PoC 2.
- **Grounded QA & Citation Verification Flow:** PoC 1 owns the **Text (`Qwen3`) vs. Vision (`Qwen2.5-VL`) routing decision** (`9b -> 10`) and **citation/abstention/unit verification** (`11`). Dense/hybrid retrieval + `bge-reranker-v2-m3` (`4 -> 8`) belong to PoC 2 (stubbed with SQLite FTS5 in `src/retrieval/page_retrieval.py` only to benchmark full PDFs end-to-end).

---

## End-to-End Flow

```mermaid
flowchart LR
    PDFs["Source PDFs & tessdata"] --> Index["src/indexing/* (Crops, Tilted Scan, Docling)"]
    Manifests["data/suites/*.json & data/cases/*.json"] --> Runner["run_benchmark.py -> src/evaluation/benchmark.py"]
    PDFs --> Runner
    Runner --> Retrieval["src/retrieval/page_retrieval.py (FTS5 BM25 + OCR)"]
    Retrieval -->|"route = text"| Qwen3["Local Ollama qwen3:4b"]
    Retrieval -->|"route = image"| QwenVL["Local Ollama qwen2.5vl:3b"]
    Qwen3 --> Results["results/<run-id>/{run.json, runner.log, responses.jsonl}"]
    QwenVL --> Results
    Results --> Review["Results PR -> evidence/<run-id>/ for scoring"]
```

---

## How to Continue Implementation (Where to Put New Work)

Use this guide when extending PoC 1:

1. **Add a new single-page or multi-page edge case (`SCRUM-198`):**
   - Create `data/cases/<slug>-case.json` following existing manifests (e.g., `data/cases/apple-fy2024-case.json`).
   - Keep `"source_file": "storage/<filename>.pdf"` so PDFs and outputs stay inside the gitignored `data/cases/storage/` directory.
   - Generate crops with `python -m src.indexing.prepare_case data/cases/<slug>-case.json`.

2. **Add or update a full-PDF benchmark suite:**
   - Add or edit a JSON manifest under `data/suites/` with `documents` (including `sha256`) and `questions`.
   - Register any new suite key in `SUITES` inside `src/core/config.py`.
   - Add unit tests in `tests/test_visual_page_retrieval.py` covering any new `scan_units` or routing rules.

3. **Improve retrieval, OCR fallback, or text-vs-VLM routing (`SCRUM-199` / `SCRUM-200`):**
   - Edit `src/retrieval/page_retrieval.py` (e.g., `match_query`, `index_pdfs`, `rank`, `evidence_for`, `ask`, `verify_scan_amount`).
   - Add deterministic unit tests (using in-memory SQLite and `monkeypatch` for Ollama `post_chat`) in `tests/test_visual_page_retrieval.py`.

4. **Extend benchmark orchestration or result metadata:**
   - Edit `src/evaluation/benchmark.py` and keep `run_benchmark.py` as a thin shim so both `python run_benchmark.py` and `python -m src.evaluation.benchmark` behave identically.
   - Put shared path constants or checksum helpers in `src/core/config.py`.
   - *Implementation note:* `src/indexing/extract_docling.py` resolves `data/cases` directly via `Path(__file__).resolve().parents[2]` instead of importing `src.core.config`, so it remains runnable both via `python -m src.indexing.extract_docling` and directly via `python src/indexing/extract_docling.py` / `runpy.run_path`.

5. **Publish PoC 1 findings & routing verdict (`SCRUM-201`):**
   - Place the final synthesis report (e.g., `visual-findings.md` or `docs/visual-findings.md`) alongside `docs/` or at the repo root (mirroring `vision-first-findings.md` in PoC 3).

---

## Git & Benchmark Hygiene Rules

- **Never commit large binaries or private keys:** `.gitignore` excludes `*.pdf`, `*.traineddata`, `*.gguf`, `*.safetensors`, `*.zip`, `/data/pilot/`, `/data/regression/`, `/data/cases/storage/`, `/results/*`, `scoring.json`, and `*-Scoring.md`.
- **Clean-checkout requirement:** `run_benchmark.py` refuses to run if `git status --porcelain --untracked-files=all` is non-empty or if `HEAD` does not match `--commit`. Always commit and push code changes on a branch/PR first before running an approved benchmark.
- **Submitting evidence:** Per `README.md` and `docs/HEM-AGENT-PROMPT.md`, copy the run's `run.json`, `runner.log`, and `responses.jsonl` from `results/<run-id>/` into `evidence/<run-id>/` on a dedicated results PR.

---

## Pre-PR Verification Checklist

Run these checks locally before opening a PR:

```powershell
# 1. Run all CPU-only unit tests (no Ollama or source PDFs required)
python -m pytest -q

# 2. Smoke-check CLI entrypoints
python run_benchmark.py --help
python -m src.evaluation.benchmark --help
python -m src.retrieval.page_retrieval --help
python -m src.indexing.prepare_case --help

# 3. Verify no PDFs, local datasets, or run artifacts are staged
git status -s
```

## Run requests and evidence checks

### Shared capstone suite

Reviewed outputs are in [CAPSTONE_SHARED_RESULTS.md](CAPSTONE_SHARED_RESULTS.md), `docs/evidence/capstone-case-scores.csv`, and `docs/evidence/capstone-review-summary.json`. They back Pair A's measured cells in `data/CAPSTONE_CROSS_STORY_COMPARISON.md` and keep source/run IDs, scoring judgments, context settings, resource scope, and excluded diagnostics explicit. They are offline reports, not runtime inputs. [PAIR_B_RESULTS_REVIEW.md](PAIR_B_RESULTS_REVIEW.md), `docs/evidence/pair-b-page-metrics.csv`, and `docs/evidence/pair-b-review-summary.json` back Pair B's page-based retrieval cells from pinned external evidence, with run-code provenance qualified. Pair C's submitted results remain pending independent evidence/rubric alignment.

| Path | Responsibility |
| --- | --- |
| `data/suites/capstone.json` | Seven shared PDF hashes, expected 450-page total, and 24 question texts; no reference answers or target pages. |
| `data/questions.json` | Exposed shared review key. Offline scoring only; never used by model/retrieval execution. |
| `data/capstone/` | Ignored runtime pack with `pdfs/` and original `tessdata/eng.traineddata`. |
| `docs/CAPSTONE_RUN.md` | Preparation, exact mode commands, measurement boundaries, scoring rubric, and pending checks. |
| `src/evaluation/capstone_score.py` | Offline retrieval metrics and blank human QA ledger. |
| `tests/test_capstone.py`, `tests/test_capstone_score.py` | Shared suite isolation, ranks, page-set input/citations, checker compatibility, and scoring denominators. |

`SUITES` registers `capstone`. Runner/checker accept `--top-k` (default 3) and `--answer-mode` (default `auto`) without changing pilot/regression defaults. Capstone requires `--top-k 5 --multiple-pages`. Forced text/image comparators supply identical first-three page selections. Explicit image mode uses ordered 160 DPI full-page images; existing automatic scan retries retain their own behavior. The index record logs run mode, and index page counts are checked before answering.

The checker has no legacy manifest fallback for capstone. It verifies the recorded depth/mode and 450-page total, and requires raw model refusals for forced modes with retrieved evidence. Existing pilot/regression evidence remains readable with default depth/mode when those fields are absent.

`--image-num-ctx` is forwarded from `src/evaluation/benchmark.py` to the explicit image comparator in `src/retrieval/page_retrieval.py`. It defaults to the historical 8192 and is recorded at run, index, query, and actual request-option levels. The checker requires the agreed value while accepting historical evidence without the new field as 8192. Custom values require explicit image answer generation. See [IMAGE_CONTEXT_RETRY.md](IMAGE_CONTEXT_RETRY.md) for the PR #14 failure and one-variable retry; `tests/test_image_context.py` covers option propagation, invariant images/prompts, validation, and old evidence compatibility.

Use [RUN_WORKFLOW.md](RUN_WORKFLOW.md) to continue a run. Each run issue records the agreed options, and the [Benchmark run template](../.github/ISSUE_TEMPLATE/benchmark-run.md) supplies the request fields.

The module `src/evaluation/check_evidence.py` reads the submitted run folder and approved Git files. It checks the requested cases, document IDs, recorded hashes, modes, completion, and blocked calls. Run it with `python -m src.evaluation.check_evidence --help` for arguments. It leaves the evidence available for the reviewer to score.

## Reviewed findings and score ledgers

[visual-findings.md](visual-findings.md) records the PoC verdict and separates known-evidence model reading from the integrated pilot and regression runs. [evidence/integrated-case-scores.csv](evidence/integrated-case-scores.csv) contains the eight final case scores and stage coverage. [evidence/baseline-model-scores.csv](evidence/baseline-model-scores.csv) preserves submitted and strict scores for the 32 earlier model records, with archive-relative source paths and raw-record hashes. [evidence/review-metrics.json](evidence/review-metrics.json) records derived counts and source archive checksums.

These are reviewed summaries. Original committed response files and run metadata remain under `evidence/<run-id>/`; retained legacy archives remain separate. Documentation sign-off does not change the reviewed code commit or authorize another benchmark.

## Private benchmark packs

### Phase 5.3 configuration layer & Phase 5.4 coordinator

`src/core/experiment_config.py` owns static E1–E7 configuration parsing,
dependency checks and canonical configuration records. Its CLI only validates
and prints metadata. `tests/test_experiment_config.py` covers this contract.
Read [PHASE5_3_CONFIGURATION.md](PHASE5_3_CONFIGURATION.md) for execution-path
distinctions, formal/diagnostic policies, examples and pending runtime checks.

Phase 5.4 adds the experiment coordinator and injectable E1–E7 stage adapters
in `src/evaluation/coordinator.py`, `src/evaluation/coordinator_adapters.py`,
and `src/evaluation/coordinator_types.py` (tested by `tests/test_coordinator.py`),
preserving the unchanged legacy E0 bypass (`run_benchmark.py` /
`src/evaluation/benchmark.py`) and distinct coordinator all-off control.

Follow [the external run guide](EXTERNAL_RUN.md) for Phase 3.5 and E0.
The external suite requires a reviewed manifest digest at run and evidence check.
`src/evaluation/external.py` validates runtime fields and matches private keys
offline. Keep private packs outside Git and never pass scoring keys to the reader.
