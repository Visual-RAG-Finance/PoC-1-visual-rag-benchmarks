# AGENTS.md — Shared Context & Rules for Teammates and AI Assistants (`PoC-1-visual-rag-benchmarks`)

This repository is the standalone **Story 1 / PoC 1 — Visual Reading & Routing Feasibility PoC** for **Group 24's Finance Visual Document RAG Assistant** capstone (30 Sep 2026 – 31 Mar 2027).

> **Keep in sync:** Whenever you change suites, routing rules, module paths, or benchmark findings, update this file, [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md), and the corresponding Jira subtask (`SCRUM-198`–`SCRUM-201`).

---

## 1. Parent Project & 3-PoC Context

- **Parent system:** On-premise financial PDF RAG assistant for one company's employees. Answers questions about English financial PDFs (Phase 1; Khmer added in Phase 2) with verified document + page citations. Never provides financial advice or forecasts.
- **Epic:** `SCRUM-194` — *PoC — 3 Parallel Financial Visual RAG Feasibility Experiments* (zero shared DB/code coupling across pairs; shared raw PDF edge cases & question categories).
  - **PoC 1 (`SCRUM-195`, Pair A — Taing Sothyvan & HEM Eamsocheat, *this repo*):** Evaluates `PyMuPDF + Docling TableFormer + Tesseract OCR -> Qwen3` vs. `PyMuPDF page/crop PNGs -> Qwen2.5-VL (3b/7b)` plus full-PDF page-routing & citation/unit verification.
  - **PoC 2 (`SCRUM-196`, Pair B - Seu PuthPissoth & Yeat David):** Evaluates Hybrid Retrieval (`BGE-M3` dense + `BM25/FTS` + `RRF (k=60)` + `bge-reranker-v2-m3`). The old 0.60 design cutoff is not a validated production setting; see [the Pair B evidence review](docs/PAIR_B_RESULTS_REVIEW.md) for tested single-sigmoid thresholds and remaining provenance limits.
  - **PoC 3 (`SCRUM-197`, Pair C — THANG Saoly & TIEK Chhunhour, `poc-vision-rag`):** Evaluates Vision-First RAG (`ColQwen2` / `ColPali` page-image indexing + VLM QA with zero parsing/OCR).

---

## 2. Where PoC 1 Fits in the Team Architecture (Eraser Flows)

Our architecture has two main flows. **PoC 1 owns the ingestion parsing/OCR/VLM steps and the query-time text-vs-vision routing & citation verification** — *not* the dense/hybrid vector retrieval layer in the middle.

### A. Ingestion Flow (`RQ Worker: Separate Process`)
| Worker Step | Owner | PoC 1 Responsibility |
| :--- | :--- | :--- |
| 1. `PyMuPDF: pages, scan check, PNGs` | **PoC 1 (`SCRUM-198`)** | Detect image-only/scanned pages (`< 30` words + images), render page PNGs and region crops (`src/indexing/prepare_case.py`, `index_pdfs` in `src/retrieval/page_retrieval.py`). |
| 2. `Docling, Tesseract: layout, OCR` | **PoC 1 (`SCRUM-199`)** | Run Docling TableFormer (`ACCURATE`, CPU) on digital tables (`src/indexing/extract_docling.py`) and Tesseract OCR on scanned pages (`src/retrieval/page_retrieval.py`). |
| 3. `Chunk: keep doc, page, bbox` | PoC 2 (`SCRUM-196`) | Chunk text (~500 tokens) with bounding boxes for hybrid search. |
| 4. `VLM: describe figures` / crop reading | **PoC 1 (`SCRUM-200`)** | Benchmark PyMuPDF figure/table crops with `Qwen2.5-VL` (`3b` vs `7b`) on charts & hard scans. |
| 5. `BGE-M3: embed, store vectors` | PoC 2 (`SCRUM-196`) | Generate 1024-dim dense vectors in PostgreSQL + `pgvector`. |
| 6. `LLM: document summary` | Shared / App | Generate document summaries used for refusal fallback (`9a`). |

### B. Grounded QA & Citation Verification Flow
- **Steps `4 → 8` (`BGE-M3` → `HNSW` + `GIN tsvector` → `RRF k=60` → `bge-reranker-v2-m3` → `Min Score 0.60`):** Owned by **PoC 2 (`SCRUM-196`)**. In this repo, `src/retrieval/page_retrieval.py` uses an in-memory SQLite FTS5 BM25 harness only so PoC 1 can run end-to-end on full PDFs without external DBs.
- **Step `9b → 10` (Visual Reading & Routing — PoC 1 core deliverable):**
  - *Diagram sync note:* The current Eraser QA diagram sends `9b. Build Strict Context Prompt` straight to `10. Qwen3-8B` (text-only). Based on PoC 1 findings, a **query-time routing branch** is needed here: route clean digital text hits to `Qwen3`, and route raster charts / degraded scans to `Qwen2.5-VL` with the page/crop PNG (unless full structured values were already extracted at ingestion).
- **Step `11` (`Validate Cited Chunk IDs` / Abstention):** Enforced in `src/retrieval/page_retrieval.py` (`verified_answer`, `verified_page_set`, `verify_scan_amount`, `NOT_COVERED` abstention, metadata-only citations).

---

## 3. Jira Subtasks (`SCRUM-195`) & Evidence Review

Repository milestones below reflect the 10 December evidence review, not live Jira status. Team sign-off and Jira updates remain pending. See [the final findings](docs/visual-findings.md) and [case ledger](docs/evidence/integrated-case-scores.csv).

| Key | Assignee | Status | Scope & Recorded Baseline |
| :--- | :--- | :--- | :--- |
| `SCRUM-198` | Taing Sothyvan | **Done** | 8 edge-case PDF manifests (`data/cases/*-case.json`) + `prepare_case.py` + `make_tilted_scan.py`. |
| `SCRUM-199` | Taing Sothyvan | **Evidence reviewed** | Docling TableFormer + Tesseract OCR -> `Qwen3` (`4b`/`8b`) baseline (`5/8` pass on `4b` and `8b`; fails MSC raster bar chart, El Paso pie chart, MDF tilted scan). |
| `SCRUM-200` | HEM Eamsocheat | **Evidence reviewed** *(measurements logged Dec 7)* | PyMuPDF crops -> `Qwen2.5-VL` (`7/8` on `3b` at +4.3 GB VRAM / 5.9 s mean; strict `7/8` on `7b` (Apple omitted currency) at +6.5 GB VRAM / 11% CPU spill / 33.8 s mean; `3b` missed Apple `-565` as `+269`). |
| `SCRUM-201` | HEM Eamsocheat | **Report ready for review** | [Final findings](docs/visual-findings.md): four-model comparison 5/8, 5/8, 7/8, 7/8; integrated pilot 3/4 and regression 4/4 at `434023c`. First-attempt strict score 5/8; final strict score 7/8. Independent document review and team sign-off are next. |

**Current two-sided routing rule from `SCRUM-200`/`201`:**
- Selectable text + ruled tables / vector chart labels → **Text route (`Qwen3`)**
- Rasterized charts / degraded or skewed scans → **VLM route (`Qwen2.5-VL 3B` laptop default)**
- Clean scans → **Tesseract or VLM**
- Multi-period table with negative parentheses `(565)` and text layer → **Text route**, or `Qwen2.5-VL 7B` if VRAM allows
- Answer absent from retrieved evidence → **Backend-enforced refusal (`NOT_COVERED`)** (do not rely on prompt-only refusal)

---

## 4. Non-Negotiable Rules (Inherited from Parent Project)

1. **100% local execution at runtime.** Never call cloud LLM/VLM APIs (OpenAI, Anthropic, Gemini, etc.). Use local Ollama (`http://127.0.0.1:11434`, `qwen3:4b`/`8b`, `qwen2.5vl:3b`/`7b`) and local PyMuPDF / Docling / Tesseract.
2. **No LangChain / LlamaIndex.** Call PyMuPDF, Docling, SQLite FTS5, and Ollama HTTP endpoints directly.
3. **Config over hardcoding.** Keep shared repo paths, `SUITES`, and `OCR_SHA256` in [src/core/config.py](src/core/config.py). *(Exception: keep [src/indexing/extract_docling.py](src/indexing/extract_docling.py) free of `src.*` imports so it works via both `python -m src.indexing.extract_docling` and direct `runpy.run_path` / script invocation.)*
4. **Strict grounding & metadata-only citations.** Never trust page numbers generated by the LLM; resolve citations from retrieved `evidence_id` metadata (`source` + `page`), enforce `NOT_COVERED` abstention, and require verified OCR headers/units/cells on scan runs.
5. **Never commit large binaries, datasets, or private scoring keys.** `.gitignore` blocks `*.pdf`, `*.traineddata`, `*.gguf`, `*.safetensors`, `*.zip`, `/data/pilot/`, `/data/regression/`, `/data/holdout/source-pdfs/`, `/data/holdout/tessdata/`, `/data/cases/storage/`, `/results/*`, `scoring.json`, and `*-Scoring.md`.
6. **Reviewed-commit benchmark integrity.** `run_benchmark.py` refuses dirty working trees, untracked files, wrong commit SHAs, or mismatched PDF/OCR SHA-256 checksums. Keep code/test PRs separate from benchmark evidence PRs (`evidence/<run-id>/`, see [docs/HEM-AGENT-PROMPT.md](docs/HEM-AGENT-PROMPT.md)).

---

## 5. Key Repository Docs & Modules

| Purpose | File |
| :--- | :--- |
| Setup, approved run commands & PR evidence workflow | [README.md](README.md) |
| Folder layout, module guide & teammate cookbook | [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) |
| Operator / agent instructions for running reviewed benchmarks | [docs/HEM-AGENT-PROMPT.md](docs/HEM-AGENT-PROMPT.md) |
| Shared paths, suite registry & OCR checksum | [src/core/config.py](src/core/config.py) |
| Page/crop rendering, tilted scan & Docling extraction | [src/indexing/](src/indexing/) |
| Full-PDF FTS5/OCR retrieval, routing & citation verification | [src/retrieval/page_retrieval.py](src/retrieval/page_retrieval.py) |
| Reviewed-commit runner & legacy holdout retest | [src/evaluation/benchmark.py](src/evaluation/benchmark.py), [src/evaluation/holdout_retest.py](src/evaluation/holdout_retest.py) |

---

## 6. Team Sync & Pre-PR Workflow

### Separate shared-corpus comparison

The `capstone` suite (`data/suites/capstone.json`) prepares the shared seven-PDF / 450-page / Q01-Q24 experiment. Follow [docs/CAPSTONE_RUN.md](docs/CAPSTONE_RUN.md). No shared-corpus score is established by the earlier eight-case results. Runtime inputs contain only document identities and question text; `data/questions.json` is an exposed reference key used only for offline review.

The shared runs are now reviewed in [docs/CAPSTONE_SHARED_RESULTS.md](docs/CAPSTONE_SHARED_RESULTS.md) and `docs/evidence/capstone-case-scores.csv`: text strict QA 9/20, full-page image strict QA 7/20; exact out-of-scope refusal 4/4 and 1/4. The completed image run uses context 16384; the blocked 8192 attempt and single-Q01 diagnostic are not pooled into QA totals. The image model's Q21 answer passes citation-ID membership despite unsupported content. No automatic combined routing score, native Docling/crop result, or 4 GB fit is established. [Pair B's offline evidence review](docs/PAIR_B_RESULTS_REVIEW.md) checks 120 records / 2,400 ranked entries: dense page Hit@5 75%, hybrid + reranker 70%; score-gate rejection 2/4 OOS with 1/20 false rejection. Pair B's recorded `dirty=true` lacks a file-level snapshot, so exact run-code provenance remains open. Pair C review and team/Jira sign-off remain separate.

Run `--top-k 5 --multiple-pages` and explicitly record `--answer-mode text` or `image` for separate comparators. Both use the same first three ranked pages. Image mode renders full pages at 160 DPI and is not a crop experiment; the integrated text path remains PyMuPDF/Tesseract, not native Docling. `auto` retains the existing router and belongs to a separately labelled run. Shared-corpus runs and SCRUM-201 closeout are separate scopes. No Jira status change is implied by preparing this suite.

Keep `data/capstone/` and scoring outputs under `results/` ignored. The offline `src.evaluation.capstone_score` command computes retrieval metrics and creates blank human QA judgments; it never grants correctness from runner status. Validate evidence with matching retrieval depth and answer mode. Model errors stop execution with partial evidence preserved.

For the explicit image comparator, `--image-num-ctx` configures the Ollama context (default 8192). The operator-provided PR #14 server log identifies 9052 input tokens exceeding 8192; the proposed retry uses 16384 with the same pages, prompts, and 160 DPI images. Follow [the context retry guide](docs/IMAGE_CONTEXT_RETRY.md). Record and check the context in run metadata, index/query records, and request options. Preserve the blocked 8192 attempt; a single-Q01 diagnostic is separate from the later full-suite score. Automatic image routing and text context settings are not changed by this flag.

For each run, use [docs/RUN_WORKFLOW.md](docs/RUN_WORKFLOW.md). New run requests use the [Benchmark run issue template](.github/ISSUE_TEMPLATE/benchmark-run.md). Before submitting evidence, run `python -m src.evaluation.check_evidence` with the issue's exact commit, suite, case selection, and modes. A successful evidence check means the files are ready for review. The reviewer still scores the raw answers and citations.

1. **Before coding:** Pull latest `main`, check Jira (`SCRUM-198`–`SCRUM-201`), and follow [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for where new code/manifests belong.
2. **Before opening a code PR:**
   - Run `python -m pytest -q` (CPU-only, no Ollama or PDFs required — must stay 100% green).
   - Smoke-test changed CLI modules with `--help` (e.g., `python run_benchmark.py --help`, `python -m src.evaluation.benchmark --help`).
   - Run `git status -s` to ensure no PDFs, `tessdata/`, or `results/` outputs are staged.
3. **When running an approved benchmark:** Follow [README.md](README.md) and [docs/HEM-AGENT-PROMPT.md](docs/HEM-AGENT-PROMPT.md) on a clean checkout of the agreed commit SHA, then submit `run.json`, `runner.log`, and `responses.jsonl` under `evidence/<run-id>/` on a separate results PR (leave scoring to the reviewer).

## Private benchmark packs

For Story 1 Phase 5.3 configuration changes or review, read
[the configuration contract](docs/PHASE5_3_CONFIGURATION.md).
`src/core/experiment_config.py` validates and records independent E1–E7 controls
without runner wiring. Phase 5.4 wires the coordinator and E1–E7 adapters in
`src/evaluation/coordinator.py`, `src/evaluation/coordinator_adapters.py`, and
`src/evaluation/coordinator_types.py` while keeping legacy E0 entrypoints
(`run_benchmark.py`, `src/evaluation/benchmark.py`) unchanged.
For Phase 5.7 readiness and Phase 6 handoff rules, read
[the Phase 6 readiness handoff](docs/PHASE6_READINESS_HANDOFF.md).

Follow [the external run guide](docs/EXTERNAL_RUN.md) for Phase 3.5 and E0.
The external suite requires a reviewed manifest digest at run and evidence check.
`src/evaluation/external.py` validates runtime fields and matches private keys
offline. Keep private packs outside Git and never pass scoring keys to the reader.
