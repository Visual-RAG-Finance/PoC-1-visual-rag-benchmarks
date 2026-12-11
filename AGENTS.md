# AGENTS.md — Shared Context & Rules for Teammates and AI Assistants (`PoC-1-visual-rag-benchmarks`)

This repository is the standalone **Story 1 / PoC 1 — Visual Reading & Routing Feasibility PoC** for **Group 24's Finance Visual Document RAG Assistant** capstone (30 Sep 2026 – 31 Mar 2027).

> **Keep in sync:** Whenever you change suites, routing rules, module paths, or benchmark findings, update this file, [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md), and the corresponding Jira subtask (`SCRUM-198`–`SCRUM-201`).

---

## 1. Parent Project & 3-PoC Context

- **Parent system:** On-premise financial PDF RAG assistant for one company's employees. Answers questions about English financial PDFs (Phase 1; Khmer added in Phase 2) with verified document + page citations. Never provides financial advice or forecasts.
- **Epic:** `SCRUM-194` — *PoC — 3 Parallel Financial Visual RAG Feasibility Experiments* (zero shared DB/code coupling across pairs; shared raw PDF edge cases & question categories).
  - **PoC 1 (`SCRUM-195`, Pair A — Taing Sothyvan & HEM Eamsocheat, *this repo*):** Evaluates `PyMuPDF + Docling TableFormer + Tesseract OCR -> Qwen3` vs. `PyMuPDF page/crop PNGs -> Qwen2.5-VL (3b/7b)` plus full-PDF page-routing & citation/unit verification.
  - **PoC 2 (`SCRUM-196`, Pair B — Seu PuthPissoth & Yeat David):** Evaluates Hybrid Retrieval (`BGE-M3` dense + `BM25/FTS` + `RRF (k=60)` + `bge-reranker-v2-m3` + `MIN_RELEVANCE_SCORE = 0.60`).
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

## 3. Jira Subtasks (`SCRUM-195`) & Baseline Status

| Key | Assignee | Status | Scope & Recorded Baseline |
| :--- | :--- | :--- | :--- |
| `SCRUM-198` | Taing Sothyvan | **Done** | 8 edge-case PDF manifests (`data/cases/*-case.json`) + `prepare_case.py` + `make_tilted_scan.py`. |
| `SCRUM-199` | Taing Sothyvan | **In Progress** | Docling TableFormer + Tesseract OCR -> `Qwen3` (`4b`/`8b`) baseline (`5/8` pass on `4b` and `8b`; fails MSC raster bar chart, El Paso pie chart, MDF tilted scan). |
| `SCRUM-200` | HEM Eamsocheat | **In Progress** *(measurements logged Dec 7)* | PyMuPDF crops -> `Qwen2.5-VL` (`7/8` on `3b` at +4.3 GB VRAM / 5.9 s mean; `8/8` on `7b` at +6.5 GB VRAM / 11% CPU spill / 33.8 s mean; `3b` missed Apple `-565` as `+269`). |
| `SCRUM-201` | HEM Eamsocheat | **Done** *(Run 4 Zero-Bias audited Dec 11)* | Synthesized head-to-head verdict & two-sided routing rule in [docs/visual-findings.md](docs/visual-findings.md) and [data/CAPSTONE_CROSS_STORY_COMPARISON.md](data/CAPSTONE_CROSS_STORY_COMPARISON.md): zero-bias Run 4 (dynamic PDF discovery + anti-leakage guardrails, `59` tests green) achieved **`60.0%` strict (`12/20`, `95.0%` w/ partial)** vs. PoC 3 `30.0%` (`2.0×`), **`80.0%` Hit@1 / `95.0%` Hit@5** (`0.867` MRR) on dynamic CPU FTS5, **`3/3` (`100%`)** calculation via AST Python calculator, **`4/4` (`100%`)** refusal across all tracks, `65.71s` CPU indexing (`2.39 MB`), `2.88 GB` (`2,945 MiB`) live peak VRAM, `12.58s/query` routed avg; confirmed on 7 unseen questions (`U01–U07`: `100%` Hit@1, `60%` strict / `80%` w/ partial, `100%` calc & refusal). |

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
| SCRUM-201 visual reading & routing findings report | [docs/visual-findings.md](docs/visual-findings.md) |
| Cross-story 450-page Capstone scorecard | [data/CAPSTONE_CROSS_STORY_COMPARISON.md](data/CAPSTONE_CROSS_STORY_COMPARISON.md) |
| Shared paths, Ollama client & VRAM/RAM telemetry | [src/core/](src/core/) (`config.py`, `ollama.py`, `telemetry.py`) |
| Page/crop rendering, OCR, FTS5 indexing & Docling extraction | [src/indexing/](src/indexing/) (`ocr.py`, `pdf_index.py`, `extractors.py`, `prepare_case.py`, `make_tilted_scan.py`, `extract_docling.py`) |
| Full-PDF FTS5 retrieval, routing, evidence prep & legacy runner | [src/retrieval/](src/retrieval/) (`fts_retriever.py`, `router.py`, `evidence.py`, `page_retrieval.py`) |
| Grounded QA, AST calculator, extremum comparator & citation checks | [src/qa/](src/qa/) (`citations.py`, `calculator.py`, `text_qa.py`, `visual_qa.py`) |
| Reviewed-commit runner, 450p capstone runner, metrics & holdout retest | [src/evaluation/](src/evaluation/) (`benchmark.py`, `capstone_benchmark.py`, `metrics.py`, `holdout_retest.py`) |

---

## 6. Team Sync & Pre-PR Workflow

1. **Before coding:** Pull latest `main`, check Jira (`SCRUM-198`–`SCRUM-201`), and follow [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) for where new code/manifests belong.
2. **Before opening a code PR:**
   - Run `python -m pytest -q` (CPU-only, no Ollama or PDFs required — must stay 100% green).
   - Smoke-test changed CLI modules with `--help` (e.g., `python run_benchmark.py --help`, `python -m src.evaluation.benchmark --help`).
   - Run `git status -s` to ensure no PDFs, `tessdata/`, or `results/` outputs are staged.
3. **When running an approved benchmark:** Follow [README.md](README.md) and [docs/HEM-AGENT-PROMPT.md](docs/HEM-AGENT-PROMPT.md) on a clean checkout of the agreed commit SHA, then submit `run.json`, `runner.log`, and `responses.jsonl` under `evidence/<run-id>/` on a separate results PR (leave scoring to the reviewer).
