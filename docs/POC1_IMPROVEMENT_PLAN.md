# PoC 1 (`Story 1 — Pair A`) Improvement Plan: Outperforming PoC 3 (`Vision-First RAG`) on 4 GB Hardware

> **Purpose:** Self-contained implementation plan for a fresh conversation to upgrade PoC 1 (`poc-visual/`) on the shared `450`-page / `24`-question Capstone corpus ([data/questions.json](../data/questions.json)) and publish slide-ready advisor findings ([docs/visual-findings.md](visual-findings.md), `SCRUM-201`).

---

## 1. Goal & Advisor Narrative

Upgrade [src/evaluation/capstone_benchmark.py](../src/evaluation/capstone_benchmark.py) while staying **strictly on the 4 GB RTX 3050 laptop tier** (`qwen3:4b` + `qwen2.5vl:3b`, `keep_alive: 0`, zero OOM) so Story 1 decisively outperforms **PoC 3 (`ColQwen2` 4-bit + `qwen2.5vl:3b` @ `768 px`)** on **both** QA accuracy and hardware efficiency, using 100% general algorithms (zero question-ID or company-answer hardcoding).

### Why This Proves the Architecture Choice to Our Advisor
- **PoC 3 (`poc-vision-rag/`) Baseline (Pre-filled in [CAPSTONE_CROSS_STORY_COMPARISON.md](../data/CAPSTONE_CROSS_STORY_COMPARISON.md)):**
  - Retrieval: `90.0%` Hit@1 (`18/20`), `95.0%` Hit@5 (`19/20`), `0.925` MRR
  - QA Accuracy (`Q01–Q20`): **`30.0%` strict** (`6/20`), `50.0%` w/ partial (`+4` partial), **`0/3` calculations**
  - Out-of-Scope Refusal (`Q21–Q24`): **`75.0%`** (`3/4`; failed `Q24` El Paso FY2025 year trap)
  - Indexing (`450p`): **`16.69 min`** GPU (+ `40.50s` PNG render), **`~17.24 hrs` projected on CPU**
  - Footprint & VRAM: **`83.02 MB`** patch vectors + `142.1 MB` PNGs, **`2.93 GB` VRAM** (4-bit; FP16 OOMs at `4.97 GB`), `20.12s/query`
- **Target for Upgraded PoC 1 (`Story 1 — Pair A`) on Identical RTX 3050 4 GB Hardware:**
  - **Index speed:** `< 1.5 min` 100% on CPU (`~15–20×` faster than PoC 3; no GPU required at ingestion)
  - **Index disk footprint:** `< 5 MB` SQLite FTS5 (`> 15×` smaller than PoC 3's `83 MB`)
  - **Out-of-scope refusal (`Q21–Q24`):** **`100.0%` (`4/4`)**, including catching `Q24` year trap
  - **Routed strict QA accuracy (`Q01–Q20`):** Decisively beat PoC 3's `30.0%` (`>= 60–75%` strict, including `2/3` or `3/3` on `calculation` vs. PoC 3's `0/3`)
  - **Peak VRAM:** `< 3.5 GB` (`0` CUDA OOMs)

---

## 2. Verified Environment & Run 1 Baseline

### Machine & Tooling Ground Truth
- **Python environment:** Always invoke `.venv\Scripts\python.exe` (Python `3.12.3`, `PyMuPDF==2.2`, `docling==2.156.0`, `pytest==9.2.0`, `psutil==7.2.2`, `Pillow`). Do **not** use system `python` (`3.11.6`, lacks packages).
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB`.
- **Ollama (`0.40.15`):** Models pulled locally: `qwen3:4b`, `qwen3:8b`, `qwen2.5vl:3b`, `qwen2.5vl:7b`.
  - **Important Windows Proxy Caveat:** Shell env sets `HTTP_PROXY` / `HTTPS_PROXY` (`127.0.0.1:58769`), which causes `urllib.request.urlopen("http://127.0.0.1:11434/...")` to fail with `400 Direct IP access is not allowed`. Always bypass proxies using `urllib.request.build_opener(urllib.request.ProxyHandler({}))` (already implemented in `post_ollama_chat`).
  - Ensure Ollama daemon is running (`ollama serve` if `/api/tags` is unreachable).
- **Tesseract OCR:** `data/tessdata/eng.traineddata` is present and matches `OCR_SHA256 = 7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2` (gitignored via `*.traineddata`). PyMuPDF 2.2 bundles `libtesseract` and uses `data/tessdata` directly.
- **Docling Network Caveat:** HuggingFace downloads for `docling-project/docling-layout-heron` timed out offline (`hf_xet` `CAS Client Error`, and `HF_HUB_DISABLE_XET=1` timed out at `0 bytes`), with no local Docling weights cached on disk. Default to PyMuPDF offline extraction while keeping Docling opt-in via `--use-docling`.
- **Shared 7-PDF Corpus (`data/pdfs/`, `450` pages total):**
  1. `2024-Annual-Comprehensive-Financial-Report.pdf` (`136` pages, `15` scan) — City of El Paso
  2. `2025032701037.pdf` (`71` pages, `0` scan) — BeiGene
  3. `Annual-Audit-Report-2023-2024.pdf` (`21` pages, `21` scan) — MDF
  4. `FY24_Q4_Consolidated_Financial_Statements.pdf` (`4` pages, `0` scan) — Apple
  5. `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` (`35` pages, `9` scan) — MSC Industrial Direct
  6. `MSCI 2024 Annual Report.pdf` (`128` pages, `0` scan) — MSCI
  7. `P1648071cc8a050af18c651fbf05a712e93.pdf` (`55` pages, `9` scan per PyMuPDF OCR check) — Rwanda PFM
- **Existing tests:** `39 passed` via `.venv\Scripts\python.exe -m pytest -q`.

### Run 1 Baseline (`results/20261210T072411Z-capstone-450p/`)
- **Index:** `42.732 s` (`36.26 s` Tesseract OCR across `54` image pages), `2.85 MB` `index.sqlite`, `16.53 MB` crops
- **Retrieval (`Q01–Q20`):** `Hit@1 = 70.0%` (`14/20`), `Hit@5 = 90.0%` (`18/20`), `Recall@5 = 87.5%`, `MRR = 0.783`
- **QA Accuracy (`Q01–Q20`) & Refusal (`Q21–Q24`):**
  - **Text (`qwen3:4b`, `think: False`):** `30.0%` strict (`6/20`; `35.0%` w/ `+1` partial), `100.0%` refusal (`4/4`), `12.08s` avg latency, `2,273 MiB` (`2.22 GiB`) VRAM
  - **Visual Crop (`qwen2.5vl:3b`):** `20.0%` strict (`4/20`; `65.0%` w/ `+9` partial), `75.0%` refusal (`3/4`; `Q24` year trap), `20.32s` avg latency, `2,747 MiB` (`2.68 GiB`) VRAM
  - **Auto-Routed:** `30.0%` strict (`6/20`; `50.0%` w/ `+4` partial), `100.0%` refusal (`4/4`), `16.61s` avg latency, `321.16 MiB` process RAM, `0` OOMs

---

## 3. Root Causes Diagnosed from Run 1

| Failure Mode in Run 1 | Affected Qs | Verified Diagnostic Evidence | General Fix |
| :--- | :--- | :--- | :--- |
| **9 false `NOT_COVERED` refusals on Text** | `Q01, Q04, Q07, Q18, Q20` (+ charts) | `page.get_text("text", sort=True)` pads lines with massive whitespace (`Q04`: `10,309 → 1,157` chars), blowing `8K` context across 3 pages; `think: False` + overly strict prompt refused undated overview slides (`Q04`) and 1-char OCR typos (`MDP` vs `MDF` on `Q20`). | Compact whitespace + extract offline `page.find_tables()` Markdown; refine prompt to refuse only true missing entities/metrics or fiscal-year mismatches; enable `think: True` selectively on complex/table/calculation queries. |
| **`0/3` strict on `calculation`** | `Q18, Q19, Q20` | 4B LLM (`think: False`) and 3B VLM fail 6–9 digit division/subtraction in one pass (`Q20` VLM output `"400%"` for `263.36M / 268.39M`). | General 2-step **Extract-then-Compute Python Calculator**: extract labeled inputs + expressions as JSON → evaluate deterministically via AST-safe Python arithmetic. |
| **Rotated landscape scan missed OCR & retrieval** | `Q17` (Rwanda p.48) | At `rot=0`, PyMuPDF OCR produced `50,921` chars of garbled symbols (`18>.S ls £s`). Tested `rot=90`: yields `11,783` chars of clean English (`60 60 ... Delay evaluation ... Contract`). | Compute an **OCR readability score** during indexing; when `< 0.28`, test `90°` and `270°`, keep the best upright orientation, and save `rotation` + `ocr_quality` in SQLite. |
| **Clean scans hurt by blind VLM routing & `invalid_citation`** | `Q14, Q15` (`Q07` VLM) | Clean upright scans where Tesseract + `qwen3:4b` got exact numbers (`Q14`, `Q16`) were blindly routed to `qwen2.5vl:3b`, which failed `invalid_citation` on `evidence_ids` array (`Q14`, `Q07`). | **OCR-quality-aware routing**: keep high-confidence OCR scans on Text (`qwen3:4b`); route only charts, rasterized tables (`Q08`), and low-OCR scans to `qwen2.5vl:3b` using a single upright crisp crop (`<= 1536 px`) + resilient `evidence_id` parsing. |
| **Rank-2/3 retrieval on statement titles** | `Q06, Q07, Q10, Q15, Q19` | Narrative footnotes/MD&A outranked statement/slide title pages (`CONSOLIDATED STATEMENTS OF OPERATIONS`, `Statements of Changes in Net Position`, `CONSOLIDATED STATEMENTS OF INCOME`). | Index a `heading` column (first 6 compacted lines) in SQLite FTS5 weighted `3.0×` in `bm25(pages, 0, 0, 0, 1.0, 4.0, 3.0)`. |

---

## 4. Aligned Design Decisions (Locked via `/grill-me`)

1. **Hardware Tier:** Strictly stay on **4 GB RTX 3050** (`qwen3:4b` + `qwen2.5vl:3b`, `keep_alive: 0`, zero OOM).
2. **Digital Parser:** Compact PyMuPDF text + `page.find_tables()` Markdown as the **100% offline default**, retaining Docling TableFormer via opt-in `--use-docling` when weights are cached.
3. **Reasoning & Math:** Fix whitespace bloat + prompt wording, enable `qwen3:4b` `think: True` selectively on complex/calculation queries, and add a general **Extract-then-Compute Python Calculator** (AST-safe arithmetic).
4. **OCR & Routing:** Auto-rotate garbled landscape scans during indexing; use **OCR-quality-aware routing** (clean scans → Text `qwen3:4b`; charts, rasterized tables, and low-confidence scans → `qwen2.5vl:3b` with crisp single-page/image-region crops).
5. **Retrieval & Deliverables:** Improve general CPU FTS5 retrieval (auto-rotated OCR + `heading` boost, zero hardcoding) and produce both updated [CAPSTONE_CROSS_STORY_COMPARISON.md](../data/CAPSTONE_CROSS_STORY_COMPARISON.md) and slide-ready [docs/visual-findings.md](visual-findings.md) (`SCRUM-201`).

---

## 5. Proposed Architecture Flow

```mermaid
flowchart TD
    PDFs["7 Shared PDFs (450 pages)"] --> ScanCheck{"Native words < 30 & images?"}
    ScanCheck -->|"No (Digital)"| PyMuPDF["Compact PyMuPDF text + find_tables() MD + headings"]
    ScanCheck -->|"Yes (Scan)"| OCR["PyMuPDF Tesseract OCR (dpi=180)"]
    OCR --> QualCheck{"OCR readability < 0.28?"}
    QualCheck -->|"Yes"| Rotate["Try 90° / 270°; keep best upright text & save rotation"]
    QualCheck -->|"No"| FTS["SQLite FTS5 (body 1x, issuer 4x, heading 3x, rotation, ocr_quality)"]
    Rotate --> FTS
    PyMuPDF --> FTS

    Query["Question (Q01–Q24)"] --> Gate{"Out-of-Scope Gate (Advice / Forecast / Unknown Entity)"}
    Gate -->|"Blocked"| Refuse["NOT_COVERED (0s)"]
    Gate -->|"Allowed"| Ret["FTS5 BM25 Top-5"]
    Ret --> Router{"OCR-Quality & Visual Cue Router"}

    Router -->|"Digital / Clean OCR Scan"| TextRoute["Text Route: qwen3:4b (top-3 same-doc compact text + tables)"]
    TextRoute --> CalcCheck{"Calculation query?"}
    CalcCheck -->|"Yes"| Calc["2-Step Extract Inputs JSON -> Safe Python AST Arithmetic"]
    CalcCheck -->|"No"| TextQA["Structured JSON QA (think=True on complex tables)"]

    Router -->|"Chart / Raster Table / Low-OCR Scan"| VisRoute["Visual Route: qwen2.5vl:3b (single upright crisp crop <=1536px)"]
    VisRoute --> VisQA["Resilient Citation QA (evidence_id)"]
```

---

## 6. File-by-File Implementation Specification

### A. `[MODIFY]` [src/evaluation/capstone_benchmark.py](../src/evaluation/capstone_benchmark.py)

1. **Text Compaction & Offline Tables (`compact_page_text`, `extract_page_markdown`)**:
   - Strip horizontal layout padding: collapse `3+` spaces/tabs per line to `"  "`, drop blank lines, preserve row/column order.
   - For digital pages (`route == "text"`), call `page.find_tables()`. When tables exist, extract Markdown tables (`table.to_markdown()`) and append/use them so multi-column financial tables align cleanly for `qwen3:4b`.
   - Switch CLI flag to `--use-docling` (opt-in; keep `--no-docling` as hidden/backwards-compatible no-op flag).

2. **OCR Readability Scoring & Landscape Auto-Rotation (`score_ocr_readability`, `build_index`)**:
   - Implement `score_ocr_readability(text: str) -> float`: measure ratio of clean alphabetic/numeric tokens (vowel-bearing 3+ letter words + valid numbers + hits on general financial/English words like `total`, `date`, `statement`, `audit`, `report`, `year`, `cash`, `net`, `assets`, `revenue`, `expenses`, `days`, `contract`, `the`, `and`, `for`) penalized by symbol noise (`|`, `£`, `>`, `<`, `~`, `§`).
   - In `build_index`, if a scanned page (`word_count < 30 and image_count > 0`) has `score_ocr_readability(text) < 0.28`, try `page.set_rotation(90)` and `page.set_rotation(270)` in memory, run OCR (`dpi=180`, `data/tessdata`), and keep whichever rotation (`0`, `90`, `270`) yields the highest readability score.
   - Update SQLite `pages` FTS5 schema:
     `pages(doc_id UNINDEXED, page UNINDEXED, route UNINDEXED, body, issuer, heading, word_count UNINDEXED, image_count UNINDEXED, rotation UNINDEXED, ocr_quality UNINDEXED, tokenize='porter unicode61')`
     where `heading` holds the first 6 non-empty compacted lines of the page.
   - Update `retrieve_top_k` BM25 weights to `bm25(pages, 0, 0, 0, 1.0, 4.0, 3.0)` (`body=1.0`, `issuer=4.0`, `heading=3.0`).

3. **OCR-Quality-Aware Routing (`choose_route`)**:
   - Return `"visual"` when:
     - `VISUAL_CUE_PATTERN` matches the question (`chart`, `graph`, `pie`, `donut`, `bar`, `line chart`, `pyramid`, `visual`, `slice`, `trend`), **OR**
     - Top candidate has `route == "image"` **AND** (`ocr_quality < 0.45` OR `word_count < 60`).
   - Otherwise return `"text"` (keeping clean upright scans like MDF Balance Sheet / Auditor's Report / Rwanda Statements on `qwen3:4b`).

4. **Upright Targeted Visual Crops & Resilient VLM Citations (`prepare_visual_crops`, `parse_verified_response`, `ask_vlm_model`)**:
   - Before computing bbox and rendering PNG in `prepare_visual_crops`, apply `page.set_rotation(item["rotation"])` if `item.get("rotation")` is non-zero so rotated scans (`Q17`) render upright.
   - If a slide/page is a single rasterized table image (`len(images) == 1` with `word_count < 30` and image bbox covering `> 20%` of page area, e.g. `Q08`), crop tightly to that image bbox + `12 pt` padding.
   - Render the primary top-1 candidate as a **single crisp image** (`MAX_CROP_DIM = 1536 px`) for `qwen2.5vl:3b` (avoiding 2-image VRAM/resolution splits unless needed; wait — check `Q16` where 2 pages are needed if VLM is run on all 24 questions for comparison: for `Q16`-like multi-page digital/clean-scan questions, Text route handles multi-page cleanly, while for Visual track keep single-image primary crop or 2 images at `1280 px` when rank-2 is same-doc).
   - Use `{"answer": string, "evidence_id": string}` (accepting either `"E1"` or `["E1"]` in `parse_verified_response`) so minor VLM JSON array slips do not cause `invalid_citation`.

5. **Refined Text Prompt, Selective `think=True`, and Safe Python Calculator (`needs_thinking`, `is_calculation_question`, `safe_eval_arithmetic`, `run_calculation_qa`)**:
   - **Prompt fix:** Preserve strict fiscal-year and metric grounding (still catches `Q24` FY2025 vs FY2024 year trap), while explicitly noting: tolerate minor 1–2 letter OCR typos (e.g., `MDP` vs `MDF`) and do not refuse undated company overview pages when the company and requested facts match.
   - **Selective `think: True`:** Enable `"think": True` on `qwen3:4b` when query contains analytical/comparative/table/calculation cues (`highest`, `lowest`, `rank`, `compare`, `reconciliation`, `non-gaap`, `calculate`, `margin`, `growth`, `increase`, `percentage`, `share`, `split`, `combined`, `multi-year`). Keep `"think": False` on simple factual lookups.
   - **Extract-then-Compute Python Calculator (`run_calculation_qa`):**
     - Triggered when `is_calculation_question(question)` matches (`calculate`, `margin`, `yoy`, `year-over-year`, `percentage growth`, `share of`, `expense split`).
     - **Step A:** Prompt `qwen3:4b` (`think: True`) to output JSON:
       `{"not_covered": bool, "inputs": {"name": number, ...}, "computations": [{"label": str, "expr": str, "unit": str}], "summary_template": str, "evidence_ids": ["E1", ...]}`
     - **Step B:** Evaluate each `expr` safely using `ast.parse(..., mode="eval")` allowing **only** `Expression`, `BinOp` (`Add`, `Sub`, `Mult`, `Div`), `UnaryOp` (`UAdd`, `USub`), `Constant` (int/float), and `Name` (must exist in `inputs`). Never call `eval()`.
     - **Step C:** Format exact numeric inputs and Python-computed results into the final `answer` string, validating `evidence_ids` via `verified_page_set`. Fall back to `ask_text_model` if JSON extraction fails or produces no computations.

6. **Live Active VRAM Telemetry (`sample_vram_during_call`)**:
   - Poll `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` every `0.5s` in a daemon thread while Ollama requests execute, recording true peak GPU VRAM in `summary.json["hardware"]["peak_vram_mb"]`.

---

### B. `[MODIFY]` [tests/test_capstone_benchmark.py](../tests/test_capstone_benchmark.py)

Add fast CPU-only tests for:
- `compact_page_text` (shrinks padded whitespace while preserving numbers/lines)
- `score_ocr_readability` (clean English financial OCR > threshold; garbled symbols < threshold)
- `choose_route` (clean OCR scan -> `text`; low-OCR scan & chart cues -> `visual`)
- `retrieve_top_k` (`heading` boost ranks title page above body mention)
- `safe_eval_arithmetic` (exact float/percent math + raises `ValueError` on function calls / imports / unknown variables)
- `run_calculation_qa` (mocked Ollama JSON extraction -> exact Python computation + verified citations + `NOT_COVERED`)
- `parse_verified_response` (handles `"E1"` and `["E1"]` while rejecting `"E2"` / empty)

---

### C. `[MODIFY]` [CAPSTONE_CROSS_STORY_COMPARISON.md](../data/CAPSTONE_CROSS_STORY_COMPARISON.md), `[NEW]` `docs/visual-findings.md`, & Docs

1. Update Tables 1, 2, 3, and Section 4 of [CAPSTONE_CROSS_STORY_COMPARISON.md](../data/CAPSTONE_CROSS_STORY_COMPARISON.md) with audited Run 2 numbers (including `Routed` column/callouts and active peak VRAM).
2. Create `docs/visual-findings.md` (`SCRUM-201`) structured for the advisor presentation:
   - Executive verdict (`Reject end-to-end Vision-First RAG PoC 3 for Phase 1; adopt Story 1 + Story 2 with selective crop routing`)
   - Side-by-side 4 GB hardware proof (`450` pages, indexing time, disk size, VRAM, all 6 categories, `Q18–Q20` calculator edge, `Q24` year-trap refusal)
   - Final production two-sided routing rule (for Eraser QA diagram Step `9b → 10`).
3. Sync [docs/PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) and [AGENTS.md](../AGENTS.md).

---

## 7. Verification Plan

1. **Automated CPU-Only Tests:**
   ```powershell
   .venv\Scripts\python.exe -m pytest -q
   .venv\Scripts\python.exe -m src.evaluation.capstone_benchmark --help
   .venv\Scripts\python.exe run_benchmark.py --help
   ```
   All existing 39 + new tests must pass `100%`.
2. **Retrieval & Auto-Rotation Check (`--retrieve-only`):**
   ```powershell
   .venv\Scripts\python.exe -m src.evaluation.capstone_benchmark --retrieve-only
   ```
   Verify `P1648071cc8a050af18c651fbf05a712e93::p48` (`Q17`) auto-rotates to `90°` with readable OCR and improves `Hit@1` / `Hit@5` / `MRR` over Run 1 (`70% / 90% / 0.783`).
3. **Full 450-Page Dual-Route Run:**
   ```powershell
   .venv\Scripts\python.exe -m src.evaluation.capstone_benchmark --reuse-index results\<new-run>\index.sqlite
   ```
   Verify `0` CUDA OOMs, live peak VRAM `< 3.5 GB`, `< 1.5 min` indexing, and all 24 responses written to `report.md` and `summary.json`.
4. **Manual Answer Audit & Git Hygiene:**
   - Manually audit every single answer (`Q01–Q24`) in `report.md` against `expected_answer`.
   - Run `git status -s` to ensure zero `.traineddata` or `results/*` files are tracked/untracked.

---

## 8. Quick-Start Prompt for New Conversation

Copy and paste this into a new conversation to begin execution immediately:

> Read [docs/POC1_IMPROVEMENT_PLAN.md](docs/POC1_IMPROVEMENT_PLAN.md) and execute it end-to-end: implement the upgrades in `src/evaluation/capstone_benchmark.py` and `tests/test_capstone_benchmark.py`, verify with `.venv\Scripts\python.exe -m pytest -q`, run `--retrieve-only` then the full 450-page dual-route benchmark on local Ollama (`qwen3:4b` + `qwen2.5vl:3b`), manually audit all 24 answers, and update `data/CAPSTONE_CROSS_STORY_COMPARISON.md` and `docs/visual-findings.md` (`SCRUM-201`).
