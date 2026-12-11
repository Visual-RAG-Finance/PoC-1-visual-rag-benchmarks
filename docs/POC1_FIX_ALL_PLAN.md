# PoC 1 Master Fix Plan — Closing Every Remaining Gap Within 4 GB VRAM

> **Scope:** Complete, ordered engineering checklist to fix every remaining failure and partial answer identified in **Run 4 Zero-Bias (`Q01–Q24`)** and the **Unseen Smoke Test (`U01–U07`)** — strictly inside our team's **4 GB VRAM hardware constraint** and **zero-bias guardrail**.  
> **Baseline (Run 4 Zero-Bias):** `60.0%` strict (`12/20`) · `95.0%` w/ partial (`19/20`, only `Q07` missed) · `80.0%` Hit@1 / `95.0%` Hit@5 · `3/3` (`100%`) calculation · `4/4` (`100%`) refusal · `2.88 GB` peak VRAM · `12.58 s/query` · `59/59` tests passing.

---

## 0. Hard Constraints (Must Never Be Violated)

1. **4 GB VRAM Hard Limit:** Stay strictly on `qwen3:4b` + `qwen2.5vl:3b` (`keep_alive` batch unload, `num_ctx=4096`, `think=False`, `0` OOMs). **Do not** require `qwen3:8b` or `qwen2.5vl:7b`.
2. **100% Local & Offline at Runtime:** No cloud LLM/VLM APIs; Docling weights must load from a local cache (`models/docling/`) with zero internet calls during execution.
3. **Zero Benchmark Bias:** Every fix must be 100% general across unseen financial PDFs and questions. `test_no_benchmark_leakage_in_source` in [tests/test_capstone_benchmark.py](../tests/test_capstone_benchmark.py) must stay green (no hardcoded PDFs, issuers, benchmark dates, benchmark figures, or question IDs).

---

## 1. Master Inventory of Remaining Gaps

| Symptom / Failure Mode | Observed Cases | Root Cause | Assigned Fix | Extra VRAM |
| :--- | :--- | :--- | :---: | :---: |
| **Multi-part questions cut short** | `Q01`, `Q05`, `Q15` *(Partial)* | `qwen3:4b` (`think=False`) writes a brief single-sentence answer and omits 1 of 2–5 requested items (e.g. stock code, GAAP EPS, signing date). | **Fix 1** | `0 MB` |
| **Wide multi-column schedule miss** | `Q07` *(Full Miss)* | Raw PyMuPDF text flattens 8-column `2015–2024` alignment; Docling TableFormer wasn't cached locally; `run_extremum_qa` returned `NOT_COVERED` without falling back. | **Fix 2** | `0 MB` *(CPU)* |
| **Note-column shift in digital tables** | `U02` *(Partial)* | Flat PyMuPDF text places Note ref (`19`) right next to the row label, fooling `qwen3:4b` into grabbing `19` instead of `(47,565)`. | **Fix 2** | `0 MB` *(CPU)* |
| **Noisy / borderline rotated scans** | `Q17` *(Partial)*, `U04` *(Miss)* | Single-pass `180 DPI` raw Tesseract OCR leaves typos (`MDP`, `CHNAGES`) and borderline readability (`q=0.378` on `Q17`), dropping dense scans to `3B` VLM or `NOT_COVERED`. | **Fix 3** | `0 MB` *(CPU)* |
| **Small VLM fine-print & chart+table omissions** | `Q08`, `Q12`, `Q13` *(Partial)* | Full-slide crops waste `1536 px` budget on headers/margins (`Q12` tiny `May` label), and visual route ignores companion printed Markdown tables (`Q13` `$244/$197/$176`). | **Fix 4** | `0 MB` |
| **BM25 narrative-vs-table `Hit@1` ties** | `Q01`, `Q06`, `Q15`, `Q19` | Lexical FTS5 rewards repeated words in prose footnotes over compact 1-line statement tables and misses synonyms (`operating margin` vs. Income Statement). | **Fix 5** *(Story 2)* | Shared w/ Pair B |
| **Standalone VLM date-trap hallucination** | `U07` *(VLM-only)* | Small VLM (`3B`) is weaker on fiscal-year mismatches than `qwen3:4b` (Routed track already passed `U07`, `Q24`). | Keep digital statements on **Text Route** | `0 MB` |

---

## 2. Detailed Fix-by-Fix Implementation Spec

### Fix 1 — Structured Multi-Part Extraction (`requested_items`) for `qwen3:4b`
- **Target:** `ask_text_model()` and `parse_verified_response()` in [src/evaluation/capstone_benchmark.py](../src/evaluation/capstone_benchmark.py)
- **What to change:**
  1. Upgrade `ask_text_model` Ollama JSON schema from `{"answer", "evidence_ids"}` to:
     ```json
     {
       "requested_items": [
         {"item": "string", "value": "string", "evidence_id": "string"}
       ],
       "answer": "string",
       "evidence_ids": ["string"]
     }
     ```
  2. Instruct `qwen3:4b` (100% generic wording, zero benchmark examples):
     > *"First list EVERY distinct fact, figure, date, name, or sub-question asked by the user in `requested_items` (one entry per requested item, verified across E1–E3). Then write a complete `answer` combining all verified items with their units, currency, scale, and accounting signs."*
  3. In `parse_verified_response()`, if `requested_items` is present and valid, ensure all verified non-empty items are preserved in the returned answer (or appended cleanly if `answer` omitted one of them), while keeping strict `NOT_COVERED` and `evidence_ids` validation intact.
- **Unit tests to add (`tests/test_capstone_benchmark.py`):**
  - Multi-part mock response where `answer` omits a sub-item present in `requested_items` -> verifies the combined answer preserves every requested item and validates every `evidence_id`.
  - Invalid `evidence_id` inside `requested_items` -> rejected (`invalid_citation`).
- **Expected impact:** Fixes `Q01`, `Q05`, `Q15` -> lifts strict QA from **`60.0%` → ~`70–75%` (`14–15/20`)** at `0 MB` extra VRAM.

---

### Fix 2 — Offline CPU Docling TableFormer Cache + Extremum Fallback
- **Target:** `.gitignore`, `DoclingPageExtractor`, `prepare_text_evidence()`, `run_extremum_qa()`, `parse_args()` in [src/evaluation/capstone_benchmark.py](../src/evaluation/capstone_benchmark.py)
- **Step A — One-time offline weight download (CPU-only, gitignored):**
  1. Add `/models/` to `.gitignore` so model binaries are never committed.
  2. Download only `layout` and `tableformer` weights once:
     ```powershell
     $env:HF_HUB_DISABLE_XET = "1"
     $env:HTTP_PROXY = ""; $env:HTTPS_PROXY = ""
     .venv\Scripts\docling-tools.EXE models download -o models\docling layout tableformer
     ```
     *(If HuggingFace is blocked on this network, run once on a connected machine and copy `models\docling\` here.)*
- **Step B — Code updates in `src/evaluation/capstone_benchmark.py`:**
  1. Add `--docling-artifacts-path` CLI argument (default: `ROOT / "models" / "docling"` if directory exists, else `None`), mirroring [src/indexing/extract_docling.py](../src/indexing/extract_docling.py#L55-L56):
     ```python
     if self.artifacts_path is not None:
         options.artifacts_path = self.artifacts_path.resolve()
     ```
  2. **Selective CPU speed optimization:** Only invoke `docling.extract_page(...)` on digital pages (`route == "text"`) where PyMuPDF detects table structure (`len(page.find_tables().tables) > 0` or dense numeric rows) — skipping pure prose pages so query/prep stays fast on CPU while giving every financial statement table (`Q05`, `Q06`, `Q07`, `U02`, `U03`) crisp Markdown columns (`| Line Item | Note | 2024 | 2023 |`).
  3. **Extremum fallback guard in `run_extremum_qa()`:** If structured JSON series extraction returns `not_covered=True` while the retrieved pages contain dense numeric rows for the requested metric, fall back once to `ask_text_model()` before declaring `NOT_COVERED` (still strictly preserving real `NOT_COVERED` refusals when the period/entity is absent).
- **Unit tests to add:**
  - `DoclingPageExtractor` passes `artifacts_path` when directory exists and disables cleanly when weights are missing offline.
  - `run_extremum_qa` fallback behavior on clean Markdown table inputs.
- **Expected impact:** Fixes the **only full miss (`Q07`)** and **Note-column shift (`U02`)**, bringing full misses on the 24-question suite to **`0/24`**!

---

### Fix 3 — CPU `300 DPI` + Contrast Preprocessing for Borderline Scans
- **Target:** `run_ocr_on_page()`, `build_index()` in [src/evaluation/capstone_benchmark.py](../src/evaluation/capstone_benchmark.py)
- **What to change:**
  1. Add a pure-CPU helper `preprocess_scan_for_ocr(pil_img: Image.Image) -> Image.Image` using Pillow (`ImageOps.grayscale` -> `ImageOps.autocontrast(cutoff=2)` -> mild `ImageFilter.SHARPEN` / adaptive threshold).
  2. During `build_index()`, after initial `180 DPI` OCR + `90°/270°` auto-rotation, **if a scanned page still has borderline readability (`0.20 <= best_score < 0.55`)**, render that upright orientation at **`300 DPI`**, apply `preprocess_scan_for_ocr()`, re-run `pix.pdfocr_tobytes()` (or Tesseract on the preprocessed image), and keep whichever text achieves the higher `score_ocr_readability()`.
  3. Zero changes to `OCR_VISUAL_ROUTE_THRESHOLD = 0.38` and zero corpus-specific vocabulary — purely higher-quality OCR pixels on CPU!
- **Unit tests to add:**
  - `preprocess_scan_for_ocr()` outputs a clean enhanced image of identical dimensions and improves contrast on low-contrast synthetic scan text.
- **Expected impact:** Improves OCR fidelity on faint/noisy/landscape scanned tables (`Q17`, `U04`), pushing readable tables cleanly above `0.38` for `qwen3:4b` without tuning thresholds.

---

### Fix 4 — Tighter Figure-Only Crops + Table-Aware Visual Aux (`qwen2.5vl:3b`)
- **Target:** `prepare_visual_crops()` and `ask_vlm_model()` in [src/evaluation/capstone_benchmark.py](../src/evaluation/capstone_benchmark.py)
- **What to change:**
  1. **Tighter chart/figure crop:** When a visual page has embedded vector drawings/charts alongside large slide headers or legal footers, compute a tighter graphic region (excluding top title banner / bottom footnote bands when a clear chart bounding box covers `20–85%` of the page) so tiny axis labels (`Q12` monthly ticks) get maximum pixel density inside `MAX_CROP_DIM = 1536 px`.
  2. **Clean Markdown table in VLM `aux` text:** When a visual page also contains a digital companion table (e.g., `Q13` stock performance table below the graph), format that page's `aux` text using `extract_page_markdown()` (cleaned Markdown table) instead of raw flat text so `qwen2.5vl:3b` reads exact dollar values alongside the chart image.
  3. **Explicit multi-part reminder in VLM prompt** (generic, zero benchmark examples): ensure VLM answers include both rankings/labels **and** exact numerical values when both are requested.
- **Unit tests to add:**
  - Verify `extract_page_markdown()` produces clean companion Markdown tables inside VLM auxiliary text while respecting the token budget.
- **Expected impact:** Moves `Q13` (and potentially `Q08`/`Q12`) from Partial -> Strict while staying `< 2.95 GB` VRAM.

---

### Fix 5 (Team Integration — Pair A + Pair B) — Plug Into Story 2 Hybrid Retrieval
- **Owner:** Pair A (`PoC 1`) + Pair B (`PoC 2 / SCRUM-196`) integration phase
- **What changes:**
  - Replace PoC 1's lightweight SQLite FTS5 `retrieve_top_k()` harness with Story 2's **`BGE-M3` dense + `BM25/GIN tsvector` + `RRF (k=60)` + `bge-reranker-v2-m3` + `MIN_RELEVANCE_SCORE = 0.60`**.
  - Keep PoC 1's entire **Ingestion Layer** (`PyMuPDF` + `Docling TableFormer` + unclipped auto-rotated `300 DPI` `Tesseract`) and **Query-Time Layer** (`Two-Sided Router` + `requested_items` `qwen3:4b` + `AST Python Calculator` + `qwen2.5vl:3b` crops + `Metadata-Only Citation & Refusal Gate`).
- **Expected impact:** Fixes the remaining `Hit@1` narrative-vs-table ties (`Q01`, `Q06`, `Q15`, `Q19`), lifting `Hit@1` from **`80.0% → >= 90–95%`**.

---

## 3. Execution Order & Verification Checklist

Track progress step-by-step (do **not** skip tests or anti-leakage checks between fixes):

- [ ] **Step 1 — Fix 1 (`requested_items` multi-part schema)**
  - Implement in [src/evaluation/capstone_benchmark.py](../src/evaluation/capstone_benchmark.py) + add unit tests in [tests/test_capstone_benchmark.py](../tests/test_capstone_benchmark.py).
  - Run `.venv\Scripts\python.exe -m pytest -q` (must pass 100%, including `test_no_benchmark_leakage_in_source`).
- [ ] **Step 2 — Fix 2 (Offline CPU Docling cache + extremum fallback)**
  - Add `/models/` to `.gitignore`; download `layout` + `tableformer` into `models/docling/`.
  - Wire `--docling-artifacts-path` + selective table extraction + `run_extremum_qa` fallback + tests.
  - Smoke-test Docling offline on `Q07` (`El Paso p.133`) and `U02` (`BeiGene p.5`).
- [ ] **Step 3 — Fix 3 (`300 DPI` + contrast scan preprocessing)**
  - Add `preprocess_scan_for_ocr()` + borderline-scan re-OCR in `build_index()` + unit tests.
  - Rebuild index (`--retrieve-only`) and verify OCR readability gains on `Q17` (`p.48`) and `U04` (`p.6`).
- [ ] **Step 4 — Fix 4 (Tighter figure crops + Markdown `aux` text for VLM)**
  - Update `prepare_visual_crops()` and `ask_vlm_model()` + unit tests.
- [ ] **Step 5 — Full Unbiased Run 5 Benchmark + Unseen Smoke Test (`U01–U07`)**
  - Run full 450-page dual-route benchmark:
    ```powershell
    .venv\Scripts\python.exe -m src.evaluation.capstone_benchmark --use-docling --docling-artifacts-path models\docling
    ```
  - Run unseen smoke test (`U01–U07`) against the same index.
  - Verify: **`0` CUDA OOMs**, live peak VRAM **`< 3.2 GB`**, **`100%` refusal (`4/4` + `2/2`)**, **`100%` calculation (`3/3` + `1/1`)**, and audit every answer honestly.
- [ ] **Step 6 — Sync Reports & Git Hygiene**
  - Update [data/CAPSTONE_CROSS_STORY_COMPARISON.md](../data/CAPSTONE_CROSS_STORY_COMPARISON.md), [docs/visual-findings.md](visual-findings.md), [docs/reports/STORY_RUN_JOURNEY.md](reports/STORY_RUN_JOURNEY.md), and [AGENTS.md](../AGENTS.md).
  - Run `git status -s` to confirm zero PDFs, `models/`, `tessdata/`, or `results/` files are staged.

---

## 4. Target Unbiased Scorecard (Strictly on 4 GB RTX 3050)

| Metric | Run 4 Zero-Bias *(Current)* | Target After Fixes 1–4 *(4 GB VRAM)* | Target After Fix 5 *(+ Story 2 Hybrid)* |
| :--- | :---: | :---: | :---: |
| **Strict Answerable QA (`Q01–Q20`)** | `60.0%` (`12/20`) | **`80–85%`** (`16–17/20`) | **`85–90%`** (`17–18/20`) |
| **Answerable QA w/ Partial** | `95.0%` (`19/20`, `1` miss) | **`100.0%`** (`20/20`, **`0` full misses**) | **`100.0%`** (`20/20`) |
| **Unseen Generalization (`U01–U05`)** | `60.0%` (`3/5` · `80%` w/ part.) | **`80–100%`** (`4–5/5`) | **`80–100%`** (`4–5/5`) |
| **Retrieval (`Hit@1 / Hit@5`)** | `80.0% / 95.0%` | `80.0% / 95.0%` *(CPU FTS5)* | **`>= 90% / >= 95%`** *(Hybrid)* |
| **Calculation (`Q18–Q20` + `U05`)** | `100.0%` (`4/4`) | **`100.0%`** (`4/4`) | **`100.0%`** (`4/4`) |
| **Out-of-Scope Refusal (`Q21–Q24` + `U06–U07`)** | `100.0%` (`6/6`) | **`100.0%`** (`6/6`) | **`100.0%`** (`6/6`) |
| **Peak Live VRAM** | `2.88 GB` (`0` OOM) | **`< 3.1 GB`** (`0` OOM) | **`< 3.5 GB`** (`0` OOM) |
