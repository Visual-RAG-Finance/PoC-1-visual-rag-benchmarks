# PoC 1 Next Improvements & Integration Roadmap

PoC 1 is already complete and strong enough for your advisor review (`80.0%` strict / `95.0%` with partial vs. PoC 3 `30.0%` on identical `4 GB` VRAM). This document separates **what to finish before presenting** (zero code needed) from **the next engineering steps for integration**.

---

## 1. Immediate Pre-Presentation Checklist (Zero Code Needed)

1. **Collect Story 2 (`Pair B`) Numbers:** Ask Pair B to fill in their `[TBD]` column (`Hit@1`, `Hit@5`, `MRR`, `MIN_RELEVANCE_SCORE` refusal rate, indexing time, and VRAM) in [CAPSTONE_CROSS_STORY_COMPARISON.md](../../data/CAPSTONE_CROSS_STORY_COMPARISON.md).
2. **Sync the Eraser QA Flow Diagram (`Step 9b → 10`):** Add the Two-Sided Router branch between `9b. Build Strict Context Prompt` and `10. LLM/VLM Generation` (see Section 4 below).
3. **Commit & Open Clean PR:** Ensure only tracked code, unit tests, and docs are staged (`git status -s` shows zero PDFs, `tessdata/`, or `results/` outputs) and `.venv\Scripts\python.exe -m pytest -q` passes (`57/57`).
4. **Update Jira (`SCRUM-199`, `SCRUM-200`, `SCRUM-201`):** Paste the Run 3 summary from Section 3 below and mark `SCRUM-199`/`200`/`201` Ready/Done for advisor review.

---

## 2. Next Technical Improvements (Prioritized by Impact)

### Priority 1 — Integrate Story 1 + Story 2 Hybrid Retrieval (`SCRUM-196` + `SCRUM-195`)
- **Gap closed:** PoC 1's lightweight SQLite FTS5 BM25 harness reached **`95.0%` Hit@5**, but scored **`80.0%` Hit@1** (vs. PoC 3 `90.0%`) when narrative text shared keywords with a financial table (`Q07` ranked `p.23` above `p.133`, `Q19` ranked `p.64` above `p.3/p.81`).
- **Action:** Wire Story 1's ingestion (`PyMuPDF` + unclipped auto-rotated `Tesseract` + `Docling`) and Two-Sided Router directly onto Story 2's **`BGE-M3` dense + `BM25` + `RRF (k=60)` + `bge-reranker-v2-m3`** retriever.
- **Expected outcome:** Lifts `Hit@1` (`80% -> >= 90%`) while preserving PoC 1's **`2.67×` strict QA advantage** and **`100%` refusal safety**.

### Priority 2 — Fix the Single Remaining Miss (`Q07`: 8-Column Wide Schedule)
- **Gap closed:** `El Paso p.133` has an 8-column multi-year schedule (`2015–2024`) where plain PyMuPDF text drops strict column alignment, causing `run_extremum_qa` on `qwen3:4b` (`think=False`) to return `NOT_COVERED`.
- **Action:**
  - Bundle **Docling TableFormer (`--use-docling`)** weights locally in the Docker/offline asset cache so multi-column tables parse into clean Markdown headers at ingestion (`100%` CPU).
  - Filter `run_extremum_qa` inputs to table-dense pages (avoiding narrative distractors like `p.23`) and add a fallback QA pass if structured series extraction returns `NOT_COVERED`.

### Priority 3 — Close the 3 Remaining Visual Partials (`Q08`, `Q12`, `Q13`)
- **`Q13` (missing `$244 / $197 / $176` in VLM):** Notice that Text (`qwen3:4b`) already got **`Q13` 100% strict** because those values exist on `MSCI p.52`. Adding a **Text + VLM confirmation branch** when high-confidence chart series appear in extracted page text recovers `Q13` even on 4 GB hardware.
- **`Q08` (`in thousands` scale & `160%` vs `122%`) and `Q12` (`4Q'24` vs `May`):**
  - Tighter chart-only cropping (excluding surrounding slide title/footnotes) sharpens thin x-axis month labels (`May`) on `qwen2.5vl:3b`.
  - On the **production server (`>= 8 GB` VRAM)**, upgrading the visual route from `qwen2.5vl:3b` to **`qwen2.5vl:7b`** (`8/8` on `SCRUM-200`) or pre-generating ingestion figure descriptions (`RQ Worker` Step 4) removes this `3B` visual fine-print ceiling.

### Priority 4 — Phase 2 Readiness (Khmer Scanned PDFs)
- Keep the `ocr_quality < 0.38` visual-crop fallback active so Phase 2 Khmer scanned PDFs (where English Tesseract fails) automatically route upright `<= 1536 px` crops to a multilingual VLM without changing the pipeline architecture.

---

## 3. Ready-to-Paste Jira Update (`SCRUM-199` / `SCRUM-200` / `SCRUM-201`)

> **PoC 1 Run 3 Final Results (450-Page / 24-Question Capstone Benchmark on 4 GB RTX 3050, `qwen3:4b` + `qwen2.5vl:3b`):**
> - **Strict Answerable QA (`Q01–Q20`):** **`80.0%` (`16/20`)**, **`95.0%` (`19/20`)** with partial — **`2.67×` higher** than PoC 3 (`ColQwen2` `30.0%` strict / `50.0%` w/ partial). Only `Q07` (8-col wide table without cached Docling weights) missed.
> - **Category Breakdown:** `digital_prose` `4/4` (`100%`), `scanned_page` `4/4` (`100%`), `calculation` `3/3` (`100%` via AST Python Calc), `visual_chart` `3/5` strict (`5/5` w/ partial), `complex_table` `2/4` strict (`+1` partial), `out_of_scope` **`4/4` (`100%`) across all 3 tracks** (Text, Crop VLM, Routed).
> - **CPU Indexing & Hardware:** **`64.60 s` CPU** (`15.5×` faster than PoC 3's `16.69 min` GPU; zero GPU required), **`2.07 MB`** SQLite index (`40.1×` smaller than PoC 3's `83.02 MB`), **`2.85 GB` (`2,921 MiB`)** live peak VRAM (`0` OOMs), **`14.28 s/query`** routed latency (vs. PoC 3 `20.12 s/query`), **`80.0%` Hit@1 / `95.0%` Hit@5 / `0.867` MRR** on CPU FTS5.
> - **Verdict:** Adopt **Story 1 + Story 2** for Phase 1; defer end-to-end Vision-First (`ColQwen2`) to Phase 2. Reports in `docs/visual-findings.md` and `docs/reports/`.

---

## 4. Eraser Architecture Diagram Sync Note (`QA Flow Step 9b → 10`)

Update the Eraser QA diagram so `9b. Build Strict Context Prompt` does **not** send every query blindly to text-only `Qwen3`:

```mermaid
flowchart LR
    S9b["9b. Build Strict Context Prompt"] --> Router{"PoC 1 Two-Sided Router\n(ocr_quality >= 0.38 & no visual chart)?"}
    Router -->|"Yes (Text / Ruled Table / Clean Scan)"| S10a["10a. qwen3:4b / 8b (+ AST Calc if math)"]
    Router -->|"No (Chart / Embedded Raster / Degraded Scan)"| S10b["10b. Pixel-Trimmed Upright Crop <= 1536 px\n+ Page Text Aux -> qwen2.5vl:3b / 7b"]
    S10a --> S11["11. Metadata-Only Citation Verification\n+ Backend NOT_COVERED Gate"]
    S10b --> S11
```
