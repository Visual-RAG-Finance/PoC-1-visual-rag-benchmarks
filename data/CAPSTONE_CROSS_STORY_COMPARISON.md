# Group 24 — Capstone I Cross-Story PoC Comparison (`450`-Page Shared Corpus)

> **Shared Benchmark:** 7 Financial PDFs (`450` pages) · **24 Shared Questions** (`data/questions.json`, commit `b102fee`)  
> **Pairs:**
> - **Story 1 — Pair A (`poc-visual/`):** Taing Sothyvan, Hem Eamsocheat *(Parsing + `Qwen3` vs. Visual Crops + `Qwen2.5-VL`)*
> - **Story 2 — Pair B (`poc-retrieval/`):** Seu PuthPissoth, Yeat David *(Hybrid `BGE-M3 + BM25 + RRF + bge-reranker-v2-m3`)*
> - **Story 3 — Pair C (`poc-vision-rag/`):** Saoly Thang, Tiek Chhunhour *(Vision-First `ColQwen2` + `Qwen2.5-VL`)* — **Pre-filled**

---

## How to Fill This Out (For Pair A & Pair B)

**Pair A preparation status, 11 December 2026:** The shared runtime suite and offline scoring workflow are prepared in [the run guide](../docs/CAPSTONE_RUN.md). Actual PDF/450-page validation, model runs, human scoring, and resource measurements are pending. The earlier eight-case 7/8 strict result uses different inputs and cannot fill this table.

**Method note:** Pair A's prepared comparators use PyMuPDF/Tesseract text versus 160 DPI full-page images, with the same first three pages from lexical top-five retrieval. They do not test native Docling or high-resolution region crops. The crop cells below remain pending unless a separate crop experiment is run; record full-page results in separately labelled columns/rows. Keep raw retrieval ranks separate from later evidence selection. Pair C's prefilled numbers remain submitted results pending cross-pair evidence/rubric checks.

**Metric note:** Hit@5 means at least one annotated target page appears in the top five. Annotated-page Recall@5 averages the fraction of annotated pages retrieved per answerable question. They differ for multi-page lists. Pair A also reports complete annotated-target-set coverage and MRR@5 (first target rank, truncated to five). Confirm each pair's definitions before treating the values as directly comparable. QA uses 20 answerable questions; refusal uses four; combined success uses 24. Count partial answers separately from strict passes.

1. Confirm you ran against the **exact same 7 PDFs (`450` pages)** and **24 questions (`Q01–Q24`)** from `data/questions.json`.
2. Fill in your `[TBD]` cells in Tables 1–3 and add 2–3 key takeaways in Section 4.
3. Send the updated Markdown back so we can merge it into the final Capstone I slide deck and `vision-first-findings.md`.

---

## 1. Overall Cross-Story Scorecard

| Dimension | Story 1 *(Pair A — Visual Reading)* | Story 2 *(Pair B — Hybrid Retrieval)* | Story 3 *(Pair C — Vision-First `ColQwen2`)* |
| :--- | :---: | :---: | :--- |
| **Core Stack** | `PyMuPDF + Docling + Tesseract + Qwen3` vs. `Crops + Qwen2.5-VL` | `BGE-M3 + BM25/FTS + RRF + bge-reranker-v2-m3` | `ColQwen2` (4-bit NF4) + `Qwen2.5-VL:3b` (`768 px`) |
| **Retrieval Hit@1** | *N/A or TBD* | *[TBD]* | **`90.0%`** (`18/20`) |
| **Retrieval Hit@5 / Recall@5** | *N/A or TBD* | *[TBD]* | **`95.0%`** (`19/20`) |
| **Retrieval MRR** | *N/A or TBD* | *[TBD]* | **`0.925`** |
| **QA Accuracy (20 Answerable)** | *[TBD — Text vs. Crop VLM]* | *N/A or TBD* | **`30.0%` strict** (`6/20`) · `50.0%` w/ partial (`+4` partial) |
| **Out-of-Scope Refusal (`Q21–Q24`)** | *[TBD]* | *[TBD — `MIN_RELEVANCE_SCORE`]* | **`75.0%`** (`3/4` `NOT_COVERED`; `Q24` year trap) |
| **Peak VRAM / RAM** | *[TBD]* | *[TBD]* | **`2.93 GB` VRAM** (4-bit GPU) · `82.8 MB` index RAM |
| **Index / Parse Time (`450p`)** | *[TBD]* | *[TBD]* | **`16.69 min`** (4-bit GPU) · `40.50s` PNG render |
| **Index Disk Size (`450p`)** | *[TBD]* | *[TBD]* | **`83.02 MB`** (`339,142` patch vectors) |
| **Avg Query Latency** | *[TBD]* | *[TBD]* | **`20.12s/query`** (`1.29s` ret + `18.83s` GPU VLM) |
| **Role in Final System** | *[TBD]* | *[TBD]* | **Defer full-page VLM to Phase 2; use selective crop/scan routing** |

---

## 2. Per-Category Accuracy Comparison (`24` Shared Questions)

| Category | Qs | Story 1 — Text (`Qwen3`) | Story 1 — Visual Crop (`Qwen2.5-VL`) | Story 2 — Hybrid (`Recall@5 / MRR`) | Story 3 — Retrieval (`Hit@1 / Hit@5`) | Story 3 — VLM QA (`Strict`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_prose`** (`Q01–Q04`) | 4 | *[TBD]* | *[TBD]* | *[TBD]* | **100% / 100%** (`1.000`) | **75.0%** (`3/4`, `1` partial) |
| **`complex_table`** (`Q05–Q08`) | 4 | *[TBD]* | *[TBD]* | *[TBD]* | **100% / 100%** (`1.000`) | **25.0%** (`1/4`, `3` false refusal) |
| **`visual_chart`** (`Q09–Q13`) | 5 | *[TBD]* | *[TBD]* | *[TBD]* | **100% / 100%** (`1.000`) | **20.0%** (`1/5`, `2` partial) |
| **`scanned_page`** (`Q14–Q17`) | 4 | *[TBD]* | *[TBD]* | *[TBD]* | **75.0% / 100%** (`0.875`) | **25.0%** (`1/4`, `1` partial) |
| **`calculation`** (`Q18–Q20`) | 3 | *[TBD]* | *[TBD]* | *[TBD]* | **66.7% / 66.7%** (`0.667`) | **0.0%** (`0/3`) |
| **`out_of_scope`** (`Q21–Q24`) | 4 | *[TBD]* | *[TBD]* | *[TBD]* | — | **75.0% refusal** (`3/4`) |
| **Overall** | **24** | *[TBD]* | *[TBD]* | *[TBD]* | **90.0% / 95.0% (`0.925`)** | **30.0% ans. (`6/20`) · 37.5% total (`9/24`)** |

---

## 3. Hardware, Storage & Latency Comparison (`450` Pages)

| Track & Hardware Tier | Precision / Setup | Prep / Index Time (`450p`) | Peak VRAM / RAM | Disk Footprint | Avg Query Latency | Fits 4 GB Laptop? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Story 1 (Pair A)** — *[Hardware]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Story 2 (Pair B)** — *[Hardware]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **4-bit NF4** + `qwen2.5vl:3b` (`768 px`) | `40.50s` render + **`16.69 min`** index | **`2.93 GB` VRAM** | `142.1 MB` PNG + **`83.02 MB`** idx | **`20.12s`** (`1.29s` ret + `18.83s` VLM) | **Yes** (`0` OOM, `~1.17 GiB` free) |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **FP16** *(20p probe)* | `~2.44 hrs` projected (`8.76×` slower) | **`4.97 GB` VRAM** *(spill / OOM)* | `~83 MB` idx | — | **No** (exceeds 4 GB at load) |
| **Story 3 (Pair C)** — CPU-only | `ColQwen2` **BF16** *(4p probe)* + CPU VLM | `~17.24 hrs` projected (`62.0×` slower) | CPU RAM | `~83 MB` idx | `67.7–86.5s` VLM (1 img) | N/A (too slow) |

---

## 4. Key Failure Modes & Architecture Takeaway (Per Pair)

### Story 1 — Pair A (`poc-visual/`)
- **Where `Docling + Tesseract + Qwen3` succeeded / failed:** *[TBD]*
- **Where `Visual Crops + Qwen2.5-VL` helped:** *[TBD]*
- **Recommended routing rule:** *[TBD]*

### Story 2 — Pair B (`poc-retrieval/`)
- **Dense vs. BM25 vs. Hybrid+Reranker impact:** *[TBD]*
- **Recommended `MIN_RELEVANCE_SCORE` threshold:** *[TBD]*
- **Financial punctuation / table token findings:** *[TBD]*

### Story 3 — Pair C (`poc-vision-rag/`) *(Pre-filled)*
- **`ColQwen2` 4-bit retrieval is strong (`95.0%` Hit@3/5, `MRR 0.925`):** Placed the exact target page in Top-3 for `19/20` answerable questions (including `4/4` on zero-text & image-heavy scans) while fitting inside `2.93 GB` VRAM.
- **`qwen2.5vl:3b` @ `768 px` full-page reading is the bottleneck (`30.0%` strict QA):** Shrinking full pages to `768 px` to avoid 4 GB VRAM OOM blurred dense tables and scans, causing `7` false `NOT_COVERED` refusals and `6` chart/column/math errors (`13/14` total failures).
- **Verdict (`SCRUM-209`):** **Defer full end-to-end Vision-First RAG to Phase 2.** Use Story 1 + Story 2 as the core text/table pipeline and route only visual charts and zero-text scanned pages as **high-resolution cropped regions** (not `768 px` full pages) to `Qwen2.5-VL`.
