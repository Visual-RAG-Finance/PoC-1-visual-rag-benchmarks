# Group 24 — Capstone I Cross-Story PoC Comparison (`450`-Page Shared Corpus)

> **Shared Benchmark:** 7 Financial PDFs (`450` pages) · **24 Shared Questions** (`data/questions.json`, commit `b102fee`)  
> **Pairs:**
> - **Story 1 — Pair A (`poc-visual/`):** Taing Sothyvan, Hem Eamsocheat *(Parsing + `Qwen3` vs. Visual Crops + `Qwen2.5-VL`)*
> - **Story 2 — Pair B (`poc-retrieval/`):** Seu PuthPissoth, Yeat David *(Hybrid `BGE-M3 + BM25 + RRF + bge-reranker-v2-m3`)*
> - **Story 3 — Pair C (`poc-vision-rag/`):** Saoly Thang, Tiek Chhunhour *(Vision-First `ColQwen2` + `Qwen2.5-VL`)* — **Pre-filled**

---

## How to Fill This Out (For Pair A & Pair B)

1. Confirm you ran against the **exact same 7 PDFs (`450` pages)** and **24 questions (`Q01–Q24`)** from `data/questions.json`.
2. Fill in your `[TBD]` cells in Tables 1–3 and add 2–3 key takeaways in Section 4.
3. Send the updated Markdown back so we can merge it into the final Capstone I slide deck and `vision-first-findings.md`.

---

## 1. Overall Cross-Story Scorecard

| Dimension | Story 1 *(Pair A — Visual Reading)* | Story 2 *(Pair B — Hybrid Retrieval)* | Story 3 *(Pair C — Vision-First `ColQwen2`)* |
| :--- | :---: | :---: | :--- |
| **Core Stack** | `PyMuPDF + Tesseract + Qwen3:4b (AST Calc)` vs. `Upright Crops + Text Aux + Qwen2.5-VL:3b` *(Docling opt-in)* | `BGE-M3 + BM25/FTS + RRF + bge-reranker-v2-m3` | `ColQwen2` (4-bit NF4) + `Qwen2.5-VL:3b` (`768 px`) |
| **Retrieval Hit@1** | **`80.0%`** (`16/20`, SQLite FTS5 BM25 + heading/Appendix boost + auto-rot OCR) | *[TBD]* | **`90.0%`** (`18/20`) |
| **Retrieval Hit@5 / Recall@5** | **`95.0%` Hit@5** (`19/20`) · **`92.5%` Recall@5** | *[TBD]* | **`95.0%`** (`19/20`) |
| **Retrieval MRR** | **`0.867`** | *[TBD]* | **`0.925`** |
| **QA Accuracy (20 Answerable)** | **Routed: `80.0%` strict** (`16/20`, **`95.0%`** w/ `+3` partial) · **Text: `70.0%` strict** (`14/20`, `75.0%` w/ `+1` partial) · **Crop VLM: `25.0%` strict** (`5/20`, `70.0%` w/ `+9` partial) | *N/A or TBD* | **`30.0%` strict** (`6/20`) · `50.0%` w/ partial (`+4` partial) |
| **Out-of-Scope Refusal (`Q21–Q24`)** | **`100.0%` across all tracks** (`4/4` `NOT_COVERED` on Text, Crop VLM, and Routed) | *[TBD — `MIN_RELEVANCE_SCORE`]* | **`75.0%`** (`3/4` `NOT_COVERED`; `Q24` year trap) |
| **Peak VRAM / RAM** | **`2.85 GB` live VRAM** (`2,921 MiB` `qwen2.5vl:3b` / `2,341 MiB` `qwen3:4b` @ `4K` ctx) · `335.2 MB` runner RAM | *[TBD]* | **`2.93 GB` VRAM** (4-bit GPU) · `82.8 MB` index RAM |
| **Index / Parse Time (`450p`)** | **`64.60s`** (`57.78s` unclipped Tesseract OCR + 90°/270° auto-rotation + `6.82s` PyMuPDF/FTS5; Docling opt-in) | *[TBD]* | **`16.69 min`** (4-bit GPU) · `40.50s` PNG render |
| **Index Disk Size (`450p`)** | **`2.07 MB`** (`index.sqlite` FTS5) · `15.56 MB` crop PNGs | *[TBD]* | **`83.02 MB`** (`339,142` patch vectors) |
| **Avg Query Latency** | **`14.28s/query` routed** (`0.004s` ret · `13.01s` Text · `11.79s` VLM) | *[TBD]* | **`20.12s/query`** (`1.29s` ret + `18.83s` GPU VLM) |
| **Role in Final System** | **Core ingestion parser (`PyMuPDF + Docling + Tesseract`) + Text-vs-VLM routing & citation/refusal checks** | *[TBD]* | **Defer full-page VLM to Phase 2; use selective crop/scan routing** |

---

## 2. Per-Category Accuracy Comparison (`24` Shared Questions)

| Category | Qs | Story 1 — Text (`Qwen3`) | Story 1 — Visual Crop (`Qwen2.5-VL`) | Story 1 — Routed *(Active)* | Story 2 — Hybrid (`Recall@5 / MRR`) | Story 3 — Retrieval (`Hit@1 / Hit@5`) | Story 3 — VLM QA (`Strict`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_prose`** (`Q01–Q04`) | 4 | **100.0%** (`4/4`) | **50.0%** (`2/4`, `2` partial) | **100.0%** (`4/4`) | *[TBD]* | **100% / 100%** (`1.000`) | **75.0%** (`3/4`, `1` partial) |
| **`complex_table`** (`Q05–Q08`) | 4 | **50.0%** (`2/4`, `1` partial) | **0.0%** (`0/4`, `2` partial) | **50.0%** (`2/4`, `1` partial) | *[TBD]* | **100% / 100%** (`1.000`) | **25.0%** (`1/4`, `3` false refusal) |
| **`visual_chart`** (`Q09–Q13`) | 5 | **20.0%** (`1/5`) | **60.0%** (`3/5`, `2` partial) | **60.0%** (`3/5`, `2` partial = `100%` w/ part.) | *[TBD]* | **100% / 100%** (`1.000`) | **20.0%** (`1/5`, `2` partial) |
| **`scanned_page`** (`Q14–Q17`) | 4 | **100.0%** (`4/4`) | **0.0%** (`0/4`, `2` partial) | **100.0%** (`4/4`) | *[TBD]* | **75.0% / 100%** (`0.875`) | **25.0%** (`1/4`, `1` partial) |
| **`calculation`** (`Q18–Q20`) | 3 | **100.0%** (`3/3`) | **0.0%** (`0/3`, `1` partial) | **100.0%** (`3/3`) | *[TBD]* | **66.7% / 66.7%** (`0.667`) | **0.0%** (`0/3`) |
| **`out_of_scope`** (`Q21–Q24`) | 4 | **100.0% refusal** (`4/4`) | **100.0% refusal** (`4/4`) | **100.0% refusal** (`4/4`) | *[TBD]* | — | **75.0% refusal** (`3/4`) |
| **Overall** | **24** | **70.0% ans. (`14/20`) · 75.0% total (`18/24`)** | **25.0% ans. (`5/20`) · 37.5% total (`9/24`)** | **80.0% ans. (`16/20`; `95.0%` w/ partial) · 83.3% total (`20/24`)** | *[TBD]* | **90.0% / 95.0% (`0.925`)** | **30.0% ans. (`6/20`) · 37.5% total (`9/24`)** |

---

## 3. Hardware, Storage & Latency Comparison (`450` Pages)

| Track & Hardware Tier | Precision / Setup | Prep / Index Time (`450p`) | Peak VRAM / RAM | Disk Footprint | Avg Query Latency | Fits 4 GB Laptop? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Story 1 (Pair A)** — RTX 3050 4 GB | `PyMuPDF (compact) + Tesseract + qwen3:4b` / `qwen2.5vl:3b` (`<=1536 px` upright crops, text aux, AST calc) | **`64.60s`** (`57.78s` OCR+rot + `6.82s` FTS5) | **`2.85 GB` live VRAM** (`2,921 MiB` VLM / `2,341 MiB` text @ `4K` ctx) · `335.2 MB` RAM | **`2.07 MB`** SQLite + `15.56 MB` crops | **`14.28s`** routed (`13.01s` Text · `11.79s` VLM) | **Yes** (`0` OOM, `keep_alive` batch unload) |
| **Story 2 (Pair B)** — *[Hardware]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **4-bit NF4** + `qwen2.5vl:3b` (`768 px`) | `40.50s` render + **`16.69 min`** index | **`2.93 GB` VRAM** | `142.1 MB` PNG + **`83.02 MB`** idx | **`20.12s`** (`1.29s` ret + `18.83s` VLM) | **Yes** (`0` OOM, `~1.17 GiB` free) |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **FP16** *(20p probe)* | `~2.44 hrs` projected (`8.76×` slower) | **`4.97 GB` VRAM** *(spill / OOM)* | `~83 MB` idx | — | **No** (exceeds 4 GB at load) |
| **Story 3 (Pair C)** — CPU-only | `ColQwen2` **BF16** *(4p probe)* + CPU VLM | `~17.24 hrs` projected (`62.0×` slower) | CPU RAM | `~83 MB` idx | `67.7–86.5s` VLM (1 img) | N/A (too slow) |

---

## 4. Key Failure Modes & Architecture Takeaway (Per Pair)

### Story 1 — Pair A (`poc-visual/`)
- **Where `PyMuPDF + Tesseract + Qwen3` (+ AST Python Calculator) succeeded / failed:**
  - *Note:* The 450-page Run 3 used rotation-aware compacted PyMuPDF text (`sort=(rotation == 0)`), unclipped rotated Tesseract OCR (`pix.pdfocr_tobytes()` when `rotation != 0`) with 90°/270° readability auto-rotation, and non-TOC `Appendix/Statement N` retrieval boosting (Docling opt-in via `--use-docling` when weights are cached; Docling single-case results remain in `SCRUM-199`).
  - **Reached `80.0%` strict (`16/20`, `95.0%` w/ partial on Routed) — `2.67×` PoC 3 strict QA (`30.0%`):** Scored **`4/4` (`100%`)** on `digital_prose`, **`4/4` (`100%`)** on `scanned_page` (`Q14–Q17`, including sideways Rwanda `p.48` at Rank #1), **`3/3` (`100%`)** on `calculation` (`Q18–Q20`, vs. `0/3` in Run 1 & PoC 3) via AST-safe Python arithmetic + ratio `%` normalization, and **`4/4` (`100%`) out-of-scope refusal** across all 3 tracks (`Text`, `Crop VLM`, and `Routed`).
  - **Remaining single failure (`Q07`):** El Paso `p.133` 8-column multi-year schedule (`19` total columns across two pages, `2021` max) returned `NOT_COVERED` in 2-step `run_extremum_qa` on `qwen3:4b` (`think=False`) because `p.23` distractor narrative and wide 8-column alignment confused JSON series extraction.
- **Where `Visual Crops + Multimodal Text Aux + Qwen2.5-VL` helped:**
  - **Pixel-space upright slide trimming (`trim_whitespace_pil`) + extracted text aux** eliminated `page.get_text("blocks")` clipping on `rot=90` slides (`Q09`, `Q10`) and taught `qwen2.5vl:3b` accounting negative parentheses & fiscal-year checks, lifting `visual_chart` from `20.0% -> 60.0%` strict (`100.0%` w/ partial `3/5` strict + `2/5` partial: `Q09`, `Q10`, `Q11` strict; `Q12` fixed `(0)%/(3)%/(7)%/(8)%`, `Q13` fixed `MSCI > S&P 500 > Financials` ranking) and lifting VLM refusal to **`4/4` (`100%`)** (`Q24` year trap caught).
  - **4 GB hardware finding:** `qwen3:4b` `think=True` at `6K–8K` ctx spills `40–45%` to CPU on 4 GB VRAM (`125–300s/query`), whereas `think=False` @ `4K` ctx + AST-safe Python calculator + pixel-trimmed single crops (`<= 1536 px`) runs with `0` OOMs at `2,921 MiB` (`2.85 GB`) live VRAM and `14.28s/query` routed latency.
- **Recommended routing rule (see [docs/visual-findings.md](../docs/visual-findings.md)):**
  - **Digital prose, complex tables, calculations, and clean upright scans (`ocr_quality >= 0.38`):** route to **Text (`Docling / PyMuPDF + Tesseract -> Qwen3` + AST Python Calculator)** for exact numbers (`100%` on prose, scans, and calculations) and deterministic citation verification.
  - **Visual charts/graphs, embedded raster slide tables (`1` image `15–80%` of slide), and low-OCR/skewed scans (`ocr_quality < 0.38`):** route **single pixel-trimmed upright crops (`<= 1536 px`) + auxiliary page text** to **`Qwen2.5-VL` (`3b` default, `7b` if VRAM >= 8 GB)**, unloading between model batches on 4 GB GPUs.
  - **Out-of-scope gate:** enforce backend advice/forecast/entity checks (`Q21`–`Q23`) before generation, and pass extracted page text + fiscal-year instructions on both routes so `Q24`-style traps are rejected (`100%`).

### Story 2 — Pair B (`poc-retrieval/`)
- **Dense vs. BM25 vs. Hybrid+Reranker impact:** *[TBD]*
- **Recommended `MIN_RELEVANCE_SCORE` threshold:** *[TBD]*
- **Financial punctuation / table token findings:** *[TBD]*

### Story 3 — Pair C (`poc-vision-rag/`) *(Pre-filled)*
- **`ColQwen2` 4-bit retrieval is strong (`95.0%` Hit@3/5, `MRR 0.925`):** Placed the exact target page in Top-3 for `19/20` answerable questions (including `4/4` on zero-text & image-heavy scans) while fitting inside `2.93 GB` VRAM.
- **`qwen2.5vl:3b` @ `768 px` full-page reading is the bottleneck (`30.0%` strict QA):** Shrinking full pages to `768 px` to avoid 4 GB VRAM OOM blurred dense tables and scans, causing `7` false `NOT_COVERED` refusals and `6` chart/column/math errors (`13/14` total failures).
- **Verdict (`SCRUM-209`):** **Defer full end-to-end Vision-First RAG to Phase 2.** Use Story 1 + Story 2 as the core text/table pipeline and route only visual charts and zero-text scanned pages as **high-resolution cropped regions** (not `768 px` full pages) to `Qwen2.5-VL`.
