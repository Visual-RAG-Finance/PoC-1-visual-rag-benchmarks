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
| **Core Stack** | `Dynamic PDF Discovery + PyMuPDF + Offline Docling TableFormer + 240 DPI Tesseract + Qwen3:4b (AST Calc + requested_items)` vs. `Upright Crops + Text Aux + Qwen2.5-VL:3b` *(zero hardcoded issuers/prompts; **7/7 Ingestion Fidelity PASS**)* | `BGE-M3 + BM25/FTS + RRF + bge-reranker-v2-m3` | `ColQwen2` (4-bit NF4) + `Qwen2.5-VL:3b` (`768 px`) |
| **Retrieval Hit@1** | **`80.0%`** (`16/20`, dynamic doc profiling + FTS5 BM25 + heading/section boost + auto-rot OCR) | *[TBD]* | **`90.0%`** (`18/20`) |
| **Retrieval Hit@5 / Recall@5** | **`95.0%` Hit@5** (`19/20`) · **`92.5%` Recall@5** | *[TBD]* | **`95.0%`** (`19/20`) |
| **Retrieval MRR** | **`0.867`** | *[TBD]* | **`0.925`** |
| **QA Accuracy (20 Answerable)** | **Routed (Run 5b Zero-Bias + Docling): `65.0%` strict** (`13/20`, **`95.0%`** w/ `+6` partial) · **Text: `60.0%` strict** (`12/20`, `75.0%` w/ `+3` partial) · **Crop VLM: `30.0%` strict** (`6/20`, `75.0%` w/ `+9` partial) *(Unseen `U01–U07`: **`80.0%` strict** `4/5`, `100%` Hit@1, `100%` refusal)* | *N/A or TBD* | **`30.0%` strict** (`6/20`) · `50.0%` w/ partial (`+4` partial) |
| **Out-of-Scope Refusal (`Q21–Q24`)** | **Run 4: `100.0%` all tracks (`4/4`)** · **Run 5b: `100.0%` VLM (`4/4`), `75.0%` Text (`3/4`)** · **Unseen `U06–U07`: `100.0%` (`2/2`)** | *[TBD — `MIN_RELEVANCE_SCORE`]* | **`75.0%`** (`3/4` `NOT_COVERED`; `Q24` year trap) |
| **Peak VRAM / RAM** | **`2.85 GB` live VRAM** (`2,923 MiB` `qwen2.5vl:3b` / `2,337 MiB` `qwen3:4b` @ `4K` ctx) · `338.2 MB` runner RAM | *[TBD]* | **`2.93 GB` VRAM** (4-bit GPU) · `82.8 MB` index RAM |
| **Index / Parse Time (`450p`)** | **`107.52s`** (`96.34s` unclipped auto-rot + `240 DPI` RGB rescue OCR + `11.19s` dynamic PyMuPDF/FTS5; offline Docling `models/docling/` on CPU) | *[TBD]* | **`16.69 min`** (4-bit GPU) · `40.50s` PNG render |
| **Index Disk Size (`450p`)** | **`2.39 MB`** (`index.sqlite` FTS5 + dynamic `documents` table) · `15.15 MB` crop PNGs | *[TBD]* | **`83.02 MB`** (`339,142` patch vectors) |
| **Avg Query Latency** | **`12.58s/q` (Run 4 PyMuPDF)** · **`20.50s/q` (Run 5b w/ Docling + `requested_items`)** (`0.007s` ret) | *[TBD]* | **`20.12s/query`** (`1.29s` ret + `18.83s` GPU VLM) |
| **Role in Final System** | **Core ingestion parser (`PyMuPDF + Docling + Tesseract`) + Text-vs-VLM routing & citation/refusal checks** | *[TBD]* | **Defer full-page VLM to Phase 2; use selective crop/scan routing** |

---

## 2. Per-Category Accuracy Comparison (`24` Shared Questions)

| Category | Qs | Story 1 — Text (`Qwen3`) | Story 1 — Visual Crop (`Qwen2.5-VL`) | Story 1 — Routed *(Active)* | Story 2 — Hybrid (`Recall@5 / MRR`) | Story 3 — Retrieval (`Hit@1 / Hit@5`) | Story 3 — VLM QA (`Strict`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_prose`** (`Q01–Q04`) | 4 | **75.0%** (`3/4`, `1` partial) | **75.0%** (`3/4`, `1` partial) | **75.0%** (`3/4`, `1` partial = `100%` w/ part.) | *[TBD]* | **100% / 100%** (`1.000`) | **75.0%** (`3/4`, `1` partial) |
| **`complex_table`** (`Q05–Q08`) | 4 | **50.0%** (`2/4`, `1` partial) | **0.0%** (`0/4`, `2` partial) | **50.0%** (`2/4`, `1` partial = `75%` w/ part.) | *[TBD]* | **100% / 100%** (`1.000`) | **25.0%** (`1/4`, `3` false refusal) |
| **`visual_chart`** (`Q09–Q13`) | 5 | **20.0%** (`1/5`, `Q13` strict!) | **60.0%** (`3/5`, `2` partial) | **60.0%** (`3/5`, `2` partial = `100%` w/ part.) | *[TBD]* | **100% / 100%** (`1.000`) | **20.0%** (`1/5`, `2` partial) |
| **`scanned_page`** (`Q14–Q17`) | 4 | **75.0%** (`3/4`, `1` partial) | **0.0%** (`0/4`, `3` partial) | **75.0%** (`3/4`, `1` partial = `100%` w/ part.) | *[TBD]* | **75.0% / 100%** (`0.875`) | **25.0%** (`1/4`, `1` partial) |
| **`calculation`** (`Q18–Q20`) | 3 | **66.7%** (`2/3`, `1` partial) *(Run 4: `3/3`)* | **0.0%** (`0/3`, `1` partial) | **66.7%** (`2/3`, `1` partial = `100%` w/ part.) | *[TBD]* | **66.7% / 66.7%** (`0.667`) | **0.0%** (`0/3`) |
| **`out_of_scope`** (`Q21–Q24`) | 4 | **75.0%** (`3/4`; Run 4: `4/4`) | **100.0% refusal** (`4/4`) | **75.0%** (`3/4`; Run 4: `4/4`) | *[TBD]* | — | **75.0% refusal** (`3/4`) |
| **Overall** | **24** | **60.0% ans. (`12/20`) · 62.5% total (`15/24`)** | **30.0% ans. (`6/20`) · 41.7% total (`10/24`)** | **65.0% ans. (`13/20`; `95.0%` w/ partial) · 66.7% total (`16/24`)** | *[TBD]* | **90.0% / 95.0% (`0.925`)** | **30.0% ans. (`6/20`) · 37.5% total (`9/24`)** |

---

## 3. Hardware, Storage & Latency Comparison (`450` Pages)

| Track & Hardware Tier | Precision / Setup | Prep / Index Time (`450p`) | Peak VRAM / RAM | Disk Footprint | Avg Query Latency | Fits 4 GB Laptop? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Story 1 (Pair A)** — RTX 3050 4 GB | `Dynamic Discovery + PyMuPDF + Tesseract + qwen3:4b` / `qwen2.5vl:3b` (`<=1536 px` upright crops, text aux, AST calc) | **`65.71s`** (`58.94s` OCR+rot + `6.77s` FTS5) | **`2.88 GB` live VRAM** (`2,945 MiB` VLM / `2,341 MiB` text @ `4K` ctx) · `312.9 MB` RAM | **`2.39 MB`** SQLite + `15.15 MB` crops | **`12.58s`** routed (`10.46s` Text · `11.59s` VLM) | **Yes** (`0` OOM, `keep_alive` batch unload) |
| **Story 2 (Pair B)** — *[Hardware]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **4-bit NF4** + `qwen2.5vl:3b` (`768 px`) | `40.50s` render + **`16.69 min`** index | **`2.93 GB` VRAM** | `142.1 MB` PNG + **`83.02 MB`** idx | **`20.12s`** (`1.29s` ret + `18.83s` VLM) | **Yes** (`0` OOM, `~1.17 GiB` free) |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **FP16** *(20p probe)* | `~2.44 hrs` projected (`8.76×` slower) | **`4.97 GB` VRAM** *(spill / OOM)* | `~83 MB` idx | — | **No** (exceeds 4 GB at load) |
| **Story 3 (Pair C)** — CPU-only | `ColQwen2` **BF16** *(4p probe)* + CPU VLM | `~17.24 hrs` projected (`62.0×` slower) | CPU RAM | `~83 MB` idx | `67.7–86.5s` VLM (1 img) | N/A (too slow) |

---

## 4. Key Failure Modes & Architecture Takeaway (Per Pair)

### Story 1 — Pair A (`poc-visual/`)
- **Zero-bias & dynamic verification (Run 4, `20261211T060830Z-capstone-450p`):**
  - After auditing Run 3 (`80.0%` strict / `95.0%` w/ partial), we removed the static 7-PDF issuer table (`CAPSTONE_DOCUMENTS`), corpus-specific OCR vocabulary, hardcoded future-year regexes (`202[6-9]`), and all benchmark-derived prompt examples — enforced by an automated anti-leakage guardrail test (`test_no_benchmark_leakage_in_source` in `tests/test_capstone_benchmark.py`, `59/59` tests green).
  - With **100% dynamic PDF discovery and auto-extracted document profiles**, Run 4 maintained identical CPU retrieval (**`80.0%` Hit@1, `95.0%` Hit@5, `0.867` MRR**), **`3/3` (`100%`) AST calculation**, **`4/4` (`100%`) refusal across all 3 tracks**, and achieved **`60.0%` strict (`12/20`) / `95.0%` w/ partial (`19/20`, only `Q07` missed)** — still **`2.0×` PoC 3 strict QA (`30.0%`)** at **`12.58s/query`** and `2.88 GB` live VRAM.
  - **Unseen-question smoke test (`U01–U07`, 7 brand-new questions on unseen pages/metrics):** Achieved **`5/5` (`100%`) Hit@1**, **`3/5` (`60.0%`) strict (`4/5` = `80.0%` w/ partial)**, **`1/1` (`100%`)** on unseen AST Balance Sheet math (`41.92%`, `+$12,397M`, `+3.52%`, where VLM hallucinated `10.2%`), and **`2/2` (`100%`)** on unseen out-of-scope traps (`Amazon FY2030` forecast + `Apple FY2025` year trap).
- **Where `PyMuPDF + Tesseract + Qwen3` (+ AST Python Calculator) succeeded / failed:**
  - *Note:* Run 4 used rotation-aware compacted PyMuPDF text (`sort=(rotation == 0)`), unclipped rotated Tesseract OCR (`pix.pdfocr_tobytes()` when `rotation != 0`) with 90°/270° readability auto-rotation, and non-TOC section boosting (Docling opt-in via `--use-docling` when weights are cached; Docling single-case results remain in `SCRUM-199`).
  - **Remaining single miss (`Q07`) & 4B completeness partials:** El Paso `p.133` 8-column schedule ranked #1 dynamically in Run 4, but raw PyMuPDF text alignment without Docling weights still caused `NOT_COVERED` in `run_extremum_qa` on `qwen3:4b`. Multi-part answers on `Q01`, `Q05`, and `Q15` were partial (`qwen3:4b` `think=False` omitted one sub-item like stock code or GAAP EPS), and `Q17` (`q=0.378 < 0.38`) routed to VLM (`60` days partial).
- **Where `Visual Crops + Multimodal Text Aux + Qwen2.5-VL` helped:**
  - **Pixel-space upright slide trimming (`trim_whitespace_pil`) + extracted text aux** eliminated `page.get_text("blocks")` clipping on `rot=90` slides (`Q09`, `Q10`) and preserved accounting parentheses & fiscal-year checks without any benchmark examples, holding `visual_chart` at **`60.0%` strict (`100.0%` w/ partial: `Q09–Q11` strict; `Q12` `(0)%/(3)%/(7)%/(8)%`, `Q13` ranking exact)** and VLM refusal at **`4/4` (`100%`)**.
  - **4 GB hardware finding:** `qwen3:4b` `think=True` at `6K–8K` ctx spills `40–45%` to CPU on 4 GB VRAM (`125–300s/query`), whereas `think=False` @ `4K` ctx + AST-safe Python calculator + pixel-trimmed single crops (`<= 1536 px`) runs with `0` OOMs at `2,945 MiB` (`2.88 GB`) live VRAM and `12.58s/query` routed latency.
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
