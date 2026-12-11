# Group 24 — Capstone I Cross-Story PoC Comparison (`450`-Page Shared Corpus)

> **Shared Benchmark:** 7 Financial PDFs (`450` pages) · **24 Shared Questions** (`data/questions.json`, commit `b102fee`)  
> **Pairs:**
> - **Story 1 — Pair A (`poc-visual/`):** Taing Sothyvan, Hem Eamsocheat *(PyMuPDF/OCR text + `Qwen3` vs. Full-page Images + `Qwen2.5-VL`)*
> - **Story 2 — Pair B (`poc-retrieval/`):** Seu PuthPissoth, Yeat David *(Hybrid `BGE-M3 + BM25 + RRF + bge-reranker-v2-m3`)*
> - **Story 3 — Pair C (`poc-vision-rag/`):** Saoly Thang, Tiek Chhunhour *(Vision-First `ColQwen2` + `Qwen2.5-VL`)* — **Pre-filled**

---

## How to Fill This Out (For Pair A & Pair B)

**Pair A reviewed results, 11 December 2026:** Retrieval PR #13, text PR #14, and completed image retry PR #16 are reviewed in [the shared-results report](../docs/CAPSTONE_SHARED_RESULTS.md) and [case ledger](../docs/evidence/capstone-case-scores.csv). Text strict QA is 9/20; full-page image strict QA is 7/20. Exact refusal is 4/4 and 1/4 respectively. The earlier eight-case 7/8 strict result uses different inputs and remains separate.

**Method note:** Pair A uses PyMuPDF/Tesseract text versus 160 DPI full-page images, with identical first-three selections from lexical top-five retrieval. Text uses context 8192; the completed image retry uses 16384 after the original 8192 request was blocked. Native Docling and region-crop reading remain unmeasured on this shared suite. Image columns below are explicitly full-page results. Pair C's prefilled figures remain submitted values pending matching evidence, metric definitions, and scoring-rubric review.

**Metric note:** Hit@5 means at least one annotated target page appears in the top five. Annotated-page Recall@5 averages the fraction of annotated pages retrieved per answerable question. They differ for multi-page lists. Pair A also reports complete annotated-target-set coverage and MRR@5 (first target rank, truncated to five). Confirm each pair's definitions before treating the values as directly comparable. QA uses 20 answerable questions; refusal uses four; combined success uses 24. Count partial answers separately from strict passes.

**Pair B evidence audit, 11 December 2026:** The [Pair B review](../docs/PAIR_B_RESULTS_REVIEW.md), [120-record page ledger](../docs/evidence/pair-b-page-metrics.csv), and [audit summary](../docs/evidence/pair-b-review-summary.json) check the committed rerun at `75ba868`. Its recorded seven PDF hashes match Pair A, and its 24 question texts and reference page sets match. The Story 2 columns below use **hybrid + reranker** unless labelled otherwise: 55% page Hit@1, 70% page Hit@5, 67.5% mean annotated-page Recall@5, and 0.6167 MRR@5. Dense search alone achieved 75% page Hit@5. Pair B collapses duplicate pages from 20 candidate chunks; this is a different candidate pipeline from Pair A. The recorded run has `dirty=true` without a file-level status snapshot, so exact executed-source provenance remains open. Pair C remains submitted, not independently rescored.

1. Confirm you ran against the **exact same 7 PDFs (`450` pages)** and **24 questions (`Q01–Q24`)** from `data/questions.json`.
2. Fill in your `[TBD]` cells in Tables 1–3 and add 2–3 key takeaways in Section 4.
3. Send the updated Markdown back so we can merge it into the final Capstone I slide deck and `vision-first-findings.md`.

---

## 1. Overall Cross-Story Scorecard

| Dimension | Story 1 *(Pair A — Visual Reading)* | Story 2 *(Pair B — Hybrid Retrieval)* | Story 3 *(Pair C — Vision-First `ColQwen2`)* |
| :--- | :---: | :---: | :--- |
| **Core Stack** | `PyMuPDF + Tesseract + FTS5/BM25` -> text `Qwen3:4b` vs. 160 DPI full-page `Qwen2.5-VL:3b` | `BGE-M3 + BM25/FTS + RRF + bge-reranker-v2-m3` | `ColQwen2` (4-bit NF4) + `Qwen2.5-VL:3b` (`768 px`) |
| **Retrieval Hit@1** | **70.0% (14/20)** | **55.0% (11/20)**; dense **65.0% (13/20)** | **`90.0%`** (`18/20`) |
| **Retrieval Hit@5 / Recall@5** | **90.0% Hit@5 (18/20)**; **87.5%** mean annotated-page Recall@5 | **70.0% page Hit@5 (14/20)**; **67.5%** mean annotated-page Recall@5; dense **75.0%** for both | **`95.0%`** (`19/20`) |
| **Retrieval MRR** | **0.775 MRR@5** (first annotated target) | **0.6167 page MRR@5**; dense **0.7000** | **`0.925`** |
| **QA Accuracy (20 Answerable)** | **Text 45.0% (9/20)**; **full-page image 35.0% (7/20)** strict | **Not measured: retrieval-only run** | **`30.0%` strict** (`6/20`) · `50.0%` w/ partial (`+4` partial) |
| **Out-of-Scope Refusal (`Q21–Q24`)** | **Text 100% (4/4)**; **image 25% (1/4)** exact protocol | **50% (2/4) score-gate rejection** at tested thresholds 0.20, 0.30, 0.40, 0.50; **5% (1/20) false rejection**; no generated-answer refusal test | **`75.0%`** (`3/4` `NOT_COVERED`; `Q24` year trap) |
| **Peak VRAM / RAM** | Text **5093 MiB** / image **6360 MiB** GPU-wide sampled maxima; system RAM in Table 3 | CPU run; **3.072 GiB Python process RSS** during reranking; excludes Ollama process RAM | **`2.93 GB` VRAM** (4-bit GPU) · `82.8 MB` index RAM |
| **Index / Parse Time (`450p`)** | Text **31.74 s**; image **32.21 s** (PyMuPDF/OCR + FTS5 insertion) | **1185.26 s (19.75 min)** chunk + embed + SQLite; PDF parsing excluded / unmeasured | **`16.69 min`** (4-bit GPU) · `40.50s` PNG render |
| **Index Disk Size (`450p`)** | **N/A: in-memory SQLite**; index RAM not separately measured | **6.03 MB reported** SQLite index; excludes other caches/model weights | **`83.02 MB`** (`339,142` patch vectors) |
| **Avg Query Latency** | Text **61.78 s**; image **14.94 s**, excluding indexing | **27.75 s**, cached query vector + CPU reranking; dense **2.27 s** uncached; no QA generation | **`20.12s/query`** (`1.29s` ret + `18.83s` GPU VLM) |
| **Role in Final System** | Text-first prototype with source-field/calculation checks; selective vision requires grounded verification. No automatic combined routing score established. | Dense baseline is stronger than tested hybrid/reranked variants on this suite. OCR integration and combined QA remain untested proposals. | **Defer full-page VLM to Phase 2; use selective crop/scan routing** |

---

## 2. Per-Category Accuracy Comparison (`24` Shared Questions)

| Category | Qs | Story 1 - Text (`Qwen3:4b`, ctx 8192) | Story 1 - Full-page Image (`Qwen2.5-VL:3b`, ctx 16384) | Story 2 - Hybrid + Reranker (`page Hit@5 / MRR@5`) | Story 3 — Retrieval (`Hit@1 / Hit@5`) | Story 3 — VLM QA (`Strict`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_prose`** (`Q01–Q04`) | 4 | **75.0% (3/4)** | **100% (4/4)** | **100% (4/4) / 0.8750** | **100% / 100%** (`1.000`) | **75.0%** (`3/4`, `1` partial) |
| **`complex_table`** (`Q05–Q08`) | 4 | **50.0% (2/4)** | **0% (0/4)** | **75% (3/4) / 0.5833** | **100% / 100%** (`1.000`) | **25.0%** (`1/4`, `3` false refusal) |
| **`visual_chart`** (`Q09–Q13`) | 5 | **20.0% (1/5)** | **40.0% (2/5)** | **100% (5/5) / 0.9000** | **100% / 100%** (`1.000`) | **20.0%** (`1/5`, `2` partial) |
| **`scanned_page`** (`Q14–Q17`) | 4 | **50.0% (2/4)** | **25.0% (1/4)** | **25% (1/4) / 0.2500** | **75.0% / 100%** (`0.875`) | **25.0%** (`1/4`, `1` partial) |
| **`calculation`** (`Q18–Q20`) | 3 | **33.3% (1/3)** | **0% (0/3)** | **33.3% (1/3) / 0.3333** | **66.7% / 66.7%** (`0.667`) | **0.0%** (`0/3`) |
| **`out_of_scope`** (`Q21–Q24`) | 4 | **100% exact refusal (4/4)** | **25% exact refusal (1/4)** | **50% (2/4) score-gate rejection**, not QA refusal | — | **75.0% refusal** (`3/4`) |
| **Overall** | **24** | **45% answerable (9/20); 54.2% total (13/24)** | **35% answerable (7/20); 33.3% total (8/24)** | **70% (14/20) / 0.6167**, 20-answerable retrieval denominator | **90.0% / 95.0% (`0.925`)** | **30.0% ans. (`6/20`) · 37.5% total (`9/24`)** |

Pair A refusal counts require exact `NOT_COVERED` with no unsupported answer/citation. Image Q22 says `Not covered` and is semantically a refusal but fails that protocol; semantic refusal is 2/4 and is not substituted for the 1/4 strict result. Partial-credit totals are not pooled. These are baseline reading results, not an evaluated combined router.

Pair B scores here are retrieval metrics before the optional relevance gate, not answer accuracy. Its 70% any-target Hit@5 differs from 67.5% mean target-page Recall@5 and 65% (13/20) complete annotated-target-set coverage. Q02 has one of its two reference pages in the reranked top five; the reference list may contain alternative supporting locations rather than universally required pages. Threshold sweeps on the exposed four out-of-scope questions are descriptive checks, not held-out production calibration.

---

## 3. Hardware, Storage & Latency Comparison (`450` Pages)

| Track & Hardware Tier | Precision / Setup | Prep / Index Time (`450p`) | Peak VRAM / RAM | Disk Footprint | Avg Query Latency | Fits 4 GB Laptop? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Story 1 (Pair A), text** - RTX 4060 Laptop 8 GB / Ryzen 7 7435HS / 63.7 GB RAM | `qwen3:4b`, ctx 8192 | **31.74 s** | **5093 MiB GPU-wide** / **16.44 GB system RAM used** (sampled) | N/A: in-memory FTS5 | **61.78 s** | Not tested on 4 GB |
| **Story 1 (Pair A), full-page image** - same machine | `qwen2.5vl:3b`, ctx 16384, 160 DPI | **32.21 s** | **6360 MiB GPU-wide** / **17.82 GB system RAM used** (sampled) | N/A: in-memory FTS5 | **14.94 s** | Not tested on 4 GB |
| **Story 2 (Pair B)** - reported i5-13420H / 12 logical cores / 15.6 GB RAM, CPU run | `bge-m3:latest`, 884 chunks, SQLite/FTS5, reranker max length 512 | **0.32 s** chunk + **1184.59 s** embed + **0.351 s** SQLite; parsing unmeasured | **0.212 GiB** index / **3.072 GiB** rerank Python RSS; excludes Ollama RAM | **6.03 MB** reported SQLite index | **27.75 s** cached hybrid + rerank; **2.27 s** uncached dense; retrieval only | GPU not needed for this CPU run; total-system RAM fit and 4 GB GPU deployment not established |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **4-bit NF4** + `qwen2.5vl:3b` (`768 px`) | `40.50s` render + **`16.69 min`** index | **`2.93 GB` VRAM** | `142.1 MB` PNG + **`83.02 MB`** idx | **`20.12s`** (`1.29s` ret + `18.83s` VLM) | **Yes** (`0` OOM, `~1.17 GiB` free) |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **FP16** *(20p probe)* | `~2.44 hrs` projected (`8.76×` slower) | **`4.97 GB` VRAM** *(spill / OOM)* | `~83 MB` idx | — | **No** (exceeds 4 GB at load) |
| **Story 3 (Pair C)** — CPU-only | `ColQwen2` **BF16** *(4p probe)* + CPU VLM | `~17.24 hrs` projected (`62.0×` slower) | CPU RAM | `~83 MB` idx | `67.7–86.5s` VLM (1 img) | N/A (too slow) |

Pair A memory figures are GPU-wide/system-used maxima from two-second samples, not model-only allocation or instantaneous peaks. The named process working sets are in the detailed report. Query timing includes image rendering and loading where present but excludes indexing. Settings and measurement scopes differ across pairs; no general speed or 4 GB-fit claim follows.

---

## 4. Key Failure Modes & Architecture Takeaway (Per Pair)

### Story 1 — Pair A (`poc-visual/`)

- **Text reading:** 9/20 strict QA and 4/4 exact refusals. Complex tables 2/4 and calculations 1/3; failures include scrambled layouts, missing units, incomplete calculation inputs, and wrong arithmetic. The shared runner uses PyMuPDF/Tesseract, not native Docling.
- **Full-page image reading:** 7/20 strict QA and 1/4 exact refusals. It recovers Q04 overview facts and Q11 chart shares but fails all four complex-table and all three calculation cases. Q21 returns unsupported Tesla figures with unrelated but allowed citations; Q10 omits the supporting chart page from its citations. The completed run uses ctx 16384; its separate Q01 diagnostic is not pooled.
- **Prototype recommendation:** Start from intact structured text and validate financial fields, calculations, and source support. Treat selective vision as a separately verified option. Metadata-only citation membership is insufficient, and this experiment does not validate crops or an automatic combined routing score. See [the detailed review](../docs/CAPSTONE_SHARED_RESULTS.md).

### Story 2 — Pair B (`poc-retrieval/`)
- **Measured retrieval trade-off:** Dense page Hit@5 is 15/20 (75%), BM25 standard/financial and hybrid RRF are 13/20 (65%), and hybrid + reranker is 14/20 (70%). The reranker improves on hybrid RRF but does not beat dense search on this suite. Q19 moves from dense page rank 2 to reranked page rank 11 (chunk rank 15), outside the top five.
- **Relevance gate:** At each tested single-sigmoid threshold 0.20, 0.30, 0.40, and 0.50, the gate rejects Q21 and Q23 (2/4 OOS) and falsely rejects Q15 (1/20 answerable). Q22 and Q24 still pass with high scores; document relevance alone cannot establish that the requested year or forecast is supported. No production threshold or generated-answer refusal accuracy is established.
- **Extraction and token limits:** The run uses pdfplumber without OCR. Q08, Q14, Q15, Q17, and Q20 have no target-page hit in its top-20 chunks. Standard and financial-token BM25 have the same 65% page Hit@5 here, so this suite does not show an overall top-five benefit from financial tokenization. OCR integration, GPU acceleration, and a combined reading pipeline need separate controlled measurements. See [the evidence review](../docs/PAIR_B_RESULTS_REVIEW.md) for provenance and timing limits.

### Story 3 — Pair C (`poc-vision-rag/`) *(Pre-filled)*
- **`ColQwen2` 4-bit retrieval is strong (`95.0%` Hit@3/5, `MRR 0.925`):** Placed the exact target page in Top-3 for `19/20` answerable questions (including `4/4` on zero-text & image-heavy scans) while fitting inside `2.93 GB` VRAM.
- **`qwen2.5vl:3b` @ `768 px` full-page reading is the bottleneck (`30.0%` strict QA):** Shrinking full pages to `768 px` to avoid 4 GB VRAM OOM blurred dense tables and scans, causing `7` false `NOT_COVERED` refusals and `6` chart/column/math errors (`13/14` total failures).
- **Verdict (`SCRUM-209`):** **Defer full end-to-end Vision-First RAG to Phase 2.** Use Story 1 + Story 2 as the core text/table pipeline and route only visual charts and zero-text scanned pages as **high-resolution cropped regions** (not `768 px` full pages) to `Qwen2.5-VL`.
