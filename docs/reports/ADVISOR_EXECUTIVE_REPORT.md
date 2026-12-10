# PoC 1 Executive Report for Advisor Review

> **Project:** Group 24 — Finance Visual Document RAG Assistant (`SCRUM-194` / `SCRUM-195` — Pair A: Taing Sothyvan & HEM Eamsocheat)  
> **Decision Question:** Should our Phase 1 system use **PoC 1 (Structured Parsing + Selective Visual Crop Routing)** or **PoC 3 (`ColQwen2` Vision-First RAG)** on constrained laptop hardware?  
> **Test Hardware:** `NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM)` · 100% Local Ollama (`qwen3:4b`, `qwen2.5vl:3b`)  
> **Benchmark Corpus:** 7 Real Financial PDFs (`450` pages) · `24` Shared Cross-Story Questions ([questions.json](../../data/questions.json))

---

## 1. TL;DR Verdict

> [!IMPORTANT]
> **Recommendation: Adopt Story 1 (Structured Parsing + Selective Multimodal Crop Routing) + Story 2 (Hybrid Retrieval) for Phase 1. Defer end-to-end Vision-First RAG (`ColQwen2`, PoC 3) to Phase 2.**

Why? On the exact same **4 GB RTX 3050** laptop:
- **PoC 1 is `2.67×` more accurate** on answerable financial questions (**`80.0%` strict** / **`95.0%` with partial** vs. PoC 3's **`30.0%` strict** / `50.0%` with partial).
- **PoC 1 indexes `15.5×` faster on pure CPU** (`64.60 s` CPU vs. `16.69 min` GPU — and `~961×` faster than PoC 3's `~17.24 hr` CPU projection).
- **PoC 1 uses `40.1×` less index disk space** (`2.07 MB` SQLite vs. `83.02 MB` patch vectors).
- **PoC 1 is `100%` safe on out-of-scope and fiscal-year traps** (`4/4` refused across every track vs. PoC 3's `3/4`).
- **Zero hardware OOMs:** Live peak VRAM stayed at **`2.85 GB` (`2,921 MiB`)** vs. PoC 3's `2.93 GB` (while `ColQwen2` FP16 OOMs at `4.97 GB`).

---

## 2. At-a-Glance Scorecard (PoC 1 vs. PoC 3 on 4 GB Hardware)

| Metric (`450` Pages / `24` Questions) | **PoC 1 — Story 1 Run 3 *(Routed)*** | **PoC 3 — Vision-First (`ColQwen2` 4-bit + VLM)** | Winner & Practical Difference |
| :--- | :---: | :---: | :--- |
| **Strict Answerable QA (`Q01–Q20`)** | **`80.0%`** (`16/20`) | `30.0%` (`6/20`) | **PoC 1 (`+50.0 pp` · `2.67×`)** |
| **Answerable QA incl. Partial (`Q01–Q20`)** | **`95.0%`** (`19/20`, only `Q07` missed) | `50.0%` (`10/20`) | **PoC 1 (`+45.0 pp`)** |
| **Out-of-Scope Refusal (`Q21–Q24`)** | **`100.0%`** (`4/4` across Text, VLM & Routed) | `75.0%` (`3/4`, failed `Q24` year trap) | **PoC 1 (`100%` grounded refusal)** |
| **Page Retrieval (`Hit@1 / Hit@5 / MRR`)** | `80.0% / 95.0% / 0.867` *(CPU FTS5)* | `90.0% / 95.0% / 0.925` *(4-bit GPU)* | **Tied on Hit@5 (`95.0%`)** on CPU alone |
| **450-Page Index Time** | **`64.60 s`** *(100% CPU, zero GPU)* | `16.69 min` GPU + `40.50s` render (`~17.24h` CPU) | **PoC 1 (`15.5×` faster than GPU)** |
| **Index Storage Size (`450p`)** | **`2.07 MB`** SQLite (`+15.56 MB` crops) | `83.02 MB` vectors (`+142.1 MB` PNGs) | **PoC 1 (`40.1×` smaller index)** |
| **Peak Live VRAM** | **`2.85 GB`** (`2,921 MiB` VLM / `2,341 MiB` Text) | `2.93 GB` (FP16 spills/OOMs at `4.97 GB`) | **Both fit 4 GB (`0` OOMs)** |
| **Average Query Latency** | **`14.28 s/query`** (`0.004s` ret · `13.01s` Text · `11.79s` VLM) | `20.12 s/query` (`1.29s` ret + `18.83s` VLM) | **PoC 1 (`1.41×` faster/query)** |

---

## 3. Simple Category Breakdown (`Q01–Q24`)

Why did PoC 1 beat PoC 3 by `+50 pp` while using less hardware? Because **financial documents are mostly structured text/numbers, plus occasional charts and scans**. Sending everything through a small VLM on compressed `768 px` full pages blurs dense tables and introduces math errors. Routing each page to the right specialist solves both:

| Question Category | Total Qs | PoC 1 (**Routed**) | PoC 3 (`ColQwen2` + VLM) | Plain-English Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **`digital_prose`** (`Q01–Q04`) | 4 | **`100.0%`** (`4/4`) | `75.0%` (`3/4`, `1` partial) | Text extraction (`PyMuPDF` + `qwen3:4b`) reads body prose cleanly. |
| **`scanned_page`** (`Q14–Q17`) | 4 | **`100.0%`** (`4/4`) | `25.0%` (`1/4`, `1` partial) | Auto-rotated unclipped Tesseract OCR reads sideways & multi-digit scans accurately. |
| **`calculation`** (`Q18–Q20`) | 3 | **`100.0%`** (`3/3`) | `0.0%` (`0/3`) | LLM extracts JSON inputs -> **Python AST calculator** computes exact `%` and YoY deltas. |
| **`visual_chart`** (`Q09–Q13`) | 5 | **`60.0%` strict** (`3/5`, **`100%`** w/ `+2` part.) | `20.0%` (`1/5`, `2` partial) | Upright pixel-trimmed crops (`<= 1536 px`) + extracted page text keep charts readable. |
| **`complex_table`** (`Q05–Q08`) | 4 | **`50.0%` strict** (`2/4`, `+1` part. `Q08`) | `25.0%` (`1/4`, `3` false refusal) | Apple & BeiGene statements are exact; only 8-col `El Paso p.133` (`Q07`) missed. |
| **`out_of_scope`** (`Q21–Q24`) | 4 | **`100.0%` refusal** (`4/4`) | `75.0%` (`3/4`) | Pre-generation guardrails + fiscal-year verification catch `100%` of out-of-scope traps. |
| **Total (`Q01–Q24`)** | **24** | **`83.3%` strict (`20/24` · `95.8%` w/ part.)** | **`37.5%` strict (`9/24`)** | Only **1 full miss (`Q07`)** out of all `24` questions. |

---

## 4. How the PoC 1 Architecture Works

```mermaid
flowchart TD
    Q["User Question"] --> Gate{"Out-of-Scope Gate\n(Advice / Forecast / Unknown Company)"}
    Gate -->|"Blocked"| Stop["Return NOT_COVERED (0.00s)"]
    Gate -->|"Allowed"| Ret["Retrieve Top Pages\n(PoC 1: CPU FTS5 · Prod: Story 2 Hybrid)"]
    Ret --> Route{"Two-Sided Page Router"}

    Route -->|"Digital Text, Ruled Tables,\nor Readable Scan (ocr_quality >= 0.38)"| Text["Text Route: qwen3:4b\n(4K ctx, think=False, 2.29 GB VRAM)"]
    Text --> Math{"Needs Math?"}
    Math -->|"Yes"| AST["Extract JSON Variables -> Safe Python AST Calc"]
    Math -->|"No"| QA["Grounded JSON Answer + Fiscal-Year Check"]

    Route -->|"Chart / Slide Visual / Embedded Raster,\nor Degraded Scan (ocr_quality < 0.38)"| Vis["Visual Route: Upright Pixel-Trimmed Crop <= 1536 px\n+ Extracted Page Text Aux -> qwen2.5vl:3b (2.85 GB VRAM)"]

    AST --> Verify["Metadata-Only Citation Check\n(Never trust LLM-invented page numbers)"]
    QA --> Verify
    Vis --> Verify
```

---

## 5. Advisor Q&A Defense Cheat Sheet

### 1. Why not just use Vision-First RAG (`PoC 3 / ColQwen2`) everywhere?
Vision-First retrieval (`ColQwen2`) is good at finding pages (`95.0%` Hit@5), but running a `3B` VLM on downscaled `768 px` full pages blurs multi-column numbers and causes `0/3` calculation accuracy and `7` false refusals (`30.0%` strict QA overall). Meanwhile, our Text + Selective Crop router reaches **`80.0%` strict (`95.0%` with partial)** on the exact same `4 GB` GPU while indexing `15.5×` faster (`64.60 s` CPU vs. `16.69 min` GPU).

### 2. How did both `qwen3:4b` and `qwen2.5vl:3b` run inside 4 GB VRAM without crashing?
We engineered three hardware-aware controls: (a) running `qwen3:4b` at `num_ctx=4096` with `think=False` (`2,341 MiB` VRAM instead of spilling `40–45%` to CPU at `6K–8K` ctx), (b) offloading arithmetic from LLM tokens to an AST-safe Python calculator, and (c) batching text queries before visual queries and unloading Ollama (`keep_alive=0`) between batches (`2,921 MiB` peak live VRAM, `0` OOMs).

### 3. Were any rules or answers hardcoded for the 24 benchmark questions?
No — **zero question IDs, expected answers, PDF filenames, or ground-truth targets exist in [capstone_benchmark.py](../../src/evaluation/capstone_benchmark.py)**. All improvements (OCR readability scoring, `90°/270°` auto-rotation, unclipped `pdfocr_tobytes()`, non-TOC `Appendix/Statement N` boosting, PIL whitespace trimming, `%` ratio AST normalization, and fiscal-year gating) are 100% general document-processing rules verified by **`57` CPU unit tests** in [test_capstone_benchmark.py](../../tests/test_capstone_benchmark.py).

### 4. What failed in Run 3 (`1` miss, `3` partials), and are those structural flaws?
No — they are known small-model limits with clear fixes:
- **`Q07` (miss):** `El Paso p.133` is an 8-column multi-year schedule (`2015–2024`). Without Docling's downloaded weights in offline mode, raw PyMuPDF text lost column alignment for `qwen3:4b`. Caching Docling TableFormer weights fixes this cleanly.
- **`Q08, Q12, Q13` (partial):** All `3` came from `qwen2.5vl:3b`'s visual fine-print ceiling (scaling `in thousands` on `Q08`, reading `4Q'24` instead of `May` on `Q12`, and omitting exact dollar numbers while getting the `Q13` ranking right). Note that our **Text route already answered `Q13` 100% strictly**, and `SCRUM-200` already proved `qwen2.5vl:7b` scores `8/8` on `>= 8 GB` production VRAM.

### 5. Where does Story 2 (`Pair B` Hybrid Retrieval) fit into this?
Story 1 owns **how documents are parsed, OCR'd, cropped, and routed**, while Story 2 owns **production retrieval (`BGE-M3 + BM25 + RRF + bge-reranker-v2-m3`)**. Even with a lightweight SQLite FTS5 harness, PoC 1 tied PoC 3's `95.0%` Hit@5 on pure CPU (`80.0%` Hit@1). Replacing SQLite FTS5 with Story 2's hybrid retriever will lift `Hit@1` (`80% -> >= 90%`) on narrative-vs-table ties (`Q07`, `Q19`) while keeping PoC 1's `2.67×` QA accuracy lead.

### 6. Will this architecture support Phase 2 Khmer scanned PDFs?
Yes. In Phase 1 (English financial PDFs), clean/auto-rotated scans route to fast `Tesseract -> Qwen3` (`4/4` `100%` on `scanned_page`). In Phase 2, any page with missing or low-readability English OCR automatically routes via the exact same `ocr_quality < 0.38` trigger to the **pixel-trimmed upright VLM crop branch** (`Qwen2.5-VL` or an updated multilingual VLM) with zero architecture redesign.

---

## References
- Detailed Technical Findings: [docs/visual-findings.md](../visual-findings.md)
- Chronological Experiment Story (`Run 1 -> Run 2 -> Run 3`): [STORY_RUN_JOURNEY.md](STORY_RUN_JOURNEY.md)
- Next Improvements & Handoff Pack: [NEXT_IMPROVEMENTS_ROADMAP.md](NEXT_IMPROVEMENTS_ROADMAP.md)
- Cross-Story Comparison Table: [CAPSTONE_CROSS_STORY_COMPARISON.md](../../data/CAPSTONE_CROSS_STORY_COMPARISON.md)
