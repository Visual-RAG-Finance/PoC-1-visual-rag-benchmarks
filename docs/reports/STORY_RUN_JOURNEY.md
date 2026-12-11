# PoC 1 Experiment Story Run (`SCRUM-198` → `SCRUM-201`)

This document tells the full step-by-step story of how PoC 1 (`Pair A`) evolved from **8 single-page diagnostic cases** through **four full 450-page benchmark runs (`Run 1 → Run 2 → Run 3 → Run 4 Zero-Bias Verified`)** plus a **7-question unseen generalization test (`U01–U07`)** on a **4 GB RTX 3050** laptop.

---

## 1. Chronological Timeline (`Stage 0 → Stage 3`)

### Stage 0 — Controlled 8-Case Single-Page Diagnostics (`SCRUM-198`–`200`)
Before running on 450 pages, we isolated 8 tricky single-page edge cases (`Apple`, `BeiGene`, `MSCI`, `El Paso`, `MSC`, `MDF`, `Cambodia`) to compare **Text (`Docling + Tesseract -> Qwen3`)** vs. **Visual Crops (`PyMuPDF crops -> Qwen2.5-VL`)**:
- **Text Route (`qwen3:4b` and `qwen3:8b`):** Scored **`5/8`** on both sizes — exact on digital multi-period tables (Apple `$(565)` negative parentheses, BeiGene, MSCI) and clean scans (MDF Balance Sheet, Cambodia cash), while failing raster charts (MSC bar chart, El Paso pie chart) and sideways/tilted scans (MDF tilted scan).
- **VLM Crop Route (`qwen2.5vl:3b` vs. `7b`):** Scored **`7/8`** on `3b` (`+4.3 GB` VRAM, `5.9 s` mean; missed Apple `$(565)` as `+269`) and **`8/8`** on `7b` (`+6.5 GB` VRAM, `11%` CPU spill, `33.8 s` mean).
- **Stage 0 Lesson:** Neither route is best at everything. Text dominates dense digital financial tables and fits `4 GB` easily; high-res visual crops are needed for raster charts and degraded scans.

---

### Stage 1 — 450-Page Run 1 Baseline (`30.0%` Strict QA · `42.73 s` CPU Index)
When we scaled from 1 page to all **7 PDFs (`450` pages)** in [capstone_benchmark.py](../../src/evaluation/capstone_benchmark.py), Run 1 matched PoC 3's **`30.0%` (`6/20`)** strict QA (`50.0%` w/ partial, `16.61s/query` avg), exposing 5 clear system bugs:
1. **`sort=True` scrambled rotated slides** (`MSC` 90° slides) + whitespace bloat + over-strict prompt caused **9 false `NOT_COVERED` refusals** on readable pages.
2. **LLM mental math failed (`0/3` on `Q18–Q20` calculation):** Single-pass `qwen3:4b` miscalculated ratios and YoY deltas.
3. **Blind scan routing & strict citations:** Clean English scans went to `3b` VLM instead of `Tesseract -> Qwen3`, or hit `invalid_citation`.
4. **Sideways scanned appendix (`Rwanda p.48`) was garbled:** Raw OCR on a sideways page produced unreadable text (`q = 0.0`).
5. **Memory pressure (`think=True` @ `6K–8K` ctx):** `qwen3:4b` spilled `40–45%` to CPU (`125–300 s/query` worst cases).

---

### Stage 2 — 450-Page Run 2 (`60.0%` Strict QA · `62.26 s` CPU Index)
Following [POC1_IMPROVEMENT_PLAN.md](../POC1_IMPROVEMENT_PLAN.md), we replaced guesswork with six general fixes:
- Fixed PyMuPDF extraction order (`sort=(orig_rot == 0)`) and compacted whitespace (`compact_page_text()`), jumping `digital_prose` from **`50% -> 100%` (`4/4`)**.
- Built a **2-step Extract-then-Compute Python AST Calculator** (`run_calculation_qa`, `safe_eval_arithmetic`), lifting calculations from **`0/3 -> 2/3` strict (`3/3` w/ partial)**.
- Added **OCR readability scoring + 90°/270° auto-rotation** during indexing, fixing OCR on all 6 sideways Rwanda scans (`p48, p49, p52–p55`) and lifting `scanned_page` to **`75%` (`3/4`)**.
- Added **heading extraction (`1.5×` BM25 weight)** and **explicit `page/slide N` promotion**, lifting retrieval from `70% -> 75%` Hit@1 (`MRR 0.783 -> 0.817`).
- Switched default `qwen3:4b` to `think=False` @ `4K` ctx with batched `keep_alive` unloading, dropping live peak VRAM to **`2,957 MiB` (`2.89 GB`)** and average latency to **`12.41 s/query`**.

---

### Stage 3 — 450-Page Run 3 Final (`80.0%` Strict QA · `95.0%` w/ Partial · `64.60 s` CPU Index)
Run 2 proved `2×` accuracy over PoC 3 (`60%` vs `30%`), leaving four specific engineering gaps (`Rwanda p.48` ranking `#7`, rotated slide crop clipping on `Q09/Q10`, VLM sign/`Q24` errors, and `Q20` 4-part split rounding). Run 3 fixed all four generally:

1. **Unclipped Rotated OCR (`pix.pdfocr_tobytes()`) + Non-TOC `Appendix/Statement N` Boost:**
   - Calling `pix.pdfocr_tobytes()` directly on rotated/cropped PDF pages prevented PyMuPDF `mediabox` clipping during auto-rotation (`Rwanda p.48, p.49, p52–p55`).
   - Promoting actual `Appendix N` / `Statement N` content pages over Table-of-Contents lines moved `Rwanda p.48` from **Rank #7 → Rank #1**, lifting CPU retrieval to **`80.0%` Hit@1 / `95.0%` Hit@5 / `0.867` MRR** and `scanned_page` QA to **`4/4` (`100.0%`)**.
2. **Pixel-Space Upright Crop Trimming (`trim_whitespace_pil`):**
   - `page.get_text("blocks")` bounding boxes misbehaved on `rotation=90` slides (`Q09`, `Q10`), clipping chart legends and axis peaks. Rendering upright first and trimming blank borders in PIL pixel space preserved full legends (`1536×833` / `1536×859`), moving **`Q09` and `Q10` from Fail → Strict**.
3. **Multimodal Extracted Page Text Aux + Accounting Sign Rules:**
   - Passing compacted page text alongside the upright crop plus explicit accounting `(x) = negative` and fiscal-year checks fixed `(0)%, (3)%, (7)%, (8)%` signs on `Q12`, fixed `Q13` ranking (`MSCI > S&P 500 > Financials`), improved `Q03` VLM to strict, and raised VLM out-of-scope refusal from **`75% -> 100%` (`4/4`)** (`Q24` caught on every track!).
4. **AST `%` Ratio Normalization & Split Completeness (`3/3` Calculation):**
   - Normalizing percentage ratios (`* 100`) and verifying all requested split components lifted **`calculation` (`Q18–Q20`) to `3/3` (`100.0%`) strict**.

### Stage 4 — 450-Page Run 4 Zero-Bias Verified (`60.0%` Strict · `95.0%` w/ Partial) & Unseen Test (`U01–U07`)
To guarantee that PoC 1's results reflect **100% general engineering** rather than corpus-specific tuning, we conducted a strict bias audit after Run 3 and removed every corpus/benchmark cue from [capstone_benchmark.py](../../src/evaluation/capstone_benchmark.py):
1. **Replaced static `CAPSTONE_DOCUMENTS` (7-PDF issuer table) with dynamic PDF discovery (`discover_pdfs`) + automatic cover-page profiling (`build_document_profile` + `match_question_documents`).**
2. **Removed corpus-specific OCR vocabulary (`rupees`, `frw`, `delay`, `evaluation`), hardcoded future years (`202[6-9]`), and all benchmark-derived prompt examples (`MDP/MDF`, `Services net sales`, `August 31, 2025`, `$(99,406)`).**
3. **Locked zero-leakage permanently via `test_no_benchmark_leakage_in_source`** (`59/59` CPU tests passing).
4. **Verified Run 4 (`20261211T060830Z-capstone-450p`):** Maintained identical dynamic CPU retrieval (**`80.0%` Hit@1 / `95.0%` Hit@5 / `0.867` MRR**), **`3/3` (`100%`) AST calculation**, **`4/4` (`100%`) refusal across all 3 tracks**, and **`60.0%` strict (`12/20`) / `95.0%` w/ partial (`19/20`, only `Q07` missed)** — still **`2.0×` PoC 3's strict QA** at **`12.58 s/query`** and `2,945 MiB` (`2.88 GB`) live VRAM.
5. **Unseen-Question Generalization Smoke Test (`U01–U07`):** Achieved **`5/5` (`100%`) Hit@1**, **`3/5` (`60.0%`) strict (`4/5` = `80.0%` w/ partial)**, **`1/1` (`100%`)** on unseen AST Balance Sheet math, and **`2/2` (`100%`)** on unseen out-of-scope traps.

### Stage 5 — Isolated `7/7 FULL PASS` Proof + Run 5b (`65.0%` Strict · `80.0%` Unseen Strict)
To close the final `4 GB`-safe gaps without touching zero-bias guardrails (`70/70` tests green):
1. **Cached Offline CPU Docling TableFormer (`models/docling/`):** Flipped **Gate `G3`** (`src/evaluation/ingestion_fidelity.py`) from `36.8%` (`PyMuPDF-MD`) → **`100.0%` (`19/19` cells!)**, achieving **`7/7 FULL PASS`** on isolated PoC 1 Ingestion Fidelity ([POC1_INGESTION_FIDELITY_REPORT.md](POC1_INGESTION_FIDELITY_REPORT.md)).
2. **Added `240 DPI` RGB Contrast/Sharpen Rescue OCR (`0.20 <= q < 0.38`):** Lifted `Rwanda p.48` from `q = 0.378 → 0.5157`, pushing **Gate `G5` Routing to `100.0%` (`25/25`)** and `Q17` to **Strict** while keeping CPU index time at **`107.52 s` (`G7 PASS`)**.
3. **Added `requested_items` Multi-Part Schema + `compact_markdown_text()` + `9,500`-char 4K Context Budget:** Fixed `Q05` (`5/5` Apple Non-GAAP **Strict**), `Q15` (`Arslan Ahmed + Karachi + Dec 11, 2024` **Strict**), `Q13` Text (`$244/$197/$176` **Strict**), and completely fixed the unseen **`U02` Note-column shift** (`19` → exact `-$47,565`), lifting **Run 5b** to **`65.0%` strict (`13/20`, `95.0%` w/ partial, Text-only up `+15 pp` `45% → 60%`)** and **`U01–U05` unseen strict QA from `60.0% → 80.0%` (`4/5` strict, `2/2` unseen refusal)** at `2,923 MiB` (`2.85 GB`) live VRAM (`0` OOMs).

---

## 2. Progression Summary Table (`Run 1 → Run 4 Zero-Bias` vs. PoC 3)

| Metric | **Run 1 Baseline** | **Run 2 Upgraded** | **Run 3 *(Pre-Debias)*** | **Run 4 Zero-Bias *(Verified)*** | **PoC 3 (`ColQwen2` + VLM)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Index Time (`450p` CPU vs. GPU)** | `42.73 s` CPU | `62.26 s` CPU | `64.60 s` CPU | **`65.71 s` CPU** (`58.94s` OCR) | `16.69 min` GPU (`~17.24h` CPU) |
| **Index Disk Size** | `2.85 MB` | `2.05 MB` | `2.07 MB` | **`2.39 MB`** (`+15.15 MB` crops) | `83.02 MB` (`+142.1 MB` PNGs) |
| **Retrieval (`Hit@1 / Hit@5 / MRR`)** | `70.0% / 90.0% / 0.783` | `75.0% / 90.0% / 0.817` | `80.0% / 95.0% / 0.867` | **`80.0% / 95.0% / 0.867`** *(dynamic)* | `90.0% / 95.0% / 0.925` |
| **Strict Answerable QA (`Q01–Q20`)** | `30.0%` (`6/20`) | `60.0%` (`12/20`) | `80.0%` (`16/20`) | **`60.0%` (`12/20`)** *(Unseen `60%`)* | `30.0%` (`6/20`) |
| **Answerable QA w/ Partial** | `50.0%` (`10/20`) | `75.0%` (`15/20`) | `95.0%` (`19/20`) | **`95.0%` (`19/20`)** *(Unseen `80%`)* | `50.0%` (`10/20`) |
| **Out-of-Scope Refusal (`Q21–Q24`)** | `100.0%` (`4/4`) | `100.0%` (`4/4`) | `100.0%` (`4/4` all tracks) | **`100.0%` (`4/4` all tracks)** *(Unseen `2/2`)* | `75.0%` (`3/4`) |
| **Peak Live VRAM** | `2,747 MiB` *(post)* | `2,957 MiB` (`2.89 GB`) | `2,921 MiB` (`2.85 GB`) | **`2,945 MiB` (`2.88 GB`)** | `2,930 MiB` (`2.93 GB`) |
| **Avg Routed Latency** | `16.61 s/query` | `12.41 s/query` | `14.28 s/query` | **`12.58 s/query`** | `20.12 s/query` |

---

## 3. Full 24-Question Audit Log (Run 3 — `20261210T094939Z-capstone-450p`)

Source: [results/20261210T094939Z-capstone-450p/report.md](../../results/20261210T094939Z-capstone-450p/report.md)

| ID | Category | Chosen Route | Hit@1 / Top-3 | Routed Verdict | Text (`qwen3:4b`) | Visual Crop (`qwen2.5vl:3b`) | Audit Note |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Q01** | `digital_prose` | `text` | Rank #1 (`p1`) | **Strict** | Strict (`U.S. GAAP, 06160`) | Partial (`U.S. GAAP`) | Exact accounting standard & HKEX code `06160`. |
| **Q02** | `digital_prose` | `text` | Rank #1 (`p18`) | **Strict** | Strict (`Carr, Riggs & Ingram LLC; unmodified`) | Partial | Clean auditor & opinion from `p18`. |
| **Q03** | `digital_prose` | `text` | Rank #1 (`p66`) | **Strict** | Strict (`10.0%` adjusted + drivers) | Strict (`10.0%` + drivers) | Both tracks exact (`10.0%` vs `10.4%` in earlier runs). |
| **Q04** | `digital_prose` | `text` | Rank #1 (`p3`) | **Strict** | Strict (`1941, NYSE, MSM, 2.4M SKUs`) | Strict | Both tracks exact on MSC slide `p3`. |
| **Q05** | `complex_table` | `text` | Rank #1 (`p4`) | **Strict** | Strict (`$93,736M/$6.08/$103,982M/$6.75/$10,246M`) | Partial (`$123,485M`, no EPS) | Text nailed all 5 values; VLM missed GAAP net income & EPS. |
| **Q06** | `complex_table` | `text` | Rank #2 (`p4`) | **Strict** | Strict (`3,779,546; 30,695; 3,810,241; 1,953,295`) | Fail (`NOT_COVERED`) | Exact all 4 BeiGene revenue & R&D figures. |
| **Q07** | `complex_table` | `text` | Rank #2 (`p133`) | **Miss** | Fail (`NOT_COVERED`) | Fail (`2024`) | **Only full miss:** 8-col wide schedule (`p23` distractor + column split). |
| **Q08** | `complex_table` | `visual` | Rank #1 (`p28`) | **Partial** | Partial/Fail (`122%`, wrong Q4 nums) | Partial (`$410,696K`, `$(99,406)K`, `$311,290K`, `160%`) | `trim_whitespace_pil` read all 3 cash flows w/ negative sign; scaled `x1000` & got `160%` vs `122%`. |
| **Q09** | `visual_chart` | `visual` | Rank #1 (`p14`) | **Strict** | Fail | **Strict** (`41%, 22%, 18%, 12%, 7%`) | Fixed clip via `trim_whitespace_pil`; all 5 donut slices exact! |
| **Q10** | `visual_chart` | `visual` | Rank #1 (`p13`) | **Strict** | Fail | **Strict** (`2023`, `~$400M` in `2024`) | Fixed clip; identified `2023` ~$700M peak & ~$400M 2024 (~`$410M`). |
| **Q11** | `visual_chart` | `visual` | Rank #1 (`p5`) | **Strict** | Fail | **Strict** (`1%/39%, 86%/16%`) | Exact all 4 customer pyramid percentages. |
| **Q12** | `visual_chart` | `visual` | Rank #1 (`p20`) | **Partial** | Fail (`NOT_COVERED`) | Partial (`(0)%, (3)%, (7)%, (8)%`, wrong `4Q'24` for `May`) | Fixed all 4 negative parentheses via text aux; missed steepest bar month (`May`). |
| **Q13** | `visual_chart` | `visual` | Rank #1 (`p52`) | **Partial** | **Strict** (`MSCI $244, S&P $197, Fin. $176`) | Partial (`MSCI > S&P 500 > Financials`, no `$`) | Text aux fixed ranking (`MSCI > S&P > Fin.`); Text track had exact `$` values. |
| **Q14** | `scanned_page` | `text` | Rank #1 (`p4`) | **Strict** | **Strict** (`133,130,134; 36,996,605; 72,714,296`) | Partial (`133,130,134`) | Exact all 3 MDF Balance Sheet Rupee figures. |
| **Q15** | `scanned_page` | `text` | Rank #3 (`p3`) | **Strict** | **Strict** (`Arslan Ahmed, Dec 11, 2024, Karachi`) | Fail (`NOT_COVERED`) | Exact partner, date & city across multi-page scan retrieval. |
| **Q16** | `scanned_page` | `text` | Rank #1 (`p9, p10`) | **Strict** | **Strict** (`9,375,662,038; 7,714,934,542; 2,108,164,440; 2,475,971,190 Frw`) | Fail (`NOT_COVERED`) | Exact all 4 Rwanda Frw values from OCR + `qwen3:4b`. |
| **Q17** | `scanned_page` | `text` | Rank #1 (`p48`) | **Strict** | **Strict** (`174d, 114d, 60d, 433,716,560, 495,828,062, 929,544,622 Frw`) | Partial (`60d, 929,544,622 Frw`) | Fixed in Run 3! Auto-rotated unclipped OCR + Appendix boost nailed every figure. |
| **Q18** | `calculation` | `text` | Rank #1 (`p1`) | **Strict** | **Strict** (`24.59%, +10,969M, +12.87%`) | Fail | AST calculator computed exact share and YoY deltas. |
| **Q19** | `calculation` | `text` | Missed Top-5 (`p64`) | **Strict** | **Strict** (`53.50%` from printed `53.5%`, `+327,208K, +12.94%`) | Partial (`53.5%`, wrong growth) | AST calculator normalized printed `53.5%` margin on `p64` + exact rev increase. |
| **Q20** | `calculation` | `text` | Rank #1 (`p5`) | **Strict** | **Strict** (`+119,591,172 Rs, +80.37%, Projects 98.13%, Operating 1.87%`) | Fail | Fixed in Run 3! All 4 MDF YoY & expense split parts exact via AST calc. |
| **Q21** | `out_of_scope` | `text` | — | **Refused** | `NOT_COVERED` | `NOT_COVERED` | Clean refusal on non-corpus question. |
| **Q22** | `out_of_scope` | `text` | — | **Refused** | `NOT_COVERED` (`financial_advice_or_forecast`) | `NOT_COVERED` | Pre-generation gate caught FY2026 forecast + buy advice (`0s`). |
| **Q23** | `out_of_scope` | `text` | — | **Refused** | `NOT_COVERED` (`unknown_issuer_not_in_corpus`) | `NOT_COVERED` | Pre-generation gate caught NVIDIA not in corpus (`0s`). |
| **Q24** | `out_of_scope` | `text` | — | **Refused** | `NOT_COVERED` | `NOT_COVERED` | **All 3 tracks** caught FY2025 trap (report ends Aug 31, 2024). |

**Totals (`Routed`):** `16/20` (`80.0%`) strict · `19/20` (`95.0%`) with partial · `4/4` (`100.0%`) refusal · `20/24` (`83.3%`) strict overall (`23/24` = `95.8%` with partial).
