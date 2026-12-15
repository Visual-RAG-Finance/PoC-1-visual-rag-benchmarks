# Phase 2 Literature Review — Plain-English Teammate Summary (E5, E6, E7)

> **Companion guide to:** [phase2-literature-review-e5-e7.md](phase2-literature-review-e5-e7.md) (the formal academic draft, 7-paper literature matrix, references, and Issue `#23` deliverables).
> **Owner:** Yeat David · **Branch:** `docs/phase2-literature-review` (baseline `5ed4421`) · **Related issues:** `#23`, `#21` (E4–E5), `#20` (E6–E7), `#19` (E1–E3), `#22` (Phase 3 datasets)

---

## Quick Decision Map for the Team

| Topic | Our Phase 1 Baseline | Main Takeaway from Published Papers | Recommended Test | What Counts Against It (Reject If…) | Flag for Tin |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E5 · Adaptive Routing** (`#21`) | Text `9/20` (`2/4` tables, `4/4` refusal); Vision `7/20` (`0/4` tables, `1/4` refusal); oracle ceiling `11/20`. | Vision is **not** universally better: 12/14 LVLMs trailed OCR+LLM on MMLongBench-Doc [1]; VisRAG gains shrink to ~0 on text-heavy pages, and 3B VLMs drop on multi-page inputs [2]. | Default to **text**; call **vision** only on pre-answer signals (scrambled/sparse text or chart content); block vision on clean digital tables. | Strict QA $\le 9/20$, any regression on passing tables/refusals, or $>25\%$ unnecessary vision calls without net QA gain. | Test E5 on **full pages first** before combining with E4 crops (`#21`); tune thresholds on `#22` Dev set. |
| **E6 · Citation Verification** (`#20`) | ID-only check passed **Q21** (hallucinated Tesla answer with unrelated valid IDs); **Q10** missed chart page; **Q22** failed `NOT_COVERED` format. | Valid citation brackets $\neq$ proof (~50% ELI5, >70% QAMPARI unsupported in ALCE [3]). Tiny local MiniCheck (355M–770M) matches GPT-4 at >400× lower cost, but drops to **59.0%** on expert QA (`EXPERTQA`) [4]. | Two-layer gate: **(1)** deterministic `NOT_COVERED` + numeric/unit/period checks + **(2)** local MiniCheck entailment check + **irrelevant-page negative test**. | Fails irrelevant-page test, causes **$>10\%$ false refusals** on correct answers, or exceeds 8 GB VRAM budget. | Split ownership with **E1 (`#19`)**: E1 owns unit/scale/sign/period checks; E6 owns entailment, irrelevant-page rejection, and refusal format. |
| **E7 · Hybrid Retrieval** (`#20`) | Pair A BM25+heading hit **18/20** in top-5 (all in top-3; missed Q17, Q19). Separate Story 2 run saw RRF (`65%`) trail Dense (`75%`). | RRF ($k=60$) was built for 5–30 rankers [5]. On long docs, `BGE-M3` dense-only (Ollama's only mode) trails BM25 [6]. Unweighted RRF hurts 2-system search on 4/9 datasets including financial `FiQA`, whereas score-weighted TM2C2 wins 9/9 [7]. | Compare **BM25**, **Dense `bge-m3`**, and **RRF ($k=60$)** on identical page text with **no reranker**; log raw BM25 + cosine scores too. | RRF lowers `Hit@5` or `MRR@5` vs. BM25 or Dense alone, demotes passing pages out of top-3, or adds latency with no strict QA gain. | Keep `#20`'s unweighted RRF($k=60$) as primary test, but log raw scores so score-weighted **TM2C2** can be tested if RRF regresses. |

---

## 1. E5 · Adaptive Routing (*When should we read text vs. look at the page image?*)

### What happened in our own test
- **Text-only (`qwen3:4b`)** got **9/20** right (including **2/4** complex tables) and cleanly refused **4/4** out-of-scope questions.
- **Vision-only (`qwen2.5vl:3b`, full 160 DPI pages)** got **7/20** right, failed **all 4 complex tables (0/4)**, and failed exact refusal on **3/4** out-of-scope questions.
- Vision still mattered because it recovered **2 questions text failed**: **Q04** (badly scrambled extracted text) and **Q11** (a visual chart). Even a perfect router over these current readers can reach at most **11/20** (`9 + 2`).

### What the 2 papers prove
1. **MMLongBench-Doc (Ma et al., NeurIPS 2024 / `arXiv:2407.01523v1`) [1]:** Tested 14 vision-language models against text LLMs fed OCR text on 130 long PDFs. **12 of 14 vision models performed worse than text-only pipelines**, including *every* open-source vision model. Text won on plain text, most tables, and unanswerable questions; vision helped on charts and complex layouts.
2. **VisRAG (Yu et al., ICLR 2025) [2]:** Showed vision-based RAG can beat OCR-only text RAG on visual/chart datasets (`53.32%` vs. `37.97%`), **but** its advantage shrank toward zero on text-heavy pages, and a small (~3B) single-image vision model degraded sharply when given 3 pages (`36.16% → 28.96%`).

### What we should do next
- Keep **text as the default**, and only escalate to **vision** when deterministic pre-answer checks detect **broken reading order / sparse text** (like Q04) or **chart/figure content** (like Q11)—never on clean digital tables, and never using question IDs or reference labels.
- Measure strict QA accuracy, refusal compliance, **unnecessary vision call rate**, latency, and peak VRAM against both text-only and vision-only baselines.

---

## 2. E6 · Citation Verification (*Did the cited page actually prove the answer?*)

### What went wrong in our own test
Our current check only verifies whether the cited `evidence_id` belongs to the 3 retrieved pages. On the vision run, that let three failures slip through:
- **Q10:** Answer was close to the chart value, but cited unrelated pages instead of the chart page.
- **Q21 (critical failure):** Asked about **Tesla** (not in our PDFs). The vision model hallucinated Tesla figures and attached **valid, allowed page IDs** from unrelated PDFs—passing our ID check.
- **Q22:** The model tried to refuse (*"Not covered"*), but missed the exact `NOT_COVERED` token format and got recorded as `invalid_citation`.

### What the 2 papers prove
3. **ALCE (Gao et al., EMNLP 2023) [3]:** Proved that neat inline citations (`[1][2]`) do **not** mean the source supports the claim—even ChatGPT and GPT-4 lacked full NLI-verified support on ~50% of ELI5 answers and >70% of QAMPARI answers. However, ALCE's verifier (`TRUE`) is an **11B** model—too big for an 8 GB VRAM laptop.
4. **MiniCheck (Tang et al., EMNLP 2024) [4]:** Trained small **355M–770M** fact-checkers that matched GPT-4 (`74.7` vs. `75.3` balanced accuracy) at >400× lower cost—small enough to run locally after unloading Qwen. **Warning:** Accuracy dropped near chance (`59.0`) on expert domains (`EXPERTQA`), splitting sentences into sub-claims hurt accuracy (`-1.4` points), and neither paper tested financial tables, units/periods, or out-of-scope refusal.

### What we should do next
- Use a **two-layer post-generation gate**:
  1. **Deterministic checks:** Enforce exact `NOT_COVERED` formatting (fixing Q22) and verify that stated numbers, units, and periods appear in the cited pages.
  2. **Lightweight local entailment check (`MiniCheck` 355M/770M):** Verify whether cited pages actually support each claim, and include a **negative test** with a real but **irrelevant** corpus page (simulating Q21).
- Report **citation validity**, **claim support**, **false refusal**, and **exact `NOT_COVERED` compliance** separately. Coordinate with Tin so **E1 (`#19`)** and **E6 (`#20`)** do not duplicate unit/period checks.

---

## 3. E7 · Hybrid Retrieval (*BM25 vs. Dense `bge-m3` vs. RRF*)

### What happened in our own test
- **Pair A's BM25 + heading rule** already achieved **18/20** page Hit@5 (all 18 in the top 3; `0.775` MRR@5), missing only **Q17** (appendix) and **Q19** (annotated pages missed, though related figures were found).
- **Pair B's earlier Story 2 evaluation** (separate setup: 500-token chunks, no OCR, with a reranker) showed **Dense alone (`75%` Hit@5)** beat **Hybrid RRF (`65%`)** and **Hybrid + Reranker (`70%`)**—for example, Q19 dropped from dense rank 2 to hybrid rank 6.

### What the 3 papers prove
5. **Cormack et al. (SIGIR 2009) [5]:** Introduced Reciprocal Rank Fusion ($\sum \frac{1}{60+\text{rank}}$) and showed it beat individual rankers on TREC and LETOR—**but** they fused **5 to 30 systems**, not just 2. RRF ignores raw confidence scores and gives both rankers equal weight.
6. **BGE-M3 (Chen et al., ACL 2024 Findings) [6]:** On long documents (`MLDR`), **BGE-M3's dense vector alone (`52.5` avg / `48.9` EN) actually trailed BM25 (`53.6`–`64.1`)**. BGE-M3's long-doc gains came from its learned sparse head (`80%` lexical + `20%` dense)—but local Ollama `bge-m3` exposes **dense only**.
7. **Bruch et al. (ACM TOIS 2023 / `arXiv:2210.11934v2`) [7]:** Directly compared unweighted RRF ($k=60$) vs. bounded score-normalized Convex Combination (**TM2C2**) for 2-system BM25 + dense search. **Unweighted RRF scored below the stronger single retriever on 4 of 9 benchmarks**, including financial **FiQA** (`0.464` RRF vs. `0.467` dense), while TM2C2 beat RRF on **all 9/9** (`0.496` on `FiQA`).

### What we should do next
- Run a clean 3-arm comparison (**BM25**, **Dense `bge-m3`**, **RRF $k=60$**) on **identical page text** with **no reranker**, clearly separated from prior Story 2 chunked/reranked runs.
- Report `Hit@1`, `Hit@5`, `MRR@5`, top-3 complete target coverage, and strict QA accuracy separately.
- **Practical tip for `#20`:** Save raw BM25 and dense cosine scores alongside ranks so we can test score-weighted **TM2C2** offline if unweighted RRF demotes strong single-retriever hits.

---

## 4. Quick Abbreviation & Metric Glossary

### Models & Methods
| Term | Full Name | Plain-English Meaning |
| :--- | :--- | :--- |
| **LLM** | Large Language Model | Text-only AI model (e.g., `qwen3:4b`, `GPT-4`). |
| **VLM / LVLM** | (Large) Vision-Language Model | AI model that reads page images + text (e.g., `qwen2.5vl:3b`, `GPT-4o`). |
| **RAG** | Retrieval-Augmented Generation | Search documents first, then pass top pages to the LLM/VLM to answer. |
| **OCR** | Optical Character Recognition | Extracts text from scanned/rendered page images (Tesseract, PPOCR). |
| **NLI** | Natural Language Inference | Model that checks whether a source text logically supports (*entails*) a claim. |
| **BM25 / FTS5** | Best Matching 25 / Full-Text Search 5 | Classic keyword-matching search algorithm used in SQLite. |
| **BGE-M3** | BAAI General Embedding (M3) | Multilingual embedding model; local Ollama exposes its **dense** (`[CLS]`) vector only. |
| **RRF** | Reciprocal Rank Fusion | Rank-only merge formula $\sum \frac{1}{k+\text{rank}}$ ($k=60$) that ignores raw scores. |
| **TM2C2** | Theoretical Min-Max Convex Combination | Bruch et al.'s [7] score-normalized weighted average of BM25 + dense scores. |
| **TRUE / FT5 / DBTA / RBTA** | Fact-checking model backbones | `TRUE` = T5-11B NLI judge (ALCE); `FT5`/`DBTA`/`RBTA` = compact 770M/355M MiniCheck models. |

### Evaluation Metrics & Benchmarks
| Term | Full Name | Plain-English Meaning |
| :--- | :--- | :--- |
| **F1 / EM** | F1 Score / Exact Match | Standard QA accuracy metrics (VisRAG uses 5%-relaxed EM for numbers). |
| **BAcc** | Balanced Accuracy | Average accuracy across supported and unsupported claims (prevents class imbalance skew). |
| **Hit@1 / Hit@5** | Top-1 / Top-5 Hit Rate | Share of queries where at least one target page appears in the top 1 or top 5 results. |
| **MRR@5 / MRR@10** | Mean Reciprocal Rank | Average of $1/\text{rank}$ of the first relevant page (rewards ranking the right page #1). |
| **nDCG@10 / MAP** | Normalized Discounted Cumulative Gain / Mean Average Precision | Standard IR ranking quality scores used in BGE-M3, Bruch et al., and Cormack et al. |
| **$\kappa$ (Cohen's kappa)** | Inter-rater agreement | Measures how closely an automatic NLI verifier agrees with human annotators (0–1). |
| **OOD** | Out-of-Domain | Zero-shot evaluation on datasets/domains not seen during training. |
| **ALCE / ASQA / QAMPARI / ELI5** | Citation & QA benchmarks | Open-domain citation evaluation benchmark [3] and its 3 prose QA datasets. |
| **MLDR / FiQA / BEIR / TREC / LETOR** | Retrieval benchmarks | Long-doc multilingual (`MLDR`), financial QA (`FiQA`), and standard IR benchmarks. |
| **TXT / LAY / CHA / TAB / FIG / UNA** | MMLongBench-Doc categories | Text, Layout, Chart, Table, Figure, and Unanswerable questions. |
| **DPI / ctx / VRAM** | Dots Per Inch / Context window / Video RAM | Page render resolution (`160 DPI`), max tokens (`8192`/`16384`), and GPU memory (`8 GB`). |
