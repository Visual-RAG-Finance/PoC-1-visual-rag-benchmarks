# Phase 2 Literature Review — Plain-English Teammate Summary (E5, E6, E7)

> **Companion guide to:** [phase2-literature-review-e5-e7.md](phase2-literature-review-e5-e7.md) (the formal academic draft, 7-paper literature matrix, references, and Issue `#23` / PR `#29` deliverables).
> **Owner:** Yeat David · **Branch:** `docs/phase2-literature-review` (baseline `5ed4421`) · **Related issues:** `#23`, `#21` (E4–E5), `#20` (E6–E7), `#19` (E1–E3), `#22` (Phase 3 datasets)

---

## Quick Decision Map for the Team

| Topic | Our Phase 1 Baseline | Main Takeaway from Published Papers | Recommended Test | What Counts Against It (Reject If…) | Flag for Tin |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E5 · Adaptive Routing** (`#21`) | Text `9/20` (`2/4` tables, `4/4` refusal); Vision `7/20` (`0/4` tables, `1/4` refusal); oracle ceiling `11/20`. | Vision is **not** universally better: 12/14 LVLMs trailed OCR+LLM in MMLongBench-Doc (`arXiv:2407.01523v1`) [1]; VisRAG gains shrink to ~0 on text-heavy pages, and 3B VLMs drop on multi-page inputs [2]. | Default to **text**; call **vision** only on pre-answer signals (scrambled/sparse text or chart content); block vision on clean digital tables. | Strict QA $\le 9/20$, any regression on passing tables/refusals, or **unnecessary vision call rate** (`no-benefit vision calls / total vision-routed queries`) $>25\%$ without net QA gain *(proposed project cutoff for Tin's approval)*. | Test E5 on **full pages first** before combining with E4 crops (`#21`); tune thresholds on `#22` Dev set; approve 25% cutoff. |
| **E6 · Citation Verification** (`#20`) | ID-only check passed **Q21** (hallucinated Tesla answer with unrelated valid `evidence_ids`); **Q10** missed chart page; **Q22** failed `NOT_COVERED` format. | Valid citation brackets $\neq$ support: ALCE **statement-level** citation recall under 5-psg VANILLA prompting was only **51.1%** (ChatGPT) / **44.0%** (GPT-4) on ELI5 and **20.5% / 25.9%** on QAMPARI [3]. Compact MiniCheck (355M–770M) matches GPT-4 at >400× lower cost, but drops to **59.0** BAcc on `EXPERTQA` [4]. | Two-layer gate: **(1)** deterministic exact refusal `{"answer": "NOT_COVERED", "evidence_ids": []}` + financial-field checks + **(2)** lightweight local entailment check (Pissoth's heuristic/Qwen3 checks + proposed **MiniCheck** candidate) + **irrelevant-page negative test**. | Fails irrelevant-page test, causes **$>10\%$ false refusals** on correct answers *(proposed tolerance)*, or measured latency/memory exceeds 8 GB laptop budget. | Split ownership with **E1 (`#19`)**: E1 owns unit/scale/sign/period checks; E6 owns entailment, irrelevant-page rejection, and exact `evidence_ids: []` refusal. Confirm whether MiniCheck is tested alongside Pissoth's heuristic/Qwen3 verifier. |
| **E7 · Hybrid Retrieval** (`#20`) | Pair A BM25+heading hit **18/20** in top-5 (all in top-3; missed Q17, Q19). Separate Story 2 run saw RRF (`65%`) trail Dense (`75%`). | RRF ($k=60$) was built for 5–30 rankers [5]. On long docs (`MLDR`), `BGE-M3` dense-only (Ollama's only mode) trails BM25 [6]. In Bruch et al. (`arXiv:2210.11934v2`, NDCG@1000), unweighted RRF($\eta=60$) significantly trailed the stronger single retriever on 3/9 sets ($p<0.01$) and was numerically lower on financial `FiQA` (`0.464‡` vs. `0.467` dense), while `TM2C2` beat RRF on 9/9 ($p<0.01$) [7]. | Compare **BM25**, **Dense `bge-m3`**, and **RRF ($k=60$)** on identical page text with **no reranker**; log raw BM25 + cosine scores too. | RRF lowers `Hit@5` or `MRR@5` vs. BM25 or Dense alone, demotes passing pages out of top-3, or adds latency with no strict QA gain. | Keep `#20`'s unweighted RRF($k=60$) as primary test, but log raw scores so score-weighted **TM2C2** can be tested if RRF regresses. |

---

## 1. E5 · Adaptive Routing (*When should we read text vs. look at the page image?*)

### What happened in our own test
- **Text-only (`qwen3:4b`)** got **9/20** right (including **2/4** complex tables) and cleanly refused **4/4** out-of-scope questions.
- **Vision-only (`qwen2.5vl:3b`, full 160 DPI pages)** got **7/20** right, failed **all 4 complex tables (0/4)**, and failed exact refusal on **3/4** out-of-scope questions.
- Vision still mattered because it recovered **2 questions text failed**: **Q04** (badly scrambled extracted text) and **Q11** (a visual chart). Even a perfect router over these current readers can reach at most **11/20** (`9 + 2`).

### What the 2 papers prove
1. **MMLongBench-Doc (Ma et al., NeurIPS 2024; inspected preprint `arXiv:2407.01523v1`) [1]:** Tested 14 vision-language models against text LLMs fed OCR text on 130 long PDFs. **12 of 14 vision models performed worse than text-only pipelines**, including *every* open-source vision model (`4.0%–13.1%` F1 vs. Mixtral-8x22B `25.0%` F1). Text won on plain text, most tables, and unanswerable questions; vision helped on charts and complex layouts.
2. **VisRAG (Yu et al., ICLR 2025) [2]:** Showed vision-based RAG can beat OCR-only text RAG on visual/chart datasets (`53.32%` vs. `37.97%` top-1 average with MiniCPM-V 2.6), **but** its advantage shrank toward zero on text-heavy pages, and a small (~3B) single-image vision model degraded sharply when given 3 pages (`36.16% → 28.96%`).

### What we should do next
- Keep **text as the default**, and only escalate to **vision** when deterministic pre-answer checks detect **broken reading order / sparse text** (like Q04) or **chart/figure content** (like Q11)—never on clean digital tables, and never using question IDs or reference labels.
- **How we measure unnecessary vision calls (consistent denominator):**
  - **Unnecessary vision call rate** = `(vision-routed queries with no strict-QA benefit) / (total vision-routed queries)`.
  - A **benefit** means vision passes strict QA while text fails. **Ties** (both pass or both fail) and **regressions** (text passes, vision fails) both count as unnecessary; regressions are also reported separately. If zero queries route to vision, report `N/A (0/0)`.
  - Track **missed recoveries** separately (text-routed queries where text fails and vision passes), and if reporting across all queries, name it **corpus-wide unnecessary vision share** (`unnecessary vision calls / total queries`).
  - The **25% unnecessary vision call rate** cutoff is a **proposed project decision threshold for Tin's approval**, not a literature threshold.

---

## 2. E6 · Citation Verification (*Did the cited page actually prove the answer?*)

### What went wrong in our own test
Our current multiple-page check (`verified_page_set` in `src/retrieval/page_retrieval.py`) only verifies whether the cited `evidence_ids` belong to the 3 retrieved pages. On the vision run, that let three failures slip through:
- **Q10:** Answer was close to the chart value, but cited unrelated pages instead of the chart page.
- **Q21 (critical failure):** Asked about **Tesla** (not in our PDFs). The vision model hallucinated Tesla figures and attached **valid, allowed `evidence_ids`** from unrelated PDFs—passing our ID check.
- **Q22:** The model tried to refuse (*"Not covered"*), but missed the exact multiple-page refusal protocol `{"answer": "NOT_COVERED", "evidence_ids": []}` and got recorded as `invalid_citation`. *(Note: the legacy single-page and scan protocols use singular `evidence_id` instead of plural `evidence_ids`.)*

### What the 2 papers prove
3. **ALCE (Gao et al., EMNLP 2023) [3]:** Evaluates citation support at the **statement level** (individual sentences on ASQA/ELI5 or list entities on QAMPARI—not whole-answer pass/fail). Under 5-passage `VANILLA` prompting, **statement-level citation recall / precision** was only **51.1% / 50.0%** (ChatGPT) and **44.0% / 50.1%** (GPT-4) on ELI5, and **20.5% / 20.9%** (ChatGPT) and **25.9% / 27.0%** (GPT-4) on QAMPARI; even with 5 oracle passages, ChatGPT reached **74.5%** statement-level citation recall on ASQA. ALCE's verifier (`TRUE`) is an **11B** model (MiniCheck §E.2.1 ran it on 2× 48 GB A6000 GPUs).
4. **MiniCheck (Tang et al., EMNLP 2024) [4]:** Trained compact **355M–770M** fact-checkers (`MiniCheck-FT5`, `74.7` BAcc) that closely matched GPT-4 (`75.3`) at >400× lower cost (`$0.24` on 1× A6000 vs. `$107`). **Warning:** Accuracy dropped near chance (`59.0`) on expert domains (`EXPERTQA`), claim decomposition hurt MiniCheck-FT5 (`-1.4` points), neither paper tested financial tables/units/refusals, and **local 8 GB laptop latency and VRAM headroom are still unmeasured**.

### What we should do next
- Use a **two-layer post-generation gate**:
  1. **Deterministic checks:** Enforce the exact multiple-page refusal format `{"answer": "NOT_COVERED", "evidence_ids": []}` (fixing Q22) and verify that stated numbers, units, and periods appear in the cited pages.
  2. **Lightweight local entailment check:** Pissoth's current `#20` implementation uses **heuristic checks and optional Qwen3 verification**; **MiniCheck (355M–770M)** is a **proposed research candidate** to benchmark locally (after unloading the generator) rather than a guaranteed fit. Include a **negative test** with a real but **irrelevant** corpus page (simulating Q21).
- Report **citation validity**, **claim support**, **false refusal**, and **exact `NOT_COVERED` compliance** separately. Coordinate with Tin so **E1 (`#19`)** and **E6 (`#20`)** do not duplicate unit/period checks.

---

## 3. E7 · Hybrid Retrieval (*BM25 vs. Dense `bge-m3` vs. RRF*)

### What happened in our own test
- **Pair A's BM25 + heading rule** already achieved **18/20** page Hit@5 (all 18 in the top 3; `0.775` MRR@5), missing only **Q17** (appendix) and **Q19** (annotated pages missed, though related figures were found).
- **Pair B's earlier Story 2 evaluation** (separate setup: 500-token chunks, no OCR, with a reranker) showed **Dense alone (`75%` Hit@5)** beat **Hybrid RRF (`65%`)** and **Hybrid + Reranker (`70%`)**—for example, Q19 dropped from dense rank 2 to hybrid rank 6.

### What the 3 papers prove
5. **Cormack et al. (SIGIR 2009) [5]:** Introduced Reciprocal Rank Fusion ($\sum \frac{1}{60+\text{rank}}$) and showed it beat individual rankers on TREC and LETOR—**but** they fused **5 to 30 systems**, not just 2. RRF ignores raw confidence scores and gives both rankers equal weight.
6. **BGE-M3 (Chen et al., ACL 2024 Findings) [6]:** On long documents (`MLDR`), **BGE-M3's dense vector alone (`52.5` avg / `48.9` EN) actually trailed BM25 (`53.6` XLM-R / `64.1` Lucene)**. BGE-M3's long-doc gains came from its learned sparse head (`80%` lexical + `20%` dense)—but local Ollama `bge-m3` exposes **dense only**.
7. **Bruch et al. (ACM TOIS 2023; inspected preprint `arXiv:2210.11934v2`) [7]:** Compared unweighted RRF ($\eta=60$) vs. bounded score-normalized Convex Combination (**TM2C2**, $\alpha=0.8$) for 2-system BM25 + dense (`all-MiniLM-L6-v2`) at deep cutoffs (**NDCG@1000 / Recall@1000**; **@100** on SciFact/NFCorpus). **TM2C2 beat RRF($\eta=60$) significantly on all 9/9 datasets ($p<0.01$)**, including financial **FiQA** (`0.496` vs. `0.464‡`). Single retrievers significantly beat RRF($\eta=60$) ($p<0.01$) on **3/9** datasets (MS MARCO, Quora, HotpotQA), and on **FiQA**, Dense (`0.467`) was **numerically higher** than RRF (`0.464‡`) without a reported $p<0.01$ marker.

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
| **TRUE / FT5 / DBTA / RBTA** | Fact-checking model backbones | `TRUE` = T5-11B NLI judge (ALCE); `FT5`/`DBTA`/`RBTA` = compact 770M/355M MiniCheck candidates. |

### Evaluation Metrics & Benchmarks
| Term | Full Name | Plain-English Meaning |
| :--- | :--- | :--- |
| **F1 / EM** | F1 Score / Exact Match | Standard QA accuracy metrics (VisRAG uses 5%-relaxed EM for numbers). |
| **BAcc** | Balanced Accuracy | Average accuracy across supported and unsupported claims (prevents class imbalance skew). |
| **Cit. Rec. / Cit. Prec.** | Statement-Level Citation Recall / Precision | In ALCE [3], % of statements entailed by cited passages (recall) and % of citations needed on entailed statements (precision)—not whole-answer support. |
| **Hit@1 / Hit@5** | Top-1 / Top-5 Hit Rate | Share of queries where at least one target page appears in the top 1 or top 5 results. |
| **MRR@5 / MRR@10** | Mean Reciprocal Rank | Average of $1/\text{rank}$ of the first relevant page (rewards ranking the right page #1). |
| **nDCG@10 / NDCG@1000 / MAP** | Normalized Discounted Cumulative Gain / Mean Average Precision | Standard IR ranking quality scores used in BGE-M3, Bruch et al. (deep @1000/@100 cutoffs), and Cormack et al. |
| **$\kappa$ (Cohen's kappa)** | Inter-rater agreement | Measures how closely an automatic NLI verifier agrees with human annotators (0–1). |
| **OOD** | Out-of-Domain | Zero-shot evaluation on datasets/domains not seen during training. |
| **ALCE / ASQA / QAMPARI / ELI5** | Citation & QA benchmarks | Open-domain citation evaluation benchmark [3] and its 3 prose QA datasets. |
| **MLDR / FiQA / BEIR / TREC / LETOR** | Retrieval benchmarks | Long-doc multilingual (`MLDR`), financial QA (`FiQA`), and standard IR benchmarks. |
| **TXT / LAY / CHA / TAB / FIG / UNA** | MMLongBench-Doc categories | Text, Layout, Chart, Table, Figure, and Unanswerable questions. |
| **DPI / ctx / VRAM** | Dots Per Inch / Context window / Video RAM | Page render resolution (`160 DPI`), max tokens (`8192`/`16384`), and GPU memory (`8 GB`). |
