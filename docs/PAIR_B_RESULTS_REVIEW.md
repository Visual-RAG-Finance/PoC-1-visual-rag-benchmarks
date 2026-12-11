# Pair B shared benchmark: evidence review

Reviewed 11 December 2026. This is an offline audit of submitted retrieval evidence. PDF extraction and model execution were not repeated on the review machine. Exact executed-source reproducibility remains qualified by the run's recorded uncommitted files.

## Sources and scope

Pair B repository: `Visual-RAG-Finance/PoC-2-embedding-benchamrk` (repository spelling retained). Source snapshot: [`75ba868a7b5a028f0190565979b917c5ccaaf0a1`](https://github.com/Visual-RAG-Finance/PoC-2-embedding-benchamrk/commit/75ba868a7b5a028f0190565979b917c5ccaaf0a1).

- [Full rerun JSON](https://github.com/Visual-RAG-Finance/PoC-2-embedding-benchamrk/blob/75ba868a7b5a028f0190565979b917c5ccaaf0a1/results/story2_reproducible_results.json): Git blob `c486b4e5feae98a7c80e5ac5a721717e6fa52c19`; SHA-256 `a8659eb65672752452d5833a2b8aba8ace1d6b8c85470cca186191e19192cb48`.
- [Rankings CSV](https://github.com/Visual-RAG-Finance/PoC-2-embedding-benchamrk/blob/75ba868a7b5a028f0190565979b917c5ccaaf0a1/results/story2_reproducible_rankings.csv) and [per-query CSV](https://github.com/Visual-RAG-Finance/PoC-2-embedding-benchamrk/blob/75ba868a7b5a028f0190565979b917c5ccaaf0a1/results/story2_reproducible_per_query.csv) are companion exports; this audit independently derives metrics from the full JSON rankings.
- Recorded run commit: `fdd8c993e696e806a41150f930269cba841e8d2d`, branch `fix/story2-reproducibility`, `dirty=true`. Recorded provenance timestamp: `2026-12-11T15:36:49.645438+00:00`.
- Original baseline JSON/CSV Git blobs remain `e35a673c8c878a1f53beb73ec0f29bc00f0a36f7` and `5f26bf6c8f50274f0f0f6740b65963914f1e8e06`. New results are kept separately.

The recorded command uses `--chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --reranker bge_reranker_512 --device cpu --force-rebuild --output-prefix story2_reproducible`. It indexes 884 chunks from existing pdfplumber extracts, without OCR. Query vectors from dense search are reused by hybrid and reranked stages. No answer-generation model is called by this comparison runner.

The recorded seven raw-PDF SHA-256 hashes exactly match [Pair A's approved suite](../data/suites/capstone.json); the recorded PDF page counts total 450. The 24 question texts and reference page sets match [the shared review key](../data/questions.json). Recorded raw file hashes/page counts are checked against the approved inputs; this audit does not claim to have independently opened Pair B's raw PDFs. The extract records have `source_pdf_sha256=null`, so their binding to the PDFs was not independently established by a fresh extraction.

## Independent checks

[The audit summary](evidence/pair-b-review-summary.json) and [120-record page ledger](evidence/pair-b-page-metrics.csv) retain derived metrics and limits. Checks covered all five methods and all 24 questions: 120 records and 2,400 ranked chunk entries.

For every record, the audit checked question/reference identity, sequential ranks, unique chunk IDs, score ordering, and the saved page collapse. Every list contains at least five unique pages. Reranker candidates match hybrid candidates, and all 480 reranked scores reproduce a single sigmoid of their saved raw logits within saved precision. All per-query/category/overall page metrics and all seven threshold-sweep rows recompute within rounding precision.

Page collapse retains the first occurrence of each unique page in ranked chunk order (`first_occurrence_max_score`). Metrics below use the first five collapsed pages from 20 candidate chunks, not an exhaustive corpus-wide page ranking. Hit@5 counts any reference-page match; mean Recall@5 counts the fraction of annotated pages found per question; complete coverage requires the full annotated set. These are reference-list metrics: alternative supporting pages can exist outside the list, and multiple listed pages need not all be necessary to answer.

| Method, 20 answerable questions | Page Hit@1 | Page Hit@5 | Page MRR@5 | Mean target-page Recall@5 | Complete target-set coverage@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 65% (13/20) | 75% (15/20) | 0.7000 | 75% | 75% (15/20) |
| BM25 standard | 50% (10/20) | 65% (13/20) | 0.5667 | 62.5% | 60% (12/20) |
| BM25 financial | 50% (10/20) | 65% (13/20) | 0.5667 | 62.5% | 60% (12/20) |
| Hybrid RRF | 65% (13/20) | 65% (13/20) | 0.6500 | 65% | 65% (13/20) |
| Hybrid + reranker | 55% (11/20) | 70% (14/20) | 0.6167 | 67.5% | 65% (13/20) |

Hybrid + reranker is the configuration shown in the shared comparison, with dense results labelled separately. Dense is stronger on this suite; there is no measured basis here to declare the most complex pipeline the winner. Q19's first target falls from dense page rank 2 to hybrid page rank 6 and reranked page rank 11 (chunk rank 15). On Q02, the reranked top five include p18 but omit reference p14; p9 is also retrieved and is a valid alternative support location in Pair A's answer review.

The reranked category Hit@5 / MRR@5 values are prose 100% / 0.8750, tables 75% / 0.5833, charts 100% / 0.9000, scans 25% / 0.2500, and calculations 33.3% / 0.3333. Finding a chart page is not proof that the system read its plotted values correctly. Q08, Q14, Q15, Q17, and Q20 have no reference-page hit in the saved top-20 chunks. Adding OCR is a proposed experiment, not an already measured remedy.

## Out-of-scope score gate

The explicit `raw_logit_sigmoid` implementation replaces the old run's extra sigmoid. Its saved raw/converted scores pass the independent arithmetic check.

| Question | Converted top score | Rejected at threshold 0.30? |
| --- | ---: | --- |
| Q21, Tesla | 0.176442 | Yes |
| Q22, MSCI forecast | 0.966235 | No |
| Q23, NVIDIA FY25 | 0.035976 | Yes |
| Q24, El Paso wrong year | 0.999154 | No |

At each tested threshold 0.20, 0.30, 0.40, and 0.50, rejection is 2/4 OOS (50%), with 1/20 answerable false rejection (5%, Q15). At 0.10, only Q23 is rejected (1/4); at 0.60 and 0.70 the false rejection counts rise to 2/20 and 4/20. These are retrospective score-gate checks on an exposed evaluation suite, not held-out calibration or generated-answer refusal accuracy. High document relevance does not prove support for the requested year or forecast.

## Timing and memory boundaries

The source records a CPU run, 12 logical cores and 15.6 GB system RAM; its report names an i5-13420H. Model identifiers are `bge-m3:latest` and `BAAI/bge-reranker-v2-m3`, with reranker maximum length 512. Python/package versions are retained in the source JSON. Immutable model digests/revisions are not recorded.

| Measurement | Saved result and scope |
| --- | --- |
| Chunk construction | 0.32 s from existing extracts, fresh cache |
| Bulk embedding | 1184.59 s, fresh embeddings |
| SQLite insertion | 0.351 s; index disk size reported as 6.03 MB |
| Sum above | 1185.261 s / 19.75 min; PDF parsing excluded and unmeasured |
| Dense query mean, Q01-Q20 | 2267.081 ms, uncached query embedding + search |
| Hybrid query mean, Q01-Q20 | 7.8 ms reported, cached query vector |
| Hybrid + reranker mean, Q01-Q20 | 27745.188 ms, cached hybrid stage + CPU reranking; excludes answer generation |
| Peak Python RSS during indexing | 0.212 GiB; excludes Ollama process memory |
| Peak Python RSS during reranking | 3.072 GiB; excludes Ollama process memory |

RSS values use the source monitor's division by 1024 cubed, so they are labelled GiB here. These process measurements differ from Pair A's GPU-wide/system-used samples. There is no measured all-process RAM total, 4 GB machine fit, GPU speedup, or common-hardware speed comparison.

## Remaining follow-up for Pair B's agent

[The short provenance questionnaire](to-questionnaire-pair-b-run-provenance.md) collects the operator's missing run-time facts. It is a draft for Tin to pass along; no message has been sent.

1. Identify what `dirty=true` covered at run time. Record the available file-level status/diff or recovery evidence and whether tracked executable code differed from `fdd8c99`. If that history is unavailable, preserve the uncertainty explicitly. The committed comparison from `fdd8c99` to the source snapshot changes reports, outputs, and ignore rules; it shows no committed Python change, but cannot recover an unrecorded local diff.
2. Make `test_workspace_provenance_integrity` work with raw PDFs both absent and present. The current test unconditionally expects `raw_pdfs_missing`, although the benchmark requires those files for its verified input manifest. Prefer isolated temporary PDF fixtures with controlled page-count handling, retaining the real workspace checks for seven extracts and 24 questions. Follow the project's test workflow and show the relevant failing/passing test evidence.

Completion means a documented provenance qualification and lightweight tests covering both PDF-presence states. Preserve both result sets. No fresh full model benchmark is needed to recalculate these saved metrics; a provenance rerun would be a separate decision if exact executed-source identity cannot be recovered. Code/test follow-up and evidence changes belong in separate reviewed PRs. Team/Jira sign-off and independent Pair C evidence review remain pending; this report makes no production architecture decision.
