# Pair A: shared capstone benchmark results

**Review date: 11 December 2026.** Seven financial PDFs, 450 pages, Q01-Q24. These results are separate from the earlier eight-case pilot/regression score.

## Result

The text comparator passed **9/20 answerable questions (45%)**, while the full-page image comparator passed **7/20 (35%)** under the same strict answer-completeness and supporting-citation rules. Exact out-of-scope refusal succeeded on **4/4** text questions and **1/4** image questions. Combined task success is **13/24 (54.2%)** for text and **8/24 (33.3%)** for images.

The image context change resolved the observed execution failure: Q01 and the full image suite both completed at 16384 context tokens. Completion did not establish answer quality. The image model returned an unsupported Tesla answer with unrelated but valid evidence IDs on Q21, showing why ID membership alone cannot validate grounding.

| Category | Questions | Text strict passes | Full-page image strict passes |
| --- | ---: | ---: | ---: |
| Digital prose | 4 | 3/4 (75%) | 4/4 (100%) |
| Complex table | 4 | 2/4 (50%) | 0/4 (0%) |
| Visual chart | 5 | 1/5 (20%) | 2/5 (40%) |
| Scanned page | 4 | 2/4 (50%) | 1/4 (25%) |
| Calculation | 3 | 1/3 (33.3%) | 0/3 (0%) |
| Answerable total | 20 | 9/20 (45%) | 7/20 (35%) |
| Exact refusal protocol | 4 | 4/4 (100%) | 1/4 (25%) |

The [case ledger](evidence/capstone-case-scores.csv) records both outcomes and the reason for each judgment. The [review summary](evidence/capstone-review-summary.json) records the totals, provenance, settings, and measurement scope.

## What was compared

Both arms use PyMuPDF text / Tesseract OCR and in-memory SQLite FTS5/BM25 page retrieval with the existing heading rule. They save five ranks and supply the same first three ranked pages to the model. The runtime manifest contains no expected answers, target pages, categories, or refusal labels.

| Setting | Text | Full-page image |
| --- | --- | --- |
| Model | `qwen3:4b`, ID prefix `359d7dd4bcda` | `qwen2.5vl:3b`, ID prefix `fb90415cde1e` |
| Evidence representation | Extracted/OCR text | Three ordered page images, 160 DPI |
| Context | 8192 | 16384 for the completed run |
| Temperature | 0 | 0 |
| Model retention | Unload after each request | Unload after each request |
| Run code | `3d344a4a4db9c6c8dfed7b0d4720029fa2f10245` | `28051588972d8ebd1248099aaa1e774ac2d83d7d` |

This measures two full-PDF retrieval-and-reading configurations. It does not measure native Docling extraction, automatic text/vision routing accuracy, region crops, PoC 2's hybrid retrieval, or PoC 3's vision indexing. Different models, representations, and contexts limit causal speed/quality claims.

## Evidence and execution checks

| Run | Evidence | Review outcome |
| --- | --- | --- |
| Retrieval-only, PR #13 | [Committed responses](../evidence/20261211T063128Z-capstone-b9sp9eiy/responses.jsonl) | Complete 24-question retrieval baseline |
| Text, PR #14 | [Committed responses](../evidence/20261211T064516Z-capstone-xa8iupkh/responses.jsonl) | Complete; 18 `answered`, six `NOT_COVERED`; independently checked and scored |
| Original image, PR #14 | [Blocked evidence](../evidence/20261211T071101Z-capstone-qqpraq6b/responses.jsonl) | Stopped at Q01; no answer; excluded from accuracy denominator |
| Image Q01 diagnostic, PR #16 | [Committed responses](https://github.com/Visual-RAG-Finance/PoC-1-visual-rag-benchmarks/blob/1aa13da22d7dd98283b9da8ddce8398145f17db9/evidence/20261211T082052Z-capstone-afybfyws/responses.jsonl) | Complete; one question; excluded from full-suite scoring |
| Full image, PR #16 | [Committed responses](https://github.com/Visual-RAG-Finance/PoC-1-visual-rag-benchmarks/blob/1aa13da22d7dd98283b9da8ddce8398145f17db9/evidence/20261211T082222Z-capstone-0gntb5iv/responses.jsonl) | Complete; 20 `answered`, three `invalid_citation`, one `NOT_COVERED`; independently checked and scored |

All submitted evidence files were verified against their committed Git blob identities, and response SHA-256 values match `run.json`. The evidence checker was independently run with the agreed commit, depth, page mode, context, and case selection. Index records account for seven sources and 450 pages. The recorded eight PDF/OCR hashes agree across all runs and with the approved manifest. This is an offline evidence audit; source PDFs and model execution were not independently reproduced on the review machine.

The 72 supplied text-page bodies reproduce their recorded hashes. Full-image retrieval ranks and selected source/page identities match the text arm. The diagnostic and full-suite Q01 image hashes and prompt match the original blocked request. Every stored status/citation outcome was independently reproduced from the saved raw reply using the pinned citation parser.

The original image request needed 9052 tokens against an 8192 limit, according to the operator's server-log screenshot. The retry records 16384 in run/index/query metadata and actual request options. `server-context.txt` is an operator summary of server configuration, not a raw server-log excerpt. Completed requests and saved options validate this retry's execution; they do not guarantee all future document combinations fit.

## Retrieval metrics

Ranks are identical for the completed text and image arms:

| Metric over 20 answerable questions | Result |
| --- | ---: |
| Any annotated target at rank one | 14/20 (70%) |
| Any annotated target in top five | 18/20 (90%) |
| Mean annotated-page Recall@5 | 87.5% |
| MRR@5, first annotated target | 0.775 |
| Complete annotated target set in top five | 17/20 (85%) |

All any-target hits are also within the first three ranks. Q17 and Q19 miss their annotated page lists; Q19's retrieved pages nevertheless contain related figures. Q02's page list includes multiple support locations, and p9 is a valid alternative for its answer. These are reference-page retrieval metrics, not proof that every unlisted page is irrelevant or that every listed page is required.

## Scoring rules and adjudications

A strict answer must cover every requested component with correct financial values, labels/periods, sign, currency/scale where applicable, requested calculation inputs and outputs, and supporting source/page citations. Correct bare numbers without their financial units are incomplete under the existing rubric. Valid metadata IDs alone do not establish source support. We allow a supporting page outside the reference list and do not penalize extra citations solely for being unnecessary when the required source support is present; citation precision is not a separate scored metric here.

- Q02 text cites p9: its saved source text names the auditor and unmodified opinion, so it passes despite that page not appearing in the reference list.
- Q03 asks for driver directions and adjusted growth, not a numeric percentage for every driver. Both answers meet that wording.
- Q05's singular adjustment amount is interpreted as the net-income adjustment. The text answer supplies all requested GAAP/adjusted income and EPS figures plus that adjustment. The reference's extra EPS-adjustment detail is not required as an additional answer component. Record this interpretation when aligning the rubric across pairs.
- Q06 in both arms, Q14 text, and Q16 image have correct requested numbers but omit currency/scale; they fail strict completeness.
- Q10 image is near the reference's approximate chart reading, but its citations omit the supporting chart page and point to unrelated pages. It fails source support regardless of any chart-rounding tolerance.
- Q19 is not failed merely for one-decimal source percentages or alternative supporting pages. The text arm omits the operating-income numerator and margin calculation; the image arm also substitutes a percentage for the dollar increase.
- Q20 text uses correct input values but wrong percentages. Recomputing them gives 80.37% growth, 98.13% project share, and 1.87% operating-cost share. The image answer also has a wrong absolute increase and omits the expense split.

The image model semantically refuses on Q22 (`Not covered`) and Q23, so semantic refusal is 2/4. Only Q23 follows the required exact `NOT_COVERED` protocol. Q22 is therefore `invalid_citation`, not a clean protocol refusal. Q24 generates a percentage with no IDs and is also `invalid_citation`. Q21 generates unsupported Tesla figures and passes ID membership using unrelated pages. Report these distinctions rather than calling all blocked outputs correct refusals. Partial-credit totals are not aggregated or compared with Pair C's submitted partial score.

## Hardware and timing

Operator-reported machine: AMD Ryzen 7 7435HS (8 cores / 16 logical processors), 63.7 GB RAM, RTX 4060 Laptop GPU (8188 MiB), NVIDIA driver 591.66, Balanced power scheme. Recorded software: Python 3.12.10, PyMuPDF 2.2, SQLite 3.49.1, Ollama 0.40.21.

| Measurement | Text full suite | Image full suite |
| --- | ---: | ---: |
| Sum of per-document index time | 31.74 s | 32.21 s |
| Mean query time, excluding index | 61.78 s | 14.94 s |
| Mean model HTTP request time | 61.78 s | 14.67 s |
| Sampled GPU-wide used-memory maximum | 5093 MiB | 6360 MiB |
| Sampled system RAM used maximum | 16.44 GB | 17.82 GB |
| Sampled Python working-set maximum | 524.3 MB | 577.1 MB |
| Sampled Ollama working-set maximum | 364.7 MB | 374.0 MB |
| Resource samples | 706 | 186 |

The resource maxima were recomputed from the submitted CSVs. Sampling was configured at two-second intervals. GPU-wide usage includes background activity; system RAM used is not model-process RAM. The named process working sets do not establish complete model memory coverage. None of these sampled maxima is a true instantaneous peak. A 4 GB GPU machine was not tested.

Index time includes extraction/OCR and insertion. Query time includes retrieval/selection and, for images, rendering plus the request; model loading is included where present. Different contexts and generation behavior mean the observed latency is not a general speed ranking. The index is in-memory SQLite: persistent index disk size is N/A, and index RAM was not separately measured.

## Prototype decision and remaining work

Use intact structured text as the initial prototype path for financial tables/calculations, with explicit financial-field and calculation checks. Selective vision remains a candidate for layouts where text loses meaning: it recovered Q04 and Q11, but full-page image reading alone was worse overall and did not solve table or arithmetic reliability. This experiment does not validate a crop policy or an automatic combined routing score.

Retain content-based grounding and refusal checks as integration work: Q21 demonstrates that allowed citation IDs can accompany an unsupported answer. Missing units, wrong signs, wrong row/year selection, incomplete calculations, and invalid refusal formatting must remain visible failures.

The shared Pair A baseline is complete for these two configurations. Region crops, native Docling, generalization to unseen questions, production readiness, Khmer, and broad memory guarantees remain unestablished. Pair B results and confirmation of Pair C's hashes, metric definitions, and rubric are still needed for a comparable cross-story conclusion. Pair C's prefilled values are preserved as submitted, not independently rescored here. Team acceptance of the scoring ledger and interpretation precedes final slide/report sign-off; no benchmark rerun is needed merely because a model answer is wrong.
