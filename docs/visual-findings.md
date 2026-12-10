# PoC 1: Visual reading and routing findings

**Group 24 · Finance Visual Document RAG Assistant · 10 December 2026**

## Verdict

Proceed with a local text-and-vision prototype for English financial PDFs. Use text when the relevant values and their row, year, sign, currency, and scale remain readable. Use vision when the answer depends on a chart label or a scan whose layout is lost in text extraction. Validate the important financial fields and resolve citations from supplied page metadata.

The reviewed integrated runs produced **7/8 strict final passes**. All eight final numerical results and citations were correct, but Amazon omitted the input values and years needed to justify its calculation. Two MDF cases passed only after built-in validation triggered a second model request. These are pipeline results after validation and correction, not an 8/8 first-answer model score.

The planned pilot and regression batches are complete. The evidence supports a prototype decision on these fixed cases. It does not establish production readiness, accuracy on arbitrary PDFs, or Khmer support. Team sign-off on this report is still required.

## Evidence and scoring

Keep the following experiments separate. They use different inputs and measure different stages.

| Experiment | Evidence reviewed | What it measures |
| --- | --- | --- |
| Initial model comparison, 7 December | Eight cases across four models: 32 saved response records | Reading supplied text or known image crops; retrieval is outside this comparison |
| Historical holdout and retest, 8 December | 18 approach/case rows and six later retest records | Routing on known pages and targeted corrections; different timing scopes |
| Integrated pilot, issue #7 / PR #8 | Four full-PDF cases, single-page answer mode | Retrieval, routing, model answers, scan checks, and citations |
| Integrated regression, issue #9 / PR #10 | Four full-PDF cases with `--multiple-pages` | The same pipeline plus multi-page evidence and chart handling |

The two integrated batches ran the reviewed code at `434023ce7540c97d2c6ac6ed0c3528c1f0171159`. They share seven source PDFs across eight questions. The cases were selected and refined during development, so they are not a blind held-out accuracy estimate. Earlier Cambodia checks in PRs #2 and #6 verified the workflow; they are excluded from the eight-case score.

A strict pass requires the requested value, period, sign, currency, scale, and supporting citation. Calculations also require the correct signed input values under the correct years. A correct total without those inputs is incomplete. A valid evidence ID alone does not prove that the cited page supports the answer. A wrong answer remains usable benchmark evidence; it is not a reason to discard a run or silently retry it.

## Integrated results

### Case-level scores

Page numbers are 1-based positions in the PDF, not printed page labels. Each row links to the original committed response file.

| Batch / case | Final answer | Supporting PDF pages | Strict result and qualification |
| --- | --- | --- | --- |
| [Pilot: Microsoft investing change](../evidence/20261210T073553Z-pilot-tz5mfr20/responses.jsonl) | 2024 −96,970; 2023 −22,680; change −74,290 million USD | Microsoft 47 | Pass; both signed inputs and years are present |
| [Pilot: Amazon property change](../evidence/20261210T073553Z-pilot-tz5mfr20/responses.jsonl) | 48,488 million USD | Amazon 65 | Incomplete; omits 252,665 for 2024 and 204,177 for 2023 |
| [Pilot: Cambodia ending cash](../evidence/20261210T073553Z-pilot-tz5mfr20/responses.jsonl) | 10,847,513 million KHR | Cambodia 18 | Pass on the first model request |
| [Pilot: MDF ending cash](../evidence/20261210T073553Z-pilot-tz5mfr20/responses.jsonl) | 36,996,605 Pakistani rupees | MDF 8 | Pass after built-in retry; first currency field was `Ruppes`, rejected as incomplete |
| [Regression: Apple other income/expense](../evidence/20261210T074853Z-regression-txvhvepj/responses.jsonl) | −565 million USD for full-year 2023 | Apple 1 | Pass; correct year, negative sign, currency, and scale |
| [Regression: BeiGene operating plus financing](../evidence/20261210T074853Z-regression-txvhvepj/responses.jsonl) | −140,631 + 193,449 = 52,818 thousand USD for 2024 | BeiGene 6 and 7 | Pass; both inputs and both supporting pages are cited |
| [Regression: MDF balance-sheet cash](../evidence/20261210T074853Z-regression-txvhvepj/responses.jsonl) | 36,996,605 Pakistani rupees | MDF 4 | Pass after built-in retry; first answer selected the wrong amount, 127,398,885 |
| [Regression: El Paso actual allocation](../evidence/20261210T074853Z-regression-txvhvepj/responses.jsonl) | 15% private equity | El Paso 92 | Pass; uses the actual-allocation chart, not the target chart or the detailed table |

The [case ledger](evidence/integrated-case-scores.csv) records the model, attempts, retrieval coverage, answer, citations, and source run for every case.

### Results by pipeline stage

| Measure | Pilot | Regression | Combined |
| --- | ---: | ---: | ---: |
| Complete required-page set in the initial ranked top three | 4/4 | 3/4 | 7/8 |
| Complete required-page set supplied after evidence selection | 4/4 | 4/4 | 8/8 |
| Correct final supporting citations | 4/4 | 4/4 | 8/8 |
| Strict pass on the first model request | 2/4 | 3/4 | 5/8 |
| Strict final pass after built-in correction | 3/4 | 4/4 | 7/8 |
| Model requests, including built-in retries | 5 | 5 | 10 |

BeiGene explains the retrieval difference. The initial top three lacked required page 6. The continued-statement lookup added that preceding page from the same document. Both pages 6 and 7 then reached the model and appeared in its citations. Attribute this recovery to evidence selection; do not report it as complete top-three retrieval.

The MDF balance-sheet check independently located the requested row and 2024 column in OCR. It rejected the first model amount because it disagreed with that cell, then retried with a crop of the same page. No private expected answer was inserted into the prompt. The first wrong response and the successful correction remain in the evidence.

Amazon exposes a remaining validation gap. The citation mapper accepted a supported amount, but it did not enforce the question's requirement to show calculation inputs. The human scoring rule therefore rejected an answer that the runner labelled `answered`. That label means the response passed the runner's checks, not that it received a strict human pass.

## Earlier four-model comparison

The original archive contains 32 completed case/model records: eight questions across Qwen3 4B, Qwen3 8B, Qwen2.5-VL 3B, and Qwen2.5-VL 7B. The review checked record identity, request timings, text-input hashes, and ordered image hashes against the saved inputs. Individual raw-record hashes and scoring decisions are listed in [baseline-model-scores.csv](evidence/baseline-model-scores.csv).

| Model / supplied evidence | Strict passes | Mean request time | Median request time |
| --- | ---: | ---: | ---: |
| Qwen3 4B / extracted text | 5/8 | 19.6 s | 18.3 s |
| Qwen3 8B / extracted text | 5/8 | 23.4 s | 16.4 s |
| Qwen2.5-VL 3B / image crops | 7/8 | 5.9 s | 6.2 s |
| Qwen2.5-VL 7B / image crops | 7/8 | 33.8 s | 24.2 s |

The submitted summary originally counted Qwen2.5-VL 7B as 8/8. Its Apple answer said “−565 million” without a currency. The strict score is **7/8**, while the submitted score remains unchanged in the source archive. Qwen2.5-VL 3B instead selected the wrong Apple column, returning +269. Both text models answered that case correctly.

Both text models failed the MSC bar-chart value, the El Paso chart's exact whole percentage, and the tilted MDF scan. MSC's needed bar value was absent from the extracted text; refusing that answer was appropriate for the supplied evidence. El Paso's text exposed a different, more precise table value rather than the requested chart label. The tilted MDF OCR lost row alignment. Both vision models recovered these three cases from the supplied crops. Text could still answer the MSCI chart question from a matching table below the chart.

The text extraction method matters. The planned native Docling PDF parser was blocked on Hem's Windows setup. For six digital cases, the recorded workaround rendered pages at 200 DPI and used Docling 2.156.0 OCR plus TableFormer. The two MDF text inputs used Tesseract at 270 DPI. This comparison therefore does **not** validate native Docling PDF extraction. The later integrated runner uses PyMuPDF text and Tesseract OCR; it does not call Docling during its full-PDF runs.

These results do not show a strict-score advantage for 7B over 3B on this sample. The reported memory check on Hem's RTX 4060 Laptop GPU showed 3B fully on the GPU and 7B split 89% GPU / 11% CPU. The saved request times include loading where present and exclude extraction and retrieval. They are one measurement per case, not a general model speed ranking or a memory guarantee for another laptop.

## Historical holdout and targeted retest

The separate holdout archive preserves 18 rows: six questions for each of routed, text-only, and image-only approaches. Its submitted scores are routed 5 correct / 0 abstained / 1 incorrect; text-only 5 / 1 / 0; image-only 3 / 2 / 1. Preserve those historical scores as reported. Do not combine them with the stricter final calculation rubric or the eight full-PDF cases.

This was a known-page/crop comparison, not a full-PDF retrieval test. Some image crops omitted the table row, making refusal appropriate. The archive also records an answer change under the same prompt, evidence, model, and temperature zero between different run conditions. That limits claims of reproducibility from one run.

Six later records cover three repetitions of each Cambodia retest. The budget check reads positioned PDF cells and verifies arithmetic without calling a model. The scan retest returned complete amount/currency/scale fields in three model requests. These records support the source-cell and unit checks, not a six-call model accuracy claim. Their page-to-answer timings must remain separate from request-only measurements.

## Routing recommendation and implementation boundary

| Evidence condition | Recommended prototype behavior | Evidence or limit |
| --- | --- | --- |
| Readable text with intact financial fields | Use Qwen3 4B with the required page text | Digital-table results; larger text model did not improve this eight-case baseline |
| Split or continued statement | Supply all supporting pages and require each needed citation | BeiGene needed the previous-page lookup |
| Exact chart label or value missing from text | Supply the relevant image to Qwen2.5-VL 3B | MSC and El Paso crop results; keep document/page metadata |
| Scan with verified units and a unique row/year cell | Validate fields against source evidence; permit a bounded crop retry | Both MDF corrections show why the first model reply cannot be trusted alone |
| Insufficient or conflicting source evidence | Return the existing insufficient-evidence result | Do not fill missing currency, scale, or values from a private scoring key |
| Difficult visual case after validation | Consider a separately evaluated 7B option if hardware permits | A possible future option; not an automatic escalation validated by these runs |

The implemented runner uses SQLite FTS5/BM25 page search, a named-statement heading rule, a low-text/image-page scan heuristic, and selected special cases. In multiple-page mode, a pie-chart question can select the image route even when text is available. These are prototype rules, not a general learned classifier of financial document difficulty. The current image path normally renders the retrieved full page; the MDF correction uses a smaller crop. It is inaccurate to describe every integrated vision call as a cropped-table request.

PoC 1 does not evaluate PoC 2's BGE-M3, BM25/FTS fusion, reranking, or production PostgreSQL retrieval, nor PoC 3's vision-first indexing. Keep those conclusions with their own experiments.

## Reproducibility and evidence record

The two integrated runs used Python 3.12.10, PyMuPDF 2.2, Ollama 0.40.21, `qwen3:4b` model ID prefix `359d7dd4bcda`, and `qwen2.5vl:3b` prefix `fb90415cde1e`. The earlier comparison additionally used Qwen3 8B `500a1f067a9f` and Qwen2.5-VL 7B `5ced39dfa4ba`. These short IDs are the recorded identifiers, not invented full model digests.

| Integrated run | Evidence | Response SHA-256 |
| --- | --- | --- |
| Pilot, issue #7 / PR #8 | [run metadata](../evidence/20261210T073553Z-pilot-tz5mfr20/run.json) · [log](../evidence/20261210T073553Z-pilot-tz5mfr20/runner.log) · [checker output](../evidence/20261210T073553Z-pilot-tz5mfr20/checker.txt) | `c196ecf4c742135d030efd999853f9385265a6340d9d39313b567e6ff853424a` |
| Regression, issue #9 / PR #10 | [run metadata](../evidence/20261210T074853Z-regression-txvhvepj/run.json) · [log](../evidence/20261210T074853Z-regression-txvhvepj/runner.log) · [checker output](../evidence/20261210T074853Z-regression-txvhvepj/checker.txt) | `c31f4b569e4fa464c90ceeea70eb361e4696b08718325d9a30a7c0f52e97bf49` |

Both committed response files use UTF-8 and LF line endings, and their byte hashes match `run.json`. All four PDFs and the OCR data match their suite's recorded checksums. The evidence checker was independently run on the committed files. The repeated Tesseract warnings are retained in the logs; both runners completed with exit code zero. No model request was rerun for this documentation review.

Earlier PR #2 has a disclosed CRLF/LF conversion: its original Windows response hash differs from the committed LF representation. Hem confirmed the original checksum, and reconstructing those line endings reproduces it. Preserve that historical record; the later fix prevents this mismatch for the final batches.

The archive names, byte counts, SHA-256 values, environment records, and derived totals are in [review-metrics.json](evidence/review-metrics.json). Legacy source archives remain separately retained by the team; this report does not upload them. The original baseline records include personal filesystem paths, so share reviewed copies with disclosed redactions if another reviewer needs those files. The derived ledgers contain archive-relative paths only.

To repeat the evidence check without calling a model:

```powershell
python -m src.evaluation.check_evidence evidence/20261210T073553Z-pilot-tz5mfr20 --commit 434023ce7540c97d2c6ac6ed0c3528c1f0171159 --suite pilot
python -m src.evaluation.check_evidence evidence/20261210T074853Z-regression-txvhvepj --commit 434023ce7540c97d2c6ac6ed0c3528c1f0171159 --suite regression --multiple-pages
```

## Limitations and sign-off

- Eight selected questions, one final run per batch, and reused development cases do not estimate population accuracy or production reliability.
- First-attempt failures remain important: the final 7/8 score includes two validation-driven corrections. Grounded refusal and answer completeness must be measured separately.
- The Amazon case needs stronger calculation-output validation before use beyond this prototype. Do not treat a correct total alone as sufficient justification.
- BeiGene's success depends on a continued-statement lookup outside the initial top three. The current lexical retrieval rules remain limited.
- Khmer, broad unseen-document testing, user access control, production ingestion, concurrency, resource limits, and operational security were not established by these runs.
- The native Docling PDF path remains unverified in the reported Windows environment. Do not report the OCR workaround as native parsing.
- Case ledgers and archived inputs were audited offline. There was no independent reproduction of the final model calls on a second review-controlled machine.

The evidence and planned validation batches are ready for the team's feasibility decision. The remaining closeout work is an independent review of this report and its ledgers, followed by the team's SCRUM-201 sign-off and Jira updates. No additional benchmark run is required by this closeout plan. Further tests belong to a separately approved integration or robustness scope.
