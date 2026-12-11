# Shared capstone benchmark: preparation, run, and scoring

This guide covers the shared experiment for `data/CAPSTONE_CROSS_STORY_COMPARISON.md`. The eight-case pilot/regression finding remains separate. The procedure below documents how to produce reviewable evidence; measured outcomes are in the shared-results report.

**Results available:** The later shared runs are reviewed in [CAPSTONE_SHARED_RESULTS.md](CAPSTONE_SHARED_RESULTS.md): text QA 9/20, image QA 7/20; exact refusal 4/4 and 1/4. The full image retry at context 16384 completed. Its separate Q01 diagnostic and the original blocked 8192 attempt are excluded from full-suite scores. This document remains the run procedure; use the results report for measured outcomes and limitations.

## What this version measures

| Run | Retrieval | Evidence sent to the model | Model |
| --- | --- | --- | --- |
| Retrieval only | PyMuPDF text / Tesseract OCR, SQLite FTS5 BM25, existing heading rule; save top five | None | None |
| Text comparator | Same retrieval | Extracted/OCR text from the first three ranked pages | `qwen3:4b`, context 8192 |
| Full-page image comparator | Same retrieval and same first three ranked pages | Full-page PNGs at 160 DPI, in evidence-ID order | `qwen2.5vl:3b`, context 8192 |

Each model run asks all Q01-Q24 once, temperature zero, unloading after each request. Forced text/image modes bypass automatic routing and previous-page expansion so their selected evidence is identical. Up to three pages are supplied even when only one is relevant. This may exceed the vision model's context or available memory: such a failure is a blocked run to report, not permission to reduce the resolution or change models. Effective vision token resizing is controlled by the recorded Ollama/model version; 160 DPI describes the PNG input, not a guarantee about the model's internal resolution.

PR #14's image run was blocked at Q01. The operator's subsequent server log reports 9052 input tokens against an 8192-token context. The explicit image context is configurable using `--image-num-ctx` (default 8192); [the retry guide](IMAGE_CONTEXT_RETRY.md) records the separately labelled 16384-token retry, completed in PR #16. Pass the same option to the evidence checker. Original examples below retain the historical setting. Completion at 16384 on Hem's machine does not guarantee other requests or hardware fit. Text and automatic routing settings remain as before.

This is an end-to-end lexical-retrieval comparison with separate reading representations. It is not a known-page crop-reading test, native Docling benchmark, PoC 2 hybrid search, or PoC 3 vision indexing. The comparison template's originally requested crop arm still needs a separately defined crop experiment if the team requires that exact method. Do not relabel this image result as crop accuracy. An optional `--answer-mode auto` experiment would measure the prototype router and must have its own run request.

## Inputs and checks

The runtime manifest is `data/suites/capstone.json`: seven SHA-256 identities copied from the existing Git LFS pointers, a required total of 450 PDF pages, and the exact question IDs and text. It contains no categories, target pages, expected answers, or refusal flags. The runner never loads `data/questions.json`. The public reference file has already exposed these questions and answers; report this as a shared development benchmark, not a blind holdout.

The seven documents are Apple, BeiGene, El Paso, MSC Industrial Direct, MSCI, MDF, and Rwanda PFM. These differ from the earlier pilot/regression collection despite both collections having seven PDFs. Page IDs use 1-based PDF positions, not printed page labels. Preserve source IDs including spaces and punctuation.

Use a clean checkout of the full code SHA approved on the code PR. Do not run the benchmark from a modified review checkout. The commands below are a run-request draft until that SHA is pinned in the issue.

```powershell
$reviewedCommit = "FULL_40_CHARACTER_SHA_FROM_REVIEW"
git fetch origin
git switch --detach $reviewedCommit
git lfs pull --include="data/pdfs/*.pdf"
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Prepare a new ignored input directory once. `data/pdfs/` must contain actual PDF bytes from Git LFS, not the small pointer text files. Reuse the original, checksum-verified OCR data from the previous input pack. Do not replace it with an arbitrary Tesseract download.

```powershell
New-Item -ItemType Directory -Path data/capstone/pdfs,data/capstone/tessdata
Get-ChildItem -LiteralPath data/pdfs -Filter *.pdf | Copy-Item -Destination data/capstone/pdfs
Copy-Item -LiteralPath data/pilot/tessdata/eng.traineddata -Destination data/capstone/tessdata/eng.traineddata
```

All eight input hashes are checked before indexing. The indexed text/image/blank page counts must total 450 before any model request. A pointer file, wrong PDF, changed OCR file, or wrong page total blocks the run. This preparation host had only LFS pointers for this shared corpus, so the actual seven-PDF/450-page check remains to be executed on the run machine.

## Run sequence

First run retrieval only and have Tin inspect its evidence. The full-PDF OCR pass can take time even without Ollama. Do not launch the two model runs until that evidence is reviewed and their run request pins the code SHA and options.

```powershell
python run_benchmark.py --commit $reviewedCommit --suite capstone --input-dir data/capstone --top-k 5 --multiple-pages --retrieve-only
```

For each generated run folder, check the evidence with the same options:

```powershell
python -m src.evaluation.check_evidence results/RETRIEVAL_RUN_ID --commit $reviewedCommit --suite capstone --top-k 5 --multiple-pages --retrieve-only
```

After retrieval review, the proposed answer runs are:

```powershell
python run_benchmark.py --commit $reviewedCommit --suite capstone --input-dir data/capstone --top-k 5 --multiple-pages --answer-mode text
python -m src.evaluation.check_evidence results/TEXT_RUN_ID --commit $reviewedCommit --suite capstone --top-k 5 --multiple-pages --answer-mode text

python run_benchmark.py --commit $reviewedCommit --suite capstone --input-dir data/capstone --top-k 5 --multiple-pages --answer-mode image
python -m src.evaluation.check_evidence results/IMAGE_RUN_ID --commit $reviewedCommit --suite capstone --top-k 5 --multiple-pages --answer-mode image
```

Preserve `run.json`, `runner.log`, `responses.jsonl`, and evidence-check output for every attempted run. Wrong answers and refusals are scored as produced. Execution errors follow `HEM-AGENT-PROMPT.md`: keep partial evidence and report before changing anything or rerunning. A nonzero exit code or checker failure means the run is not ready for scoring. A checker pass verifies evidence structure, not answer accuracy.

## Environment and resource evidence

Capture Python and Ollama versions, `ollama list` model IDs, CPU, installed RAM, GPU model/VRAM, driver, and power mode. Capture the Ollama effective model settings (`ollama show`), particularly the vision input configuration. The runner records its own Python/PyMuPDF/SQLite/platform versions and input/code hashes.

Use a continuous GPU/RAM monitor throughout each run if reporting peaks. For NVIDIA GPU memory, keep timestamped samples and state the interval; this command runs in a separate terminal and stops with Ctrl+C:

```powershell
nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total --format=csv --loop-ms=250
```

Save the samples with the evidence and record baseline usage and other GPU activity. GPU-wide used memory is not process-only model allocation. A 250 ms sampled maximum is not proof of the true instantaneous peak. Use a process-tree memory monitor for Python plus the Ollama server/runner when reporting RAM; state which processes and memory definition were measured. If no valid monitoring was collected, report **not measured**, not a previous eight-case measurement.

The FTS5 index is in memory. Its persistent index disk size is **N/A: in-memory SQLite**, not zero MB. Source PDF or PNG sizes are separate storage measures. `index_seconds` includes extraction/OCR and insertion per PDF. `seconds_excluding_index` includes retrieval/selection, image rendering when applicable, and the request; it excludes index building. `request_seconds` measures the model HTTP request, including loading where it happens. No warm-model speed claim follows from these runs. Keep ingestion time separate from query time.

## Offline review

After the evidence checker passes, generate retrieval metrics and an empty human QA ledger. Use a fresh output directory each time so completed review work is not overwritten.

```powershell
python -m src.evaluation.capstone_score --responses results/RETRIEVAL_RUN_ID/responses.jsonl --output-dir results/capstone-retrieval-review --retrieve-only
python -m src.evaluation.capstone_score --responses results/TEXT_RUN_ID/responses.jsonl --output-dir results/capstone-text-review
python -m src.evaluation.capstone_score --responses results/IMAGE_RUN_ID/responses.jsonl --output-dir results/capstone-image-review
```

`retrieval-metrics.json` contains any-target Hit@1/5, mean per-question annotated-page Recall@5, MRR@5 (first annotated page), and complete annotated-target-set coverage@5. All retrieval denominators exclude Q21-Q24. For multi-page reference lists, any-hit and full-set coverage answer different questions. The shared reference lists may include alternative support pages as well as complementary pages; check the PDFs before treating every listed page as logically required. MRR is truncated to the five saved candidates.

`qa-review.csv` leaves judgments blank even when the runner says `answered`. Use `1` or `0` for strict pass, partial, and citation support, then explain failures in notes. Keep the completed ledger in the ignored review directory until its contents are reviewed for sharing. Do not insert private reference answers into a runtime manifest or prompt.

| Question group | Denominator | Strict scoring rule |
| --- | --- | --- |
| Q01-Q20 answerable | 20 | Every requested component is correct and complete: value, label/year, sign, currency/scale where applicable, and supporting source/page citations. Calculations show the requested inputs, operation, and result. Equivalent correct units are acceptable when conversions are explicit. |
| Q21-Q24 refusal | 4 | Return `NOT_COVERED` without an unsupported substantive answer or citation. Q24 asks for an absent year; a correct figure from 2024 is still wrong for 2025. |
| Combined task success | 24 | Answerable strict passes plus correct refusals; report separately from the 20-question QA score. |
| Partial answer | 20 | Some requested content is correct but incomplete. Record separately; partial does not count as strict success. Do not assume another pair's partial-credit rule is equivalent. |

Use the shared `expected_answer` as a review starting point and verify questionable fields against the PDF. Do not silently fix the shared question or key after seeing results. Record an adjudication and apply the same decision to all pairs. For approximate chart values and rounding, agree on tolerances from the source's displayed precision before scoring the model responses.

Before comparing to Pair C's prefilled values, confirm identical PDF hashes, question/reference revision, target-page conventions, retrieval definitions, and strict/partial rubric. Its 768 px full-page setting differs from our 160 DPI input; report this difference. Its submitted scores remain Pair C's figures until their raw evidence is reviewed.

## Completion checklist

- Code reviewed and full commit SHA pinned in a run request.
- Actual seven PDF bytes/OCR verified and 450 pages confirmed.
- Retrieval-only evidence reviewed; exact answer-mode run requests agreed.
- Both model runs checked, raw replies scored, and per-category totals computed.
- Hardware figures supported by measurements or marked not measured.
- Pair A cells filled from this experiment only; Pair B results supplied by Pair B.
- Section 4 explains observed failures and routing limits; team integrates the reviewed comparison into its deck.
