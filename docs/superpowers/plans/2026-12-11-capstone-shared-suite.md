# Shared capstone benchmark implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Prepare the exact seven-PDF, 24-question benchmark for reproducible text/image comparison without running models.

**Architecture:** Register a runtime manifest containing questions and source hashes, but no target pages or answers. Extend the existing runner with explicit answer modes and retrieval depth. Keep the shared reference file exclusively in offline review and produce retrieval metrics plus a blank human-scoring ledger.

**Tech Stack:** Python 3.12+, PyMuPDF, SQLite FTS5, local Ollama, pytest.

**Spec:** `data/CAPSTONE_CROSS_STORY_COMPARISON.md` and `data/questions.json` at main `a183772dd082ebd7df31c8f91c86d32ee49d20d3`.

## Global constraints

- Exact Q01-Q24 wording; 20 answerable and four refusal questions.
- Seven PDF hashes come from existing Git LFS pointers; require a verified 450-page corpus before calls.
- Runtime receives no expected answers, categories, or target pages. Treat these development questions as an exposed benchmark, not blind holdout data.
- Keep pilot/regression defaults and historical evidence checks compatible.
- Full-page vision must be labelled full-page vision; native Docling and crop reading remain outside this run.
- Record all failures, model replies, modes, and timings; do not silently rerun.
- Prepare a reviewable code commit and handoff; no heavy benchmark, teammate message, or merge in this step.

## Review focus

- LFS pointer stubs must fail PDF checksum validation before model calls.
- Multi-page targets need both any-hit and complete-page coverage metrics.
- Model refusal must retain its raw response; retrieval-only refusal is not QA evidence.
- New suite must not trigger the checker's legacy-only lookup KeyError.
- Text and image comparisons must use identical retrieved page selection and different input representations.

### Task 1: Shared suite and explicit runner modes

**Files:** `data/suites/capstone.json`, `src/core/config.py`, `src/retrieval/page_retrieval.py`, `src/evaluation/benchmark.py`, `src/evaluation/check_evidence.py`, `tests/test_capstone.py`.

**Interfaces:** Register `SUITES['capstone']`; add `rank(database, question, top_k=3)`, `ask_image_pages(question, candidates, documents)`, `--top-k`, and `--answer-mode {auto,text,image}`. Runtime records both options. Capstone requires top five and multi-page selection; forced modes supply the first three ranked pages with no answer-key access. Index records PDF page counts and validates expected counts before answering.

- [x] Write tests for manifest isolation, top-five ranking, image-page ID mapping, forced same-page selection, new-suite checker support, mode mismatch rejection, and invalid corpus size.
- [x] Run `python -m pytest tests/test_capstone.py -q`; expect failures for the missing behavior.
- [x] Implement the interfaces and preserve legacy defaults. Record full-page image hashes and raw replies, including refusals.
- [x] Run focused tests and all CPU-only tests; expect zero failures.
- [x] Commit the tested runner/suite changes.

### Task 2: Offline scoring and operator handoff

**Files:** `src/evaluation/capstone_score.py`, `tests/test_capstone_score.py`, `docs/CAPSTONE_RUN.md`, `data/CAPSTONE_CROSS_STORY_COMPARISON.md`, `README.md`, `AGENTS.md`, `docs/PROJECT_STRUCTURE.md`, `.github/ISSUE_TEMPLATE/benchmark-run.md`.

**Interfaces:** `retrieval_metrics(questions, records)` computes any-target Hit@1/5, page Recall@5, first-target MRR, and complete-page coverage. CLI consumes a completed capstone responses file and generates metrics plus a blank CSV for human QA judgments. It rejects missing/duplicate cases and does not count retrieval-only results as QA successes.

- [x] Write tests with multi-page targets, missed pages, refusal-only questions, and duplicate/missing records; run and observe failure.
- [x] Implement offline metrics and ledger output without model calls or automatic semantic grading.
- [x] Document exact preparation/run/check commands, model/hardware records, memory/latency measurement boundaries, and pending corpus/model checks.
- [x] Correct template labels and add benchmark status without filling unmeasured result cells.
- [x] Run the whole suite, CLI help checks, syntax compilation, and diff checks. Ruff is not installed, so no Ruff pass is claimed; commit.
- [x] Request a final independent code review and address material findings before handoff.

## Execution record

- Baseline: 56 CPU-only tests passed.
- Isolated checkout tree verified byte-for-byte against current main tree `fd8cf3527c9266ef99e5cf604a08df10336c4c0a`.
- Git network access is unavailable on this host. Current signed main commit was reconstructed from GitHub's verified payload and checked against its exact SHA. No source checkout was changed.
- Proceeding in this session under the user's instruction to start the previously proposed preparation step.

- Task 1: complete. Shared suite and runner/checker behavior verified by focused tests, synthetic PDF inputs, and the full suite.
- Task 2: complete. Offline retrieval metrics, blank QA ledger, and operator guide verified; actual PDF/model evidence remains pending.
- Ruling: commit both tasks atomically so linked run instructions and runtime changes arrive together; splitting would temporarily leave references to missing files.
- Final independent review: two important checker gaps reproduced and fixed with failing-then-passing tests. Missing/malformed candidate lists now fail; index retrieval-only mode must match; explicitly empty candidates remain valid.
- Final verification: 75 CPU-only tests passed in 10.33 seconds; five CLI help checks, compileall, and git diff --check passed. Ruff unavailable in the installed environments.
- Review boundary: source PDF hashes/page total, OCR/model behavior, memory and answer accuracy await real execution. Native Docling/crop performance is outside this full-page comparator; keeping those cells pending avoids a false comparison.
