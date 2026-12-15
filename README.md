# Visual RAG benchmarks

Standalone tests for the English financial PDF proof of concept. The full-PDF runner retrieves candidate pages, chooses the text or vision route, and records citations and raw model replies for review.

## Reviewed PoC findings

For the seven-PDF / 450-page / 24-question benchmark, read [the shared capstone results](docs/CAPSTONE_SHARED_RESULTS.md) and [cross-story comparison](data/CAPSTONE_CROSS_STORY_COMPARISON.md). Reviewed strict QA is text 9/20 versus full-page image 7/20, with exact refusal 4/4 versus 1/4. These results are separate from the eight-case findings below. Context settings, failed/diagnostic exclusions, per-case judgments, and resource limits are recorded in the shared report.

The [Pair B evidence review](docs/PAIR_B_RESULTS_REVIEW.md) adds checked page-based retrieval results: dense Hit@5 15/20 versus hybrid + reranker 14/20. Its score gate rejects 2/4 out-of-scope queries with 1/20 answerable false rejection. This is retrieval evidence, not QA accuracy; uncommitted-run provenance remains qualified. Pair C's figures remain submitted pending independent review.

Read [the final findings](docs/visual-findings.md) for the feasibility verdict, source evidence, and limitations. The two integrated batches at reviewed code `434023c` scored 7/8 strict final passes after built-in correction; this is a result on eight selected cases, not a production accuracy estimate. The report also audits the earlier 32-record model comparison and corrects the 7B Apple currency score.

## Project Structure (`src/` & `data/`)

For teammates and AI agents: start with [AGENTS.md](AGENTS.md) (shared context, pipeline ownership, Jira status, and rules) and [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md) (detailed module responsibilities and contribution guide).

```text
├── AGENTS.md                        # Shared team & AI-agent context, rules & pipeline scope
├── pyproject.toml                   # Project metadata, ruff & pytest config
├── run_benchmark.py                 # Root CLI shim -> src.evaluation.benchmark
├── src/
│   ├── core/                        # Shared configuration & checksum helpers
│   │   └── config.py                # Repo paths, suite definitions, OCR SHA-256
│   ├── indexing/                    # Case preparation, scan generation & Docling extraction
│   │   ├── prepare_case.py          # Render source PDF pages & evidence crops
│   │   ├── make_tilted_scan.py      # Build controlled tilted scan fixture
│   │   └── extract_docling.py       # Digital PDF extraction via Docling TableFormer
│   ├── retrieval/                   # Full-PDF retrieval, OCR fallback & citation checks
│   │   └── page_retrieval.py        # PyMuPDF/Tesseract FTS5 BM25 + Ollama text/VLM routing
│   └── evaluation/                  # Reviewed-commit runner & legacy holdout retest
│       ├── benchmark.py             # Clean-checkout suite runner writing to results/
│       └── holdout_retest.py        # Legacy page-given retest runner
├── data/
│   ├── cases/                       # 8 single-case edge-case manifests (*-case.json)
│   ├── suites/                      # Full-PDF benchmark manifests (pilot.json, regression.json)
│   └── holdout/                     # Legacy page-given holdout manifest (cases.json)
├── docs/                            # Project structure guide & agent prompts (PROJECT_STRUCTURE.md, HEM-AGENT-PROMPT.md)
├── results/                         # Benchmark run folders (run.json, runner.log, responses.jsonl)
└── tests/                           # Unit tests (pytest)
```

## Set up once

For the separate seven-PDF / 450-page / Q01-Q24 comparison, use [the shared capstone run guide](docs/CAPSTONE_RUN.md). The `capstone` suite supports top-five retrieval and explicit text/full-page image comparators. Its runtime manifest excludes expected answers and target pages. Measured results are in the shared report linked above; keep the earlier eight-case 7/8 score separate.

1. Clone this repository and install Python 3.12 and Git.
2. In a virtual environment, run `python -m pip install -r requirements-dev.txt`. Run `python -m pytest -q` to check the scripts without calling a model.
3. Use the `source-pdfs/` and `tessdata/` folders from the full-PDF retrieval pack for `data/pilot/` and from the four-PDF regression pack for `data/regression/`. Keep those folders for future runs. Each manifest in `data/suites/` lists the exact PDFs and their SHA-256 checksums.
4. For answer generation, start local Ollama on port 11434 with `qwen3:4b` for text and `qwen2.5vl:3b` for images. Retrieval-only runs use PyMuPDF and Tesseract and can run without Ollama.

## Run an approved benchmark

The reviewer shares the full commit SHA and the suite or case to run. Fetch the repo, check out that SHA, and pass it to the runner. For the current Cambodia check, run these commands in PowerShell and replace the first value with the reviewer’s SHA.

```powershell
$commit = "REVIEWED_FULL_SHA"
git fetch origin
git switch --detach $commit
python run_benchmark.py --commit $commit --suite pilot --input-dir data/pilot --case cambodia-ending-cash
```

You can also invoke the module directly via `python -m src.evaluation.benchmark ...`. Use `--suite regression --input-dir data/regression` for the four-PDF regression. Omit `--case` to run every question in the chosen suite. Add `--retrieve-only` to check page selection without asking a model. Use `--multiple-pages` only when the review calls for that retrieval variant.

The runner refuses a different SHA, local edits, or inputs with mismatched checksums. It writes a new folder under `results/` for each attempt with `run.json`, `runner.log`, and `responses.jsonl` if the runner reaches the output stage. The JSON records the suite, selected cases, input hashes, environment, and hash of the responses. Keep partial responses and logs on failures. The exit code describes whether the process completed. Review the individual records and score the answer, units, and citation using the private answer key.

## Share results for review

Use the Benchmark run issue template to agree on each run. Follow [the run workflow](docs/RUN_WORKFLOW.md) for the evidence check and PR submission. The checker also accepts run folders from the original runner at commit `289e317` when given its full SHA.

1. Open an issue for the run with the reviewed SHA, suite, and case IDs. Put any proposed runner or test changes in a separate pull request.
2. Hem runs the agreed commit (following `docs/HEM-AGENT-PROMPT.md`) and opens a results pull request linked to that issue. Put the three files from the run folder under `evidence/<run-id>/`. Include the output of `ollama --version` and the relevant rows of `ollama list` for model runs. Share evidence from the agreed benchmark corpus and check logs for personal paths or private data before posting. If you need to redact a log, disclose that in the PR and keep the original locally.
3. Tin checks the commit and evidence and scores the raw responses using the private key. If a result matters for a team report, reproduce it on a machine the reviewer controls. Commit and file hashes help catch accidental differences and identify the submitted files. They are recorded by the machine running the benchmark.

Set `main` to require an independent pull request approval if branch protection is available on the organization’s GitHub plan. Keep source PDFs, private answer keys, and local model files out of Git. GitHub Actions artifacts are an option if the team later sets up a trusted machine for these runs.

## Other PoC checks

- `python -m src.indexing.prepare_case data/cases/<case.json>` renders a page and crop. The case manifest specifies the PDF location under `data/cases/storage/`.
- `python -m src.indexing.make_tilted_scan data/cases/mdf-fy2024-tilted-scan-case.json` recreates the tilted MDF fixture from the clean scan named in the manifest.
- `python -m src.indexing.extract_docling data/cases/<case.json>` runs the digital PDF extraction check. Install `docling==2.156.0` for this optional path. Use `--artifacts-path` for a local Docling model cache.
- `python -m src.evaluation.holdout_retest --manifest data/holdout/cases.json --input-dir data/holdout --output results/holdout.jsonl` runs the legacy page-given retest. Use the holdout pack’s `source-pdfs/` and `tessdata/` folders.

The reviewed-commit runner covers `pilot`, `regression`, and `capstone`. The standalone extraction and page-given scripts can still be run directly.

## Private benchmark packs

Follow [the external run guide](docs/EXTERNAL_RUN.md) for Phase 3.5 and E0.
The external suite requires a reviewed manifest digest at run and evidence check.
`src/evaluation/external.py` validates runtime fields and matches private keys
offline. Keep private packs outside Git and never pass scoring keys to the reader.
