# Visual RAG benchmarks

Standalone tests for the English financial PDF proof of concept. The full-PDF runner retrieves candidate pages, chooses the text or vision route, and records citations and raw model replies for review.

## Set up once

1. Clone this repository and install Python 3.12 and Git.
2. In a virtual environment, run `python -m pip install -r requirements-dev.txt`. Run `python -m pytest -q` to check the scripts without calling a model.
3. Use the `source-pdfs/` and `tessdata/` folders from the full-PDF retrieval pack for `data/pilot/` and from the four-PDF regression pack for `data/regression/`. Keep those folders for future runs. Each manifest in `poc-visual/holdout/page_retrieval/` lists the exact PDFs and their SHA-256 checksums.
4. For answer generation, start local Ollama on port 11434 with `qwen3:4b` for text and `qwen2.5vl:3b` for images. Retrieval-only runs use PyMuPDF and Tesseract and can run without Ollama.

## Run an approved benchmark

The reviewer shares the full commit SHA and the suite or case to run. Fetch the repo, check out that SHA, and pass it to the runner. For the current Cambodia check, run these commands in PowerShell and replace the first value with the reviewer’s SHA.

```powershell
$commit = "REVIEWED_FULL_SHA"
git fetch origin
git switch --detach $commit
python run_benchmark.py --commit $commit --suite pilot --input-dir data/pilot --case cambodia-ending-cash
```

Use `--suite regression --input-dir data/regression` for the four-PDF regression. Omit `--case` to run every question in the chosen suite. Add `--retrieve-only` to check page selection without asking a model. Use `--multiple-pages` only when the review calls for that retrieval variant.

The runner refuses a different SHA, local edits, or inputs with mismatched checksums. It writes a new folder under `runs/` for each attempt with `run.json`, `runner.log`, and `responses.jsonl` if the runner reaches the output stage. The JSON records the suite, selected cases, input hashes, environment, and hash of the responses. Keep partial responses and logs on failures. The exit code describes whether the process completed. Review the individual records and score the answer, units, and citation using the private answer key.

## Share results for review

1. Open an issue for the run with the reviewed SHA, suite, and case IDs. Put any proposed runner or test changes in a separate pull request.
2. Hem runs the agreed commit and opens a results pull request linked to that issue. Put the three files from the run folder under `evidence/<run-id>/`. Include the output of `ollama --version` and the relevant rows of `ollama list` for model runs. Share evidence from the agreed benchmark corpus and check logs for personal paths or private data before posting. If you need to redact a log, disclose that in the PR and keep the original locally.
3. Tin checks the commit and evidence and scores the raw responses using the private key. If a result matters for a team report, reproduce it on a machine the reviewer controls. Commit and file hashes help catch accidental differences and identify the submitted files. They are recorded by the machine running the benchmark.

Set `main` to require an independent pull request approval if branch protection is available on the organization’s GitHub plan. Keep source PDFs, private answer keys, and local model files out of Git. GitHub Actions artifacts are an option if the team later sets up a trusted machine for these runs.

## Other PoC checks

- `python poc-visual/prepare_case.py <case.json>` renders a page and crop. The case manifest specifies the PDF location under `poc-visual/storage/`.
- `python poc-visual/make_tilted_scan.py poc-visual/mdf-fy2024-tilted-scan-case.json` recreates the tilted MDF fixture from the clean scan named in the manifest.
- `python poc-visual/extract_docling.py <case.json>` runs the digital PDF extraction check. Install `docling==2.156.0` for this optional path. Use `--artifacts-path` for a local Docling model cache.
- `python poc-visual/holdout/retest_two_cases.py --manifest poc-visual/holdout/cases.json --input-dir data/holdout --output runs/holdout.jsonl` runs the legacy page-given retest. Use the holdout pack’s `source-pdfs/` and `tessdata/` folders.

The reviewed-commit runner covers the two full-PDF suites. The standalone extraction and page-given scripts can still be run directly.
