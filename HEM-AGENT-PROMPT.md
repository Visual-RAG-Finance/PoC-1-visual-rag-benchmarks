# Prompt for Hem’s agent

Run the benchmark named in the linked issue. Use the full commit SHA, suite, and case IDs agreed there. Fetch the benchmark repo and check out that exact commit. Use the local copies of the PDFs and OCR data in the dataset folder listed in the README.

Run `run_benchmark.py` with the agreed options. Run it once unless the issue asks for repeats. Keep the first run’s files and report any error, missing model, checksum mismatch, or incomplete reply. Record suggested fixes in a separate note for review.

Open a results pull request linked to the issue, with the run’s `run.json`, `runner.log`, and `responses.jsonl` under `evidence/<run-id>/` if those files were produced. Include the Ollama version and the relevant `ollama list` rows for answer-generation runs. Leave answer scoring to Tin.
