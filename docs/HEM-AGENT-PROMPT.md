# Prompt for Hem’s agent

Run the benchmark named in the linked issue. Use the full commit SHA, suite, and case IDs agreed there. Fetch the benchmark repo and check out that exact commit. Use the local copies of the PDFs and OCR data in the dataset folder listed in the README.

Run `run_benchmark.py` with the agreed options. Run it once unless the issue asks for repeats.

## If you hit an error

Stop and report the error in the linked GitHub issue. Keep the original logs and partial output. Wait for Tin or a reviewer named in the issue to approve the next action before changing scripts, PDFs, OCR data, models, dependencies, settings, or run options, or retrying the run. You can inspect existing files and logs without changing them.

Include the following in your report:

- The commit SHA, suite and case IDs, exact command, and the step that failed.
- What you expected, what happened, and the exact error or relevant log excerpt. Attach the available `run.json` and `runner.log`. Remove secrets and private details from the shared copy and keep the original locally.
- Relevant details about your setup, such as Python and Ollama versions or the model tag.
- What you suspect caused it, the evidence for that guess, and what you would check or change if approved.

A completed case with a wrong or incomplete model answer is a benchmark result. Save the original reply for scoring. Apply the stop rule if an error prevents the run or the case from producing evidence.

## Submit the results

Follow [RUN_WORKFLOW.md](RUN_WORKFLOW.md) to check the evidence before submitting it. Use `python -m src.evaluation.check_evidence` with the full commit SHA, suite, case selection, and modes agreed in the issue. Include the check output in the PR. If it fails, report the failure in the issue and wait for review. A model's wrong answer remains available for scoring.

Open a results pull request linked to the issue, with the run’s `run.json`, `runner.log`, and `responses.jsonl` under `evidence/<run-id>/` if those files were produced. Include the Ollama version and the relevant `ollama list` rows for answer-generation runs. Leave answer scoring to Tin.
