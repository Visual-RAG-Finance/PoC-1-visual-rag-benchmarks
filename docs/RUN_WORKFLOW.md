# Run a benchmark and submit its evidence

Start with a GitHub issue created from the Benchmark run template. The issue is the source for the agreed commit, cases, input pack, command, modes, and repetitions. Setup lives in [README.md](../README.md). Failure handling lives in [HEM-AGENT-PROMPT.md](HEM-AGENT-PROMPT.md).

## Prepare

The reviewer supplies the full commit SHA and exact run options in the issue. The operator fetches the repo, checks out that commit, and uses the original input pack described in the issue. Inputs include both the PDFs and OCR data. Keep expected answers in the reviewer’s private scoring material.

## Run

Execute the issue’s benchmark command from the repository root. Preserve the generated run folder and every attempt. If an execution error occurs, report it in the issue and wait for the reviewer’s next action.

## Check the evidence

Use a checkout containing the evidence checker and fetch the reviewed commit. The evidence folder can be outside that checkout. This also supports original ZIP-era run metadata for commit 289e317. The original ZIP output alone lacks run.json and runner.log and requires a separate review.

For a single Cambodia answer-generation run, replace the two placeholders with the run folder and the full SHA from the issue.

```powershell
python -m src.evaluation.check_evidence <run-folder> --commit <reviewed-full-sha> --suite pilot --case cambodia-ending-cash
```

Match --retrieve-only and --multiple-pages to the issue if those modes were requested. Omit --case only for an agreed full-suite run.

The check compares metadata against files from the approved commit, verifies the response checksum, and requires exactly the requested cases and index documents. It reports blocked cases even when the runner exits with code zero. A model’s invalid response, wrong citation, or refusal is retained for scoring. A zero exit code from this checker means the evidence is ready for human review. Answer accuracy still needs scoring, and metadata supplied by the run machine remains a claim to verify when reproducing a result.

## Submit and review

Create a results branch after the run and open a PR linked to the issue. Copy the three evidence files under evidence/<run-id>/ and include the check output and relevant Ollama version and model IDs. If the check fails, report it before changing or retrying the run. The reviewer checks raw replies, scores answers and citations with the private key, and records the outcome on the issue or PR.

## Resume in a new session

Read AGENTS.md, this workflow, and the linked run issue. Those files and the submitted evidence should identify the approved run, its state, and the next action. If the run is blocked, the next action is reviewing the reported failure. If evidence is submitted, the next action is checking and scoring it. Use the Benchmark run template for a new run.
