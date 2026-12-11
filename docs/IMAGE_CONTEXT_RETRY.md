# Image comparator context retry

**Validation completed:** PR #16 contains a successful Q01 diagnostic and a separate completed full-suite image run at context 16384. The [shared-results review](CAPSTONE_SHARED_RESULTS.md) scores the full run only. These results resolve the observed Q01 execution failure; they do not establish accuracy or memory guarantees for other documents/hardware. The procedure below preserves how that retry was defined.

## Confirmed failure and limited change

The blocked image attempt in PR #14 is `evidence/20261211T071101Z-capstone-qqpraq6b/`, run at `3d344a4a4db9c6c8dfed7b0d4720029fa2f10245`. Its first request used three full-page images at 160 DPI and an Ollama context of 8192. The operator-provided server-log screenshot identifies the exact rejection: 9052 request tokens exceed the available 8192 context. The local log time was 14:11:39 at UTC+7. No model reply was produced.

The proposed retry changes only the explicit image comparator's requested context, using `--image-num-ctx 16384`. The model tag/ID, selected pages, image resolution, prompt, sampling temperature, and corpus stay the same. The default remains 8192 so historical runs can still be reproduced. Text comparison and automatic routing do not use this override. A custom value is rejected for text/auto modes or retrieval-only execution.

The wrapper forwards the value to the reader and saves it in `run.json`. Index/query records also save it; model-call records retain actual `request_options`. The checker compares those fields to the requested value. Older records missing the new fields use the original 8192 default. The checker still rejects the incomplete PR #14 attempt as a completed run.

This change is tested offline with synthetic PDFs and mocked Ollama replies. Those tests verify configuration, evidence consistency, and error handling; they do not prove a successful model request on Hem's laptop. 16384 gives this observed Q01 prompt additional context space, but it does not guarantee every question fits or establish memory requirements. Record context size when comparing latency or memory with the text run's 8192 setting.

## Code review and run request

Publish and review the code-only fix first. Pin its new full 40-character SHA in the run request. Do not pass the new flag to the old `3d344a4` code: that version does not support it. Run from a clean checkout with the same environment, seven original PDFs, and OCR data. Preserve the original failed evidence and the completed text run unchanged.

## First: one diagnostic Q01 call

Set `$reviewedCommit` to the full SHA agreed on the fix PR. Keep `qwen2.5vl:3b` model ID prefix `fb90415cde1e` and the prior Ollama/model configuration. Use resource monitoring as described in `CAPSTONE_RUN.md`.

```powershell
$reviewedCommit = "FULL_40_CHARACTER_SHA_FROM_FIX_REVIEW"
git fetch origin
git switch --detach $reviewedCommit
python -m pytest -q
python run_benchmark.py --commit $reviewedCommit --suite capstone --input-dir data/capstone --top-k 5 --multiple-pages --answer-mode image --image-num-ctx 16384 --case Q01
python -m src.evaluation.check_evidence results/Q01_DIAGNOSTIC_RUN_ID --commit $reviewedCommit --suite capstone --top-k 5 --multiple-pages --answer-mode image --image-num-ctx 16384 --case Q01
```

Run the diagnostic once. Keep all files whether it succeeds or fails. An inaccurate answer is model evidence, not permission to repeat it. If execution or evidence checking fails, stop and report the exact Ollama server error before changing settings or retrying.

## Then: one full image-suite run

If the diagnostic completed and its evidence check passed, run all Q01-Q24 once with the same reviewed code and settings:

```powershell
python run_benchmark.py --commit $reviewedCommit --suite capstone --input-dir data/capstone --top-k 5 --multiple-pages --answer-mode image --image-num-ctx 16384
python -m src.evaluation.check_evidence results/FULL_IMAGE_RUN_ID --commit $reviewedCommit --suite capstone --top-k 5 --multiple-pages --answer-mode image --image-num-ctx 16384
```

Keep the single-question diagnostic and full run in separate evidence folders. Score only the full run as the 24-question comparison. Do not pool its Q01 answer with the diagnostic. A later failure is retained as partial evidence and stops execution; do not invent results for questions not reached.

## Submission

Submit the diagnostic and any full-run attempt in a results PR separate from the code fix. Include each folder's `run.json`, `runner.log`, `responses.jsonl`, checker output, environment/model IDs, and resource samples. Link PR #14 and the fix PR. Explicitly label 8192 as the original blocked attempt and 16384 as the context retry. Keep original logs and disclose any redactions. The completed text run does not need repeating for this image-only change.
