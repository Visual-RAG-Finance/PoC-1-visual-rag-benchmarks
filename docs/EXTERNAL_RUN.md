# External development benchmark (E0)

Use this for private runtime packs without adding a suite to Git. The original
pilot, regression and capstone commands are unchanged. Do not use the unseen
pack until the Phase 7 freeze. Never put PDFs, manifests, keys or outputs in a PR.

## Setup

Use the README environment. Work from a clean checkout of the **reviewed code commit**
containing this change. Obtain the signed-off development runtime pack privately.
The Drive pack contains no OCR language file. In a local working copy, place the
existing approved English OCR file at tessdata/eng.traineddata alongside pdfs/.
The runner checks its SHA-256 against OCR_SHA256 in src/core/config.py.
Keep the scoring key separately with reviewers only. Use restricted sharing.

## Development v1.0.0

In PowerShell replace the paths and commit with the reviewed values. Use the
manifest digest approved independently in issue #22. Do not compute a replacement
from an untrusted copy. The digest binds the exact bytes, including newlines.

~~~powershell
$commit = '<reviewed 40-character SHA>'
$root = 'D:\datasets\development-v1-runtime'
$manifest = Join-Path $root 'manifest.json'
$digest = '651704416f5b2d07948d1f523c8ed774e00285fbc8ea8767ab0009de1f2a38dd'
$common = @('--commit',$commit,'--suite','external','--manifest',$manifest,'--manifest-sha256',$digest,'--top-k','5','--multiple-pages')
$mode = @('--retrieve-only')
python run_benchmark.py @common --input-dir $root @mode
# Replace this with the printed run folder for each successful run.
$run = 'results\<run-folder>'
python -m src.evaluation.check_evidence $run @common @mode
~~~

Stop on failure and preserve the log. For approved E0 text QA repeat the run
and checker with `$mode = @('--answer-mode','text')`. For the separate image
comparator use `$mode = @('--answer-mode','image','--image-num-ctx','16384')`.
Use the same top five and first three pages. Record each folder separately.

## Offline reviewer only

After the evidence check passes, score a complete run in a new private folder.
For a retrieval-only run append --retrieve-only to this command.

~~~powershell
python -m src.evaluation.capstone_score --responses "$run\responses.jsonl" --manifest $manifest --questions 'D:\private\development-scoring.json' --output-dir 'D:\private\review-unique-run-id'
~~~

The scorer checks the manifest digest from the index, question IDs and exact
text, document IDs, page totals and reference ranges. It cannot verify factual
answers or human approval. Score 20 answerable cases and 4 refusals separately.
Do not infer improvement by comparing a development result to the old capstone
45% text result. Keep data and model versions fixed for each paired comparison.
