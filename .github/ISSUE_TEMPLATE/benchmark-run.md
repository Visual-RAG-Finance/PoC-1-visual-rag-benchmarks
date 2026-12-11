---
name: Benchmark run
about: Agree on one reproducible run and its evidence
title: "Run <suite> <case IDs>"
---

## Run request

- Full reviewed commit SHA
- Suite and exact case IDs, or explicitly all cases
- Retrieval only or answer generation
- Single page or multiple pages
- Retrieval depth (`--top-k`, default 3; capstone requires 5)
- Answer mode (`--answer-mode auto`, `text`, or `image`; image comparator uses full pages)
- Explicit image context (`--image-num-ctx`, default 8192; pass the same value to the checker)
- Python, Ollama, and required model tags
- Local input pack and directory
- Number of runs, with one as the default

## Commands

Paste the exact benchmark command and evidence check command here. Both must use the same commit, suite, case selection, and mode. Follow the [run workflow](https://github.com/Visual-RAG-Finance/PoC-1-visual-rag-benchmarks/blob/main/docs/RUN_WORKFLOW.md).

## Evidence to submit

Open a results PR linked to this issue. Put run.json, runner.log, and responses.jsonl in evidence/<run-id>/. Include the evidence check output, Ollama version, and relevant model IDs for model runs. Review shared logs for private data and disclose any redactions. Keep original files locally. The reviewer scores answers and citations using the private key.

## If blocked

Keep the original logs and partial output. Report the commit, command, failed step, exact error, relevant setup, suspected cause, and proposed next check here. Wait for reviewer approval before changing anything or rerunning. The agent may inspect existing evidence. Follow [Hem’s instructions](https://github.com/Visual-RAG-Finance/PoC-1-visual-rag-benchmarks/blob/main/docs/HEM-AGENT-PROMPT.md).
