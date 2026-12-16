# Story 1 — Phase 5.7: Phase 6 Readiness & Experiment Handoff

**Status:** Readiness handoff updated with Tin's confirmed decisions (Phase 5.7) — **STOPPED before Phase 6 execution**  
**Roadmap, Experiment Design, Scope Decisions & Independent Review:** Tin (`sothyvan`)  
**Execution Lead & Dataset Custodian:** Saoly (`thangsaoly`)  
**Date:** 2026-12-16  
**Code-Complete `main` SHA:** `941191b2bb4aae410718aa932b8e0bf1ddef51f4` (PR #38 merge; reviewed head `87b666c0`)  
**Pinned Phase 6 Run SHA:** Full 40-char post-5.7 merge commit on `main`, **subject to merge-time diff verification** against `941191b2bb4aae410718aa932b8e0bf1ddef51f4` confirming zero changes to code, dependencies, prompts, configuration, or other run inputs (fallback: `941191b2bb4aae410718aa932b8e0bf1ddef51f4` if any non-doc diff appears).  
**Frozen Historical E0 SHA:** `6f9836108c5da5d0377d557ae691f83956d62b50`

> **Hard Stop & Sealing Notice:** This document is for Phase 5.7 planning and readiness handoff only. **No Phase 6 diagnostic or formal experiments have been executed.** `unseen-v1` remains strictly sealed (owner-only) until after Phase 6 completion, configuration freeze, and authorized Phase 7 evaluation. Private PDFs, question text, scoring keys, and raw private evidence must never be committed to GitHub.

---

## 1. Phase 5 Verification Summary (Pre-Handoff Baseline)

All Phase 5 implementation and verification milestones are merged on `main`:

| Phase | PR | Reviewed Head | Merge SHA | CPU Tests | Key Result |
| --- | --- | --- | --- | --- | --- |
| 5.3 Feature Switches | PR #35 | `1033b445` | `dba7f5c8` | 110 targeted / 387 total | Frozen `ExperimentConfig`, independent E1–E7 switches, distinct legacy vs coordinator control (Tin post-merge sign-off). |
| 5.4 Coordinator & Adapters | PR #36 | `8e8f84db` | `d050f6c8` | 27 targeted / 414 total | Coordinator (`src/evaluation/coordinator.py`), E1–E7 adapters, legacy E0 bypass untouched. |
| 5.5 Integration & Regression | PR #37 | `7cf29c3f` | `776632bf` | 12 targeted / 426 total | E1–E7 combinations, evidence identity invariants, failure handling, synthetic Q09 crop geometry & coordinator behavior with the same selected page. |
| 5.6 Baseline Equivalence | PR #38 | `87b666c0` | `941191b2` | 6 targeted / 432 total | Private `development-v1` v1.0.0 (`reply_source=canned_synthetic_fixtures`): **24/24 cases per path** for both `text @ 8192` and `image @ 16384 / 160 DPI`, **0 deterministic mismatches**, `deterministic_parity=true`, `full_suite_complete=true`, `phase5_6_pass=true`. |

**Three-Record Separation Rule:** Every Phase 6 comparison keeps three records strictly distinct:
1. **Historical E0** (`6f983610`, Issue #26 — frozen baseline reference; never replaced or inherited).
2. **Legacy-path replay** (`--execution-path legacy` on the pinned Phase 6 run commit).
3. **Coordinator control** (`--execution-path coordinator` with E1–E7 disabled).

Phase 5.6 established deterministic pipeline equivalence using canned replies on `development-v1`; it does **not** claim live stochastic model output equality or replace historical E0 scores.

---

## 2. Confirmed Decisions (Tin — 2026-12-16) & Pinned Run Commit

1. **Pinned Phase 6 Run Commit:** Pin the full 40-character post-5.7 merge SHA on `main` **after** running:
   ```sh
   git diff --name-status 941191b2bb4aae410718aa932b8e0bf1ddef51f4..<POST_5_7_MERGE_SHA>
   ```
   and verifying that **no code, dependencies, prompts, configuration, or other run inputs changed** (docs-only diff: `docs/PHASE6_READINESS_HANDOFF.md` and `AGENTS.md`). If any non-doc file changed, fall back to `941191b2bb4aae410718aa932b8e0bf1ddef51f4` and report the diff to Tin.
2. **Measured Run Host (Single-Host Execution):** Use **Hem's RTX 4060 8 GB host with Ollama `0.40.22`** for all measured Phase 6 formal runs (ensures clean latency and VRAM comparability across all arms). Hosts running other Ollama versions (e.g., `0.20.2`) must not produce formal Phase 6 runs.
3. **E6 Verifier Contract:** Keep the current `src/retrieval/claim_verifier.py` contract unchanged and record missing per-claim coverage explicitly (`claim_level_coverage="unavailable"` / `"unavailable_partial_unsupported_only"`, `claim_counts=None`).
4. **E3 / D4 Two-Step Plan:**
   - Run **D4** on **one digital PDF** as a diagnostic smoke test (`--run-kind diagnostic`, stored under `results/diagnostic/`). Keep smoke-test results strictly out of formal comparisons.
   - Once D4 passes, build and verify the **full native Docling cache** against the `development-v1` manifest before running the formal `e3-docling-text` arm.
   - Log **cache build time**, **indexed pages**, and **unusable scanned pages** separately.

---

## 3. Input Pack, Sealing & Fixed Settings

| Item | Locked Value |
| --- | --- |
| **Clean Checkout Rule** | Operators must pass `--commit <40-char SHA>` matching `git rev-parse HEAD` on a clean working tree (`git status --porcelain` empty). |
| **Runtime Dataset** | `development-v1` v1.0.0 (6 PDFs, 274 total pages / 272 non-blank indexed, 24 questions `Q01`–`Q24`: 20 answerable + 4 out-of-scope, kept separate in offline scoring). |
| **Reviewed Manifest Digest** | `651704416f5b2d07948d1f523c8ed774e00285fbc8ea8767ab0009de1f2a38dd` (`--manifest-sha256`). |
| **Pinned OCR Model (`eng.traineddata`)** | SHA-256 `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`. |
| **Scoring Keys** | Offline only (held by Tin / private evaluation folder); never passed to runtime or committed to Git. |
| **`unseen-v1` Status** | **SEALED (owner-only).** Zero access or runs permitted in Phase 6. |

### Locked Model & Pipeline Settings
- **Execution Environment:** 100% local execution on Hem's RTX 4060 8 GB host; Ollama `0.40.22`; no cloud APIs; no LangChain/LlamaIndex.
- **Retrieval & Selection:** `top-k = 5` ordered page ranks saved per query (`<source>::p<page>`); first **3** ranked pages selected with request-local citation IDs `E1..E3` (preserved immutably across all stages).
- **Text Reader / E2 Proposal / E6 Verifier Model:** `qwen3:4b` (digest prefix `359d7dd4bcda`), `num_ctx = 8192`, `temperature = 0`, `keep_alive = 0`.
- **Vision Reader Model:** `qwen2.5vl:3b` (digest prefix `fb90415cde1e`), `num_ctx = 16384`, full-page/crop render `160 DPI`, `temperature = 0`, `keep_alive = 0`.
- **E7 Embedding Model:** `bge-m3:latest` (digest prefix `790764642607`), 1024-d normalized vectors, unloaded (`keep_alive = 0`) before any Qwen reader/verifier call; hybrid fusion via RRF (`k = 60`, no reranker).
- **E3 Extraction (Option A — Tin Confirmed):** Native `docling 2.156.0`, CPU `TableFormerMode.ACCURATE`, `do_ocr = False`, cached once per configuration (`results/_cache/e3_docling`). Scanned pages producing no usable text (`<!-- image -->` / empty) are recorded as `usable_text=False` / `docling_no_ocr_unusable_scanned_page` (no silent fallback to PyMuPDF; no Docling+OCR hybrid arm in Phase 6).
- **E2 Arithmetic Policy:** Fixed 5-operation allowlist, exact quoted-span/offset grounding in hashed page text (abstaining on image-only/ungrounded operands), `Decimal` arithmetic (`ROUND_HALF_UP`, 2 decimal places), preserving the original reader answer separately.
- **E1/E6 Observation Policy:** Answer-preserving only (never rewrite, suppress, or replace reader or E2 answers). Keep existing `src/retrieval/claim_verifier.py` contract and explicitly record missing per-claim coverage (`claim_level_coverage="unavailable"` / `"unavailable_partial_unsupported_only"`, `claim_counts=None`).

---

## 4. Planned Execution Order (Diagnostic Gate -> Formal Arms)

No formal arm runs until its prerequisite diagnostic check passes and is reviewed. Diagnostic outputs (`results/diagnostic/`) are **never** pooled into formal totals or promoted to formal evidence.

### Step 0 — Host Preparation & Merge-Diff Pinning (Pre-Execution)
1. Merge Phase 5.7 PR to `main`; verify `git diff --name-status 941191b2bb4aae410718aa932b8e0bf1ddef51f4..<POST_5_7_MERGE_SHA>` is docs-only and lock the pinned 40-char SHA.
2. On Hem's RTX 4060 8 GB / Ollama `0.40.22` host: verify `qwen3:4b` (`359d7dd4bcda`), `qwen2.5vl:3b` (`fb90415cde1e`), pull/verify `bge-m3:latest` (`790764642607`), and install/verify `docling 2.156.0` + local `--artifacts-path`.

### Step 1 — Remaining Readiness Checks (Diagnostic Only, `--run-kind diagnostic`)

| Order | Check | Owner | Target / Scope | Gate Requirement |
| --- | --- | --- | --- | --- |
| **1a** | **D1 — Live E6 Inference** | Hem (support: Pissoth) | `qwen3:4b` E6 verifier on `--case Q01` (`development-v1`) | Live structured JSON parses cleanly; `claim_level_coverage` recorded explicitly; no transport/schema errors; latency logged. |
| **1b** | **D2 — Live Combined E6+E7** | Hem (support: Pissoth) | `bge-m3` -> `keep_alive=0` unload -> `qwen3:4b` reader + E6 verifier on merged coordinator (`--case Q01`) | Ordered RRF (`k=60`) ranks + clean unload + live E6 observation succeed end-to-end. |
| **1c** | **D3 — Peak VRAM / RAM Telemetry** | Hem (support: Pissoth) | Captured during D2 (`bge-m3` -> unload -> `qwen3:4b`) | Peak GPU VRAM (<= 8 GB RTX 4060) and host RAM recorded; confirm no OOM or silent CPU spill. |
| **1d** | **D4 — E3 One-PDF Digital Smoke Test** | Hem (support: Chhunhour) | Separate temporary one-PDF runtime manifest (`<D4_MANIFEST>`) with its own verified digest (`<D4_MANIFEST_SHA256>`), `--run-kind diagnostic` | Approved 6-PDF `development-v1` manifest unchanged; cold run writes cache (`cache_misses == N`, `cache_hits == 0`), second warm run reads cache (`cache_hits == N`, `cache_misses == 0`); **smoke-test results excluded from formal comparison**. |
| **1e** | **E3 Full Cache Build & Verification** | Hem (support: Chhunhour) | Unchanged approved 6-PDF `development-v1` manifest (`65170441...`, 274 pages) after D4 passes (`--run-kind diagnostic --case Q01`) | Populate & verify all 6 cache files in `results/_cache/e3_docling/` (`cache_hits + cache_misses == 274`); **log cache build time, indexed pages, and unusable scanned pages separately**. |

#### D4 Executable One-PDF Docling Smoke-Test Procedure (Diagnostic Only)

Because `extract_pages_docling` indexes every document listed in the supplied manifest, **do not modify** the approved 6-PDF `<DEV_DIR>/manifest.json` (`65170441...`). Instead:

1. **Create a temporary one-PDF runtime manifest** outside the Git repo (e.g., `<TMP_DIR>/d4_one_pdf_manifest.json`) conforming to `src/evaluation/external.py` (`load_external`): exact top-level keys `expected_total_pages` (integer page count `N` of that single digital PDF), `documents` (1-element list copied from one digital PDF entry of `<DEV_DIR>/manifest.json`, keeping its relative `pdfs/<filename>.pdf` path and `sha256`), and `questions` (1-element list with one `{"id", "question"}` entry).
2. **Compute its verified SHA-256 digest** (`<D4_MANIFEST_SHA256>`):
   ```sh
   python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('<D4_MANIFEST>').read_bytes()).hexdigest())"
   ```
3. **Run 1 (cold cache write)** — executes Stage 0 preflight, extracts all `N` pages of the single digital PDF into `results/_cache/e3_docling/`, and writes diagnostic evidence under `results/diagnostic/`:
   ```sh
   python -m src.evaluation.coordinator \
     --commit <SHA> \
     --suite external \
     --manifest <D4_MANIFEST> \
     --manifest-sha256 <D4_MANIFEST_SHA256> \
     --input-dir <DEV_DIR> \
     --run-kind diagnostic \
     --execution-path coordinator \
     --reader text \
     --e3 native_docling \
     --artifacts-path <DOCLING_ARTIFACTS>
   ```
   - **Confirm cache write:** Verify a new per-document cache file `results/_cache/e3_docling/<doc_id>-<hash16>.json` exists and the first line (`"type": "index"`) of `<run_dir>/responses.jsonl` records `extraction.cache_misses == N` and `extraction.cache_hits == 0`.
4. **Run 2 (warm cache read)** — re-run the **exact same command** above:
   - **Confirm cache read:** Verify the new `<run_dir>/responses.jsonl` `"type": "index"` record shows `extraction.cache_hits == N`, `extraction.cache_misses == 0`, and a sharp drop in `extraction_seconds` (no re-extraction).
5. **Preserve Step 1e (Full-Cache Build & Verification):** Once Run 1 and Run 2 pass, run one diagnostic pass against the **unchanged approved 6-PDF `development-v1` manifest** (`<DEV_DIR>/manifest.json`, SHA-256 `651704416f5b2d07948d1f523c8ed774e00285fbc8ea8767ab0009de1f2a38dd`) with `--case Q01 --run-kind diagnostic --execution-path coordinator --reader text --e3 native_docling --artifacts-path <DOCLING_ARTIFACTS>` to build and verify all 6 cache files (`cache_hits + cache_misses == 274`). Log **cache build time**, **indexed pages**, and **unusable scanned pages** separately from formal QA results. Keep all D4 and Step 1e diagnostic outputs out of formal comparisons.

### Step 2 — Formal Phase 6 Runs (`--run-kind formal --observer-failure-policy stop`, Hem's RTX 4060 8 GB)

Replace `<SHA>`, `<DEV_DIR>`, and `<DOCLING_ARTIFACTS>` with the pinned 40-char commit SHA, local private `development-v1` path, and local Docling artifacts path.

Base external arguments for all `development-v1` runs:
`python -m src.evaluation.coordinator --commit <SHA> --suite external --manifest <DEV_DIR>/manifest.json --manifest-sha256 651704416f5b2d07948d1f523c8ed774e00285fbc8ea8767ab0009de1f2a38dd --input-dir <DEV_DIR>`

| Order | Group | Run ID Label | Command Flags (appended to base external args) | Notes |
| --- | --- | --- | --- | --- |
| **2.1** | **A — Controls** | `ctrl-text` | `--execution-path coordinator --reader text` | Coordinator all-off text control (`8192`). |
| **2.2** | **A — Controls** | `ctrl-image` | `--execution-path coordinator --reader image` | Coordinator all-off full-page image control (`16384`, `160 DPI`). |
| **2.3** | **B — Reading / Routing** | `e5-fullpage` | `--execution-path coordinator --reader auto --e5 selective_text_first --e4 full_page` | Extraction (`baseline`) & retrieval (`bm25`) fixed. |
| **2.4** | **B — Reading / Routing** | `e5-crop` | `--execution-path coordinator --reader auto --e5 selective_text_first --e4 crop_replacement` | Extraction & retrieval fixed. |
| **2.5** | **B — Reading / Routing** | `e4-forced-image` | `--execution-path coordinator --reader image --e4 crop_replacement` | E4 independent of E5. |
| **2.6** | **C — Finance (E1/E2)** | `e1-text` | `--execution-path coordinator --reader text --e1 observe` | Extraction & retrieval fixed. |
| **2.7** | **C — Finance (E1/E2)** | `e2-text` | `--execution-path coordinator --reader text --e2 automatic` | Extraction & retrieval fixed. |
| **2.8** | **C — Finance (E1/E2)** | `e1-e2-text` | `--execution-path coordinator --reader text --e1 observe --e2 automatic` | Combined E1 + E2 on text control. |
| **2.9** | **D — Retrieval / Verify (E6/E7)** | `e6-text` | `--execution-path coordinator --reader text --e6 observe` | Gated on D1. Missing per-claim coverage recorded explicitly. |
| **2.10** | **D — Retrieval / Verify (E6/E7)** | `e7-dense-text` | `--execution-path coordinator --reader text --e7 dense_bge_m3` | Gated on D2–D3. Extraction fixed. |
| **2.11** | **D — Retrieval / Verify (E6/E7)** | `e7-hybrid-text` | `--execution-path coordinator --reader text --e7 hybrid_rrf` | Gated on D2–D3. RRF `k=60`, no reranker. |
| **2.12** | **D — Retrieval / Verify (E6/E7)** | `e6-e7-hybrid-text` | `--execution-path coordinator --reader text --e6 observe --e7 hybrid_rrf` | Gated on D1–D3. |
| **2.13** | **E — Extraction (E3)** | `e3-docling-text` | `--execution-path coordinator --reader text --e3 native_docling --artifacts-path <DOCLING_ARTIFACTS>` | Gated on D4 + verified full cache (Step 1e; reads 274/274 cached pages). Extraction-plus-downstream arm; never labelled reading-only. |

### Step 2b — Separate Regression Check (`capstone-q09-reg`, Standalone Command)

Run this **standalone** command against the original 7-PDF `capstone` input directory (`<CAPSTONE_DIR>`). Do **not** append it to the `development-v1` external command (the CLI rejects `--manifest` / `--manifest-sha256` for `--suite capstone`). Keep its evidence directory (`results/formal/<timestamp>-coord-formal-capstone-*/`) strictly separate from `development-v1` scores.

```sh
python -m src.evaluation.coordinator \
  --commit <SHA> \
  --suite capstone \
  --input-dir <CAPSTONE_DIR> \
  --case Q09 \
  --execution-path coordinator \
  --reader image \
  --e4 crop_replacement
```

---

## 5. Roles, Owners & Evidence Locations

| Role | Owner | Responsibilities |
| --- | --- | --- |
| **Independent Reviewer & Scorer** | Tin (`sothyvan`) | Verifies post-5.7 pinned SHA, reviews D1–D4 & full E3 cache build logs, performs offline human QA/citation/E1/E2/E6 scoring against private scoring keys. |
| **Execution Lead & Dataset Custodian** | Saoly (`thangsaoly`) | Coordinates execution order, tracks run IDs and provenance metadata, verifies `development-v1` integrity, maintains `unseen-v1` owner-only seal. |
| **Measured-Run Operator (Single Host)** | Hem (`Zhenxi33`) | Operates RTX 4060 8 GB / Ollama `0.40.22` host for Diagnostic Pre-Checks D1–D4, full E3 cache build, and all measured Formal Groups A–E + `capstone` Q09 regression. |
| **E6 / E7 Technical Support** | Pissoth (`PSoth911`) | Supports Hem on `bge-m3:latest` setup, D1–D3 verification, and VRAM/unload diagnostics. |
| **E3 Technical Support** | Chhunhour (`Ryuo-chhi`) | Supports Hem on `docling 2.156.0` artifacts setup, D4 one-PDF smoke test, and full E3 cache verification. |

### Evidence Storage & Delivery Rules
- **Formal outputs:** Local gitignored `results/formal/<run-id>/` (`run.json`, `responses.jsonl`, `runner.log`).
- **Diagnostic outputs (D1–D4):** Local gitignored `results/diagnostic/<run-id>/` (strictly separated; rejected by formal aggregation).
- **E3 Cache:** Local gitignored `results/_cache/e3_docling` (verified against `development-v1` manifest; build time, indexed pages, and unusable scanned pages logged separately).
- **Private delivery:** Transfer private `development-v1` run folders directly to Tin via the private team evaluation channel (named recipients only). **Never commit raw `development-v1` responses, prompts, PDF text, or scoring files to GitHub.**
- **Public GitHub updates:** Post sanitized aggregate provenance metadata only (pinned SHA, `configuration_sha256`, model digests, Ollama version, completion counts, timings, and non-identifying status summaries).

---

## 6. Strict Stop Conditions

An operator must **immediately stop** and report to Saoly and Tin (preserving all partial evidence untouched) if any of the following occurs:

1. **Stage 0 Preflight Failure:** Dirty git tree, commit SHA mismatch, manifest/PDF/OCR SHA-256 mismatch, missing model digest or Ollama version mismatch (not `0.40.22`), or missing Docling artifacts.
2. **Reader or E2 Execution Error:** Any query produces `execution_status == "blocked"` (timeout, OOM, transport error, malformed execution envelope). **Never** lower `num_ctx`, swap models, or retry silently.
3. **Formal Observer Execution Failure:** Any E1 or E6 run in `--run-kind formal` produces `verification_status == "blocked"`. (Do not retroactively relabel a partial formal run as `diagnostic`.)
4. **Silent Fallback / Scope Drift:** Any sign of E3 falling back to PyMuPDF, E4 running on forced text, or `unseen-v1` being referenced.
5. **Retry Protocol:** Any rerun after resolving a blocker must use a **new run ID**, record the reason, and retain the original failed/partial attempt separately.
