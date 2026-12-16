# Story 1 — Phase 5.7: Phase 6 Readiness & Experiment Handoff

**Status:** Readiness handoff prepared (Phase 5.7) — **STOPPED before Phase 6 formal experiments**  
**Roadmap, Experiment Design, Scope Decisions & Independent Review:** Tin (`sothyvan`)  
**Execution Lead & Dataset Custodian:** Saoly (`thangsaoly`)  
**Date:** 2026-12-16  
**Code-Complete `main` SHA:** `941191b2bb4aae410718aa932b8e0bf1ddef51f4` (PR #38 merge; reviewed head `87b666c0`)  
**Frozen Historical E0 SHA:** `6f9836108c5da5d0377d557ae691f83956d62b50`

> **Hard Stop & Sealing Notice:** This document completes Phase 5.7 only. **No Phase 6 formal experiments have been executed.** `unseen-v1` remains strictly sealed (owner-only) until after Phase 6 completion, configuration freeze, and authorized Phase 7 evaluation. Private PDFs, question text, scoring keys, and raw private evidence must never be committed to GitHub.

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
2. **Legacy-path replay** (`--execution-path legacy` on the Phase 6 run commit).
3. **Coordinator control** (`--execution-path coordinator` with E1–E7 disabled).

Phase 5.6 established deterministic pipeline equivalence using canned replies on `development-v1`; it does **not** claim live stochastic model output equality or replace historical E0 scores.

---

## 2. Proposed Phase 6 Run Commit & Input Pack

| Item | Value |
| --- | --- |
| **Proposed Run Commit** | `941191b2bb4aae410718aa932b8e0bf1ddef51f4` (code-complete `main`), **or** the Phase 5.7 docs-only merge commit if Tin prefers pinning after this handoff PR merges (zero code changes in Phase 5.7). |
| **Clean Checkout Rule** | Operators must pass `--commit <40-char SHA>` matching `git rev-parse HEAD` on a clean working tree (`git status --porcelain` empty). |
| **Runtime Dataset** | `development-v1` v1.0.0 (6 PDFs, 274 total pages / 272 non-blank indexed, 24 questions `Q01`–`Q24`: 20 answerable + 4 out-of-scope, kept separate in offline scoring). |
| **Reviewed Manifest Digest** | `651704416f5b2d07948d1f523c8ed774e00285fbc8ea8767ab0009de1f2a38dd` (`--manifest-sha256`). |
| **Pinned OCR Model (`eng.traineddata`)** | SHA-256 `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`. |
| **Scoring Keys** | Offline only (held by Tin / private evaluation folder); never passed to runtime or committed to Git. |
| **`unseen-v1` Status** | **SEALED (owner-only).** Zero access or runs permitted in Phase 6. |

---

## 3. Fixed Experimental Settings (Locked Across All Phase 6 Arms)

All Phase 6 formal runs must preserve these fixed settings unless explicitly varied by a single ablation switch:

- **Execution Environment:** 100% local execution; no cloud APIs; no LangChain/LlamaIndex.
- **Ollama Version:** `0.40.22` (matches E0 baseline; hosts running other versions such as `0.20.2` must not produce formal Phase 6 runs).
- **Retrieval & Selection:** `top-k = 5` ordered page ranks saved per query (`<source>::p<page>`); first **3** ranked pages selected with request-local citation IDs `E1..E3` (preserved immutably across all stages).
- **Text Reader / E2 Proposal / E6 Verifier Model:** `qwen3:4b` (digest prefix `359d7dd4bcda`), `num_ctx = 8192`, `temperature = 0`, `keep_alive = 0`.
- **Vision Reader Model:** `qwen2.5vl:3b` (digest prefix `fb90415cde1e`), `num_ctx = 16384`, full-page/crop render `160 DPI`, `temperature = 0`, `keep_alive = 0`.
- **E7 Embedding Model:** `bge-m3:latest` (digest prefix `790764642607`), 1024-d normalized vectors, unloaded (`keep_alive = 0`) before any Qwen reader/verifier call; hybrid fusion via RRF (`k = 60`, no reranker).
- **E3 Extraction (Option A — Tin Confirmed):** Native `docling 2.156.0`, CPU `TableFormerMode.ACCURATE`, `do_ocr = False`, cached once per configuration (`results/_cache/e3_docling`). Scanned pages producing no usable text (`<!-- image -->` / empty) are recorded as `usable_text=False` / `docling_no_ocr_unusable_scanned_page` (no silent fallback to PyMuPDF; no Docling+OCR hybrid arm in Phase 6).
- **E2 Arithmetic Policy:** Fixed 5-operation allowlist, exact quoted-span/offset grounding in hashed page text (abstaining on image-only/ungrounded operands), `Decimal` arithmetic (`ROUND_HALF_UP`, 2 decimal places), preserving the original reader answer separately.
- **E1/E6 Observation Policy:** Answer-preserving only (never rewrite, suppress, or replace reader or E2 answers). Default E6 verifier (`src/retrieval/claim_verifier.py`) records `claim_level_coverage="unavailable"` / `"unavailable_partial_unsupported_only"` with `claim_counts=None` unless Tin approves a verifier schema change.

---

## 4. Phase 6 Configurations & Approved Coordinator Commands

Replace `<SHA>`, `<DEV_DIR>`, and `<DOCLING_ARTIFACTS>` with the pinned 40-char commit SHA, local private `development-v1` path, and local Docling artifacts path. All formal runs default to `--run-kind formal --observer-failure-policy stop`.

### Group A — Coordinator Controls (All Improvements Off)

| Run ID Label | Purpose | Command |
| --- | --- | --- |
| `ctrl-text` | Coordinator all-off text control | `python -m src.evaluation.coordinator --commit <SHA> --suite external --manifest <DEV_DIR>/manifest.json --manifest-sha256 651704416f5b2d07948d1f523c8ed774e00285fbc8ea8767ab0009de1f2a38dd --input-dir <DEV_DIR> --execution-path coordinator --reader text` |
| `ctrl-image` | Coordinator all-off full-page image control (`16384` ctx, `160 DPI`) | `... --execution-path coordinator --reader image` |

### Group B — Reading & Routing Ablations (E4 / E5)

*Hold extraction (`baseline`) and retrieval (`bm25`) fixed.*

| Run ID Label | Controls | Command Flags (appended to base external args) |
| --- | --- | --- |
| `e5-fullpage` | Selective text-first routing, full-page vision | `--execution-path coordinator --reader auto --e5 selective_text_first --e4 full_page` |
| `e5-crop` | Selective text-first routing + E4 crop replacement | `--execution-path coordinator --reader auto --e5 selective_text_first --e4 crop_replacement` |
| `e4-forced-image` | Forced image reader + E4 crop replacement (independent of E5) | `--execution-path coordinator --reader image --e4 crop_replacement` |
| `capstone-q09-reg` | **Separate regression check only** (original 7-PDF `capstone` suite, Q09; **never pooled** into `development-v1` scores) | `--suite capstone --input-dir <CAPSTONE_DIR> --case Q09 --execution-path coordinator --reader image --e4 crop_replacement` |

### Group C — Finance Grounding & Verification Ablations (E1 / E2)

*Hold extraction (`baseline`) and retrieval (`bm25`) fixed.*

| Run ID Label | Controls | Command Flags (appended to base external args) |
| --- | --- | --- |
| `e1-text` | E1 finance observer on text control | `--execution-path coordinator --reader text --e1 observe` |
| `e2-text` | E2 automatic calculator on text control | `--execution-path coordinator --reader text --e2 automatic` |
| `e1-e2-text` | Combined E1 + E2 on text control | `--execution-path coordinator --reader text --e1 observe --e2 automatic` |

### Group D — Retrieval & Claim-Support Ablations (E6 / E7)

*Hold extraction (`baseline`) fixed. Requires Diagnostic Pre-Checks D1–D3 below to pass first.*

| Run ID Label | Controls | Command Flags (appended to base external args) |
| --- | --- | --- |
| `e6-text` | E6 local LLM claim-support observer on text control | `--execution-path coordinator --reader text --e6 observe` |
| `e7-dense-text` | E7 dense `bge-m3` retrieval on text reader | `--execution-path coordinator --reader text --e7 dense_bge_m3` |
| `e7-hybrid-text` | E7 hybrid RRF (`k=60`, no reranker) on text reader | `--execution-path coordinator --reader text --e7 hybrid_rrf` |
| `e6-e7-hybrid-text` | Combined E6 + E7 hybrid on text reader | `--execution-path coordinator --reader text --e6 observe --e7 hybrid_rrf` |

### Group E — Extraction Ablation (E3 Option A)

*Reruns unchanged BM25 retriever over cached native Docling extraction (`do_ocr=False`). Labelled as an extraction-plus-downstream arm, never reading-only.*

| Run ID Label | Controls | Command Flags (appended to base external args) |
| --- | --- | --- |
| `e3-docling-text` | E3 native Docling (`do_ocr=False`, cached once) + BM25 + text reader | `--execution-path coordinator --reader text --e3 native_docling --artifacts-path <DOCLING_ARTIFACTS>` |

---

## 5. Carried-Forward Pending Pre-Checks (Diagnostic Only — Before Affected Formal Runs)

Per Issue #32 (`READY WITH LIMITATIONS`), Issue #31 (`READY WITH LIMITATIONS`), and Phase 5.6, the following **diagnostic** checks (`--run-kind diagnostic`, stored under `results/diagnostic/`) must complete and be reviewed before launching the affected formal Phase 6 arms. Diagnostic outputs are **never** pooled into formal totals or promoted to formal evidence.

| Pre-Check | Required Before | What Must Be Verified |
| --- | --- | --- |
| **D1 — Live E6 Inference** | `e6-text`, `e6-e7-hybrid-text` | Live `qwen3:4b` E6 claim-verifier call succeeds on the pinned Ollama `0.40.22` host; structured JSON response parses cleanly without transport/schema errors; wall-time recorded. |
| **D2 — Live Combined E6+E7 on Merged Coordinator** | `e7-dense-text`, `e7-hybrid-text`, `e6-e7-hybrid-text` | Live `bge-m3:latest` (`790764642607`) indexing + `keep_alive=0` unload followed by live `qwen3:4b` reader + E6 verifier on the merged coordinator (`941191b2` or post-5.7 SHA) on a small diagnostic subset (`--case Q01`). |
| **D3 — Peak Memory / VRAM Telemetry** | Group D formal runs | Record peak GPU VRAM and host RAM during `bge-m3` -> unload -> `qwen3:4b` transition (currently unmeasured; confirm no OOM or silent CPU spill). |
| **D4 — E3 Docling Artifacts & Latency Check** | `e3-docling-text` | Confirm `docling 2.156.0` + local `--artifacts-path` passes Stage 0 preflight on the E3 operator host and cache writes cleanly to `results/_cache/e3_docling` (expected ~46.23s/page CPU mean; ~3.5 hours for 274 pages). |

---

## 6. Roles, Operators, Reviewer & Evidence Locations

| Role | Owner | Responsibilities |
| --- | --- | --- |
| **Independent Reviewer & Scorer** | Tin (`sothyvan`) | Approves Phase 6 run commit, decisions, and pre-check results; performs offline human QA/citation/E1/E2/E6 scoring against private scoring keys. |
| **Execution Lead & Dataset Custodian** | Saoly (`thangsaoly`) | Coordinates run order, tracks run IDs and provenance metadata, verifies private pack integrity (`development-v1`), maintains `unseen-v1` owner-only seal. |
| **Primary Vision / Text Operator** | Hem (`Zhenxi33`) | RTX 4060 8 GB, Ollama `0.40.22`. Runs Group A (Controls), Group B (E4/E5 + Q09 regression), Group C (E1/E2); optionally Group D/E if single-host execution is chosen by Tin. |
| **E6 / E7 Operator (Candidate)** | Pissoth (`PSoth911`) | RTX 4050 6 GB, Ollama `0.40.22`, verified local `bge-m3:latest` (`790764642607`). Runs Diagnostic Pre-Checks D1–D3 and Group D if multi-operator split is chosen. |
| **E3 Operator (Candidate)** | Chhunhour (`Ryuo-chhi`) | Verified `docling 2.156.0` CPU (`TableFormerMode.ACCURATE`). Runs Diagnostic Pre-Check D4 and Group E (`e3-docling-text`) if multi-operator split is chosen. |

### Evidence Storage & Delivery Rules

- **Formal outputs:** Local gitignored `results/formal/<run-id>/` (`run.json`, `responses.jsonl`, `runner.log`).
- **Diagnostic outputs:** Local gitignored `results/diagnostic/<run-id>/` (strictly separated; rejected by formal aggregation).
- **Private delivery:** Transfer private `development-v1` run folders directly to Tin via the private team evaluation channel (named recipients only). **Never commit raw `development-v1` responses, prompts, PDF text, or scoring files to GitHub.**
- **Public GitHub updates:** Post sanitized aggregate provenance metadata only (commit SHA, `configuration_sha256`, model digests, Ollama version, completion counts, timings, and non-identifying status summaries).

---

## 7. Strict Stop Conditions

An operator must **immediately stop** and report to Saoly and Tin (preserving all partial evidence untouched) if any of the following occurs:

1. **Stage 0 Preflight Failure:** Dirty git tree, commit SHA mismatch, manifest/PDF/OCR SHA-256 mismatch, missing model digest or Ollama version mismatch (not `0.40.22`), or missing Docling artifacts.
2. **Reader or E2 Execution Error:** Any query produces `execution_status == "blocked"` (timeout, OOM, transport error, malformed execution envelope). **Never** lower `num_ctx`, swap models, or retry silently.
3. **Formal Observer Execution Failure:** Any E1 or E6 run in `--run-kind formal` produces `verification_status == "blocked"`. (Do not retroactively relabel a partial formal run as `diagnostic`.)
4. **Silent Fallback / Scope Drift:** Any sign of E3 falling back to PyMuPDF, E4 running on forced text, or `unseen-v1` being referenced.
5. **Retry Protocol:** Any rerun after resolving a blocker must use a **new run ID**, record the reason, and retain the original failed/partial attempt separately.

---

## 8. Decisions Flagged for Tin Before Phase 6 Starts

No Phase 6 formal runs will start until Tin confirms the four operational decisions below:

1. **Pinned Phase 6 Run Commit:**
   - *Option A (Recommended):* Pin the post-Phase 5.7 docs merge commit on `main` (zero code diff from `941191b2`, keeps `docs/PHASE6_READINESS_HANDOFF.md` in the pinned tree).
   - *Option B:* Pin `941191b2bb4aae410718aa932b8e0bf1ddef51f4` directly.
2. **Host Topology (Single-Host vs. Multi-Operator Split):**
   - *Option A (Recommended for clean latency/VRAM comparability):* Run all formal arms on Hem's RTX 4060 8 GB / Ollama `0.40.22` host (after installing `bge-m3:latest` and `docling 2.156.0` locally), while Pissoth runs D1–D3 early if needed to unblock verification.
   - *Option B:* Split across Hem (Groups A–C), Pissoth (Group D), and Chhunhour (Group E), recording hardware differences in `run.json` and keeping wall-time comparisons within-host only.
3. **E6 Default Verifier Coverage Field:**
   - *Recommendation:* Keep the existing `src/retrieval/claim_verifier.py` contract as-is for Phase 6 (recording `claim_level_coverage="unavailable"` / `"unavailable_partial_unsupported_only"`, `claim_counts=None`) rather than altering the verifier schema mid-milestone.
4. **E3 Full Corpus vs. Scoped Caching Order:**
   - *Recommendation:* Run D4 on 1 digital PDF first to verify cache and timing, then run the full 274-page cached `e3-docling-text` formal arm once (~3.5 hrs CPU, reused if needed).
