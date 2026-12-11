# Pair B run provenance questions

**Purpose:** Complete the source-code qualification for the shared benchmark without changing its saved scores.

**From:** Tin. **To:** Pair B's benchmark operator and agent. **How your answers will be used:** Update the remaining provenance note in the shared comparison and evidence review.

## Context

The rerun JSON at Pair B commit `75ba868a7b5a028f0190565979b917c5ccaaf0a1` records code commit `fdd8c993e696e806a41150f930269cba841e8d2d` with `dirty=true`, at `2026-12-11T15:36:49.645438+00:00`. We have checked its rankings, page metrics, PDF hashes against the shared manifest, and single-sigmoid arithmetic. The remaining gap is identifying the uncommitted state of that run. See [the review](PAIR_B_RESULTS_REVIEW.md) for the evidence links.

## How to answer

No fixed deadline; allow about five minutes if the logs are available. Answer from retained evidence. Partial answers and “unknown” are useful. A current clean checkout cannot establish what was uncommitted during the earlier run.

### Which files made the working tree dirty during that run?

> Answer:

### Did any tracked executable Python file differ from commit `fdd8c99` during that run?

> Answer: Yes / No / Unknown.

### What retained evidence supports those answers?

> Answer: Link the available status output, diff, execution snapshot, or equivalent record. If none remains, say so.

## Anything else?

> Is there another run-time change that should qualify the saved result?
