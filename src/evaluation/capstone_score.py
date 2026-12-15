"""Compute shared-corpus retrieval metrics and prepare a human QA review ledger."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from src.core.config import DATA_DIR, sha256
from src.evaluation.external import load_external, validate_key


def retrieval_metrics(questions: list[dict], records: list[dict]) -> dict:
    """Score only saved ranks; never infer answer correctness from runner status."""
    ids = [question["id"] for question in questions]
    actual = [record["case_id"] for record in records]
    if not ids or len(set(ids)) != len(ids) or sorted(ids) != sorted(actual):
        raise ValueError("Missing, duplicate, or unexpected case IDs.")
    by_id = {record["case_id"]: record for record in records}
    rows = []
    for question in questions:
        targets = set(question["expected_page_ids"])
        if not targets:
            continue
        candidates = by_id[question["id"]]["candidates"][:5]
        pages = [f"{page['source']}::p{page['page']}" for page in candidates]
        hits = targets.intersection(pages)
        first = next((i for i, page in enumerate(pages, 1) if page in targets), None)
        rows.append({
            "category": question["category"],
            "hit_at_1": int(bool(pages) and pages[0] in targets),
            "hit_at_5": int(bool(hits)),
            "page_recall_at_5": len(hits) / len(targets),
            "mrr_at_5": 1 / first if first else 0,
            "complete_target_set_at_5": int(targets.issubset(pages)),
        })

    def aggregate(items):
        keys = ("hit_at_1", "hit_at_5", "page_recall_at_5", "mrr_at_5",
                "complete_target_set_at_5")
        return {"answerable_count": len(items), **{
            key: mean(item[key] for item in items) if items else None for key in keys
        }}

    return {**aggregate(rows), "categories": {
        category: aggregate([row for row in rows if row["category"] == category])
        for category in sorted({row["category"] for row in rows})
    }}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--questions", type=Path)
    parser.add_argument("--manifest", type=Path, help="Required for external responses.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory; existing review work is never overwritten.")
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in args.responses.read_text(
            encoding="utf-8").splitlines() if line.strip()]
        if not rows or rows[0].get("type") != "index":
            raise ValueError("Responses must begin with an index record.")
        index, queries = rows[0], rows[1:]
        digest = index.get("manifest_sha256")
        if digest or args.manifest:
            if not (digest and args.manifest and args.questions):
                raise ValueError("External scoring requires matching --manifest and --questions.")
            _, data = load_external(args.manifest, digest)
        else:
            args.questions = args.questions or DATA_DIR / "questions.json"
            # Original capstone responses predate manifest digests. IDs recur across packs.
            data = json.loads((DATA_DIR / "suites" / "capstone.json").read_bytes())
        questions = json.loads(args.questions.read_bytes())
        validate_key(data, questions, index["documents"])
        if index.get("top_k") != 5:
            raise ValueError("Shared comparison requires five saved retrieval ranks.")
        if index.get("retrieve_only") is not args.retrieve_only:
            raise ValueError("Pass --retrieve-only only for a retrieval-only run.")
        if any(row.get("type") != "query" for row in queries):
            raise ValueError("Expected query records after the index.")
        if any(row.get("status") == "blocked" for row in queries):
            raise ValueError("Blocked execution requires review before scoring.")
        if not args.retrieve_only and any(row.get("status") == "retrieved" for row in queries):
            raise ValueError("Retrieval-only results cannot be scored as QA.")
        metrics = retrieval_metrics(questions, queries)
        timings = [row["seconds_excluding_index"] for row in queries
                   if "seconds_excluding_index" in row]
        summary = {
            **({"manifest_sha256": digest} if digest else {}),
            "responses_sha256": sha256(args.responses),
            "reference_sha256": sha256(args.questions),
            "answer_mode": index.get("answer_mode"),
            "retrieval": metrics,
            "qa_scoring": ("not_applicable_retrieval_only" if args.retrieve_only
                           else "pending_human_review"),
            "timing": {
                "sum_document_index_seconds": sum(doc.get("index_seconds", 0)
                                                  for doc in index["documents"]),
                "queries_with_total_timing": len(timings),
                "mean_seconds_excluding_index": mean(timings) if timings else None,
            },
        }
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / "retrieval-metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
        if not args.retrieve_only:
            by_id = {row["case_id"]: row for row in queries}
            with (args.output_dir / "qa-review.csv").open(
                "x", encoding="utf-8", newline="",
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=[
                    "case_id", "category", "runner_status", "strict_pass", "partial",
                    "citation_supported", "notes",
                ], lineterminator="\n")
                writer.writeheader()
                writer.writerows({
                    "case_id": question["id"], "category": question["category"],
                    "runner_status": by_id[question["id"]]["status"],
                } for question in questions)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"Scoring preparation failed: {error}")
        return 1
    print("Retrieval metrics saved. QA judgments require human source review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
