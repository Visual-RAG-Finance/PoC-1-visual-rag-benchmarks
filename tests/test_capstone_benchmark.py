"""CPU-only guardrail, CLI, and end-to-end smoke tests for src.evaluation.capstone_benchmark."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from src.core.config import ROOT
from src.evaluation import capstone_benchmark as cb

PIPELINE_MODULES = [
    ROOT / "src" / "core" / "config.py",
    ROOT / "src" / "core" / "ollama.py",
    ROOT / "src" / "core" / "telemetry.py",
    ROOT / "src" / "indexing" / "ocr.py",
    ROOT / "src" / "indexing" / "pdf_index.py",
    ROOT / "src" / "indexing" / "extractors.py",
    ROOT / "src" / "retrieval" / "fts_retriever.py",
    ROOT / "src" / "retrieval" / "router.py",
    ROOT / "src" / "retrieval" / "evidence.py",
    ROOT / "src" / "qa" / "__init__.py",
    ROOT / "src" / "qa" / "citations.py",
    ROOT / "src" / "qa" / "calculator.py",
    ROOT / "src" / "qa" / "text_qa.py",
    ROOT / "src" / "qa" / "visual_qa.py",
    ROOT / "src" / "evaluation" / "metrics.py",
    ROOT / "src" / "evaluation" / "capstone_benchmark.py",
]


def test_no_benchmark_leakage_in_source() -> None:
    """Guardrail: all modular pipeline files must stay 100% free of benchmark entities, answers, or IDs."""
    forbidden_tokens = (
        "CAPSTONE_DOCUMENTS",
        "Apple",
        "BeiGene",
        "El Paso",
        "MSCI",
        "MSC Industrial",
        "Rwanda",
        "MDF",
        "MDP",
        "NVIDIA",
        "Tesla",
        "Foxberry",
        "Karachi",
        "Rupees",
        "rupees",
        "frw",
        "FRW",
        "99,406",
        "96,169",
        "391,035",
        "133,130,134",
        "929,544,622",
        "August 31, 2025",
        "September 28, 2024",
        "Services net sales",
        "202[6-9]",
    )
    for source_path in PIPELINE_MODULES:
        assert source_path.is_file(), f"Missing pipeline module: {source_path}"
        source = source_path.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in source, f"Found {token!r} in {source_path.name}"
        assert not re.search(r"\bQ(?:0[1-9]|1\d|2[0-4])\b", source), (
            f"Found benchmark question ID in {source_path.name}"
        )


def test_parse_args_and_retrieve_only_smoke(tmp_path: Path) -> None:
    idx_path = tmp_path / "prebuilt.sqlite"
    with sqlite3.connect(idx_path) as db:
        db.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, file TEXT NOT NULL, profile TEXT NOT NULL)")
        db.execute(
            "CREATE VIRTUAL TABLE pages USING fts5("
            "doc_id UNINDEXED, page UNINDEXED, route UNINDEXED, body, doc_profile, heading, "
            "word_count UNINDEXED, image_count UNINDEXED, rotation UNINDEXED, "
            "ocr_quality UNINDEXED, img_area_ratio UNINDEXED, tokenize='porter unicode61')"
        )
        db.execute(
            "INSERT INTO documents VALUES (?, ?, ?)",
            ("acme_report", "acme_report.pdf", "ACME Holdings Annual Report 2024"),
        )
        db.execute(
            "INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "acme_report",
                1,
                "text",
                "ACME Holdings Revenue 2024 was $500 million.",
                "ACME Holdings Annual Report 2024",
                "ACME Holdings",
                8,
                0,
                0,
                1.0,
                0.0,
            ),
        )
        db.execute(
            "INSERT INTO meta VALUES (?, ?)",
            (
                "build_info",
                json.dumps({"index_seconds": 0.1, "ocr_seconds": 0.0, "total_pages": 1}),
            ),
        )
        db.commit()

    q_path = tmp_path / "questions.json"
    q_path.write_text(
        json.dumps(
            [
                {
                    "id": "T01",
                    "category": "digital_prose",
                    "question": "What was ACME Holdings' Revenue in 2024?",
                    "expected_page_ids": ["acme_report::p1"],
                    "expected_answer": "$500 million",
                }
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "run_out"
    args = cb.parse_args(
        [
            "--questions",
            str(q_path),
            "--reuse-index",
            str(idx_path),
            "--output-dir",
            str(out_dir),
            "--retrieve-only",
        ]
    )
    result_dir = cb.run_benchmark(args)
    assert result_dir == out_dir
    assert (out_dir / "responses.jsonl").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.md").is_file()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["retrieval"]["overall"]["hit_at_1"] == 1.0
