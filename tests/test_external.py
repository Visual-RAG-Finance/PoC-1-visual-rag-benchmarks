"""External packs use the same IDs as capstone but different questions."""

import json
import sys

import pytest

from src.core.config import sha256
from src.evaluation import benchmark, capstone_score, check_evidence


@pytest.fixture
def pack(tmp_path):
    pdf = tmp_path / "pdfs/sample.pdf"
    pdf.parent.mkdir()
    import pymupdf

    with pymupdf.open() as doc:
        doc.new_page().insert_text((40, 40), "Revenue reached one million dollars.")
        doc.save(pdf)
    ocr = tmp_path / "tessdata/eng.traineddata"
    ocr.parent.mkdir()
    ocr.write_bytes(b"ocr")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "expected_total_pages": 1,
                "documents": [
                    {
                        "id": "sample",
                        "issuer": "Example",
                        "file": "pdfs/sample.pdf",
                        "sha256": sha256(pdf),
                    }
                ],
                "questions": [{"id": "Q01", "question": "Revenue?"}],
            }
        )
    )
    return manifest


def prepare(monkeypatch, pack):
    root = pack.parent
    for mod in (benchmark, check_evidence):
        monkeypatch.setattr(mod, "OCR_SHA256", sha256(root / "tessdata/eng.traineddata"))
    monkeypatch.setattr(benchmark, "git", lambda *a: "a" * 40 if a[0] == "rev-parse" else "")
    monkeypatch.setattr(benchmark, "version", lambda _: "fixture")
    monkeypatch.setattr(benchmark, "RESULTS_DIR", root / "results")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runner",
            "--commit",
            "a" * 40,
            "--suite",
            "external",
            "--input-dir",
            str(root),
            "--manifest",
            str(pack),
            "--manifest-sha256",
            sha256(pack),
            "--top-k",
            "5",
            "--multiple-pages",
            "--retrieve-only",
        ],
    )


@pytest.mark.parametrize("bad", ["category", "answer", "repeat", "path", "hash", "pdf", "nested"])
def test_reject_before_execution(pack, monkeypatch, bad):
    d = json.loads(pack.read_bytes())
    if bad in ("category", "answer"):
        d["questions"][0][bad] = "leak"
    if bad == "repeat":
        d["questions"] *= 2
    if bad == "path":
        d["documents"][0]["file"] = "pdfs/../pdfs/sample.pdf"
    if bad == "nested":
        d["questions"][0]["question"] = {"answer": "leak"}
    pack.write_text(json.dumps(d))
    prepare(monkeypatch, pack)
    if bad == "hash":
        pack.write_text("{}")
    if bad == "pdf":
        (pack.parent / "pdfs/sample.pdf").write_bytes(b"altered")
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(SystemExit):
        benchmark.main()
    assert not benchmark.RESULTS_DIR.exists()


def test_external_round_trip(pack, monkeypatch):
    prepare(monkeypatch, pack)
    assert benchmark.main() == 0
    folder = next(benchmark.RESULTS_DIR.iterdir())
    monkeypatch.setattr(check_evidence, "approved_file", lambda *_: benchmark.RUNNER.read_bytes())

    def check(digest):
        check_evidence.check_evidence(
            folder,
            "a" * 40,
            "external",
            retrieve_only=True,
            multiple_pages=True,
            top_k=5,
            manifest=pack,
            manifest_sha256=digest,
        )

    check(sha256(pack))
    with pytest.raises(ValueError):
        check("0" * 64)
    key = pack.parent / "private.json"
    dest = pack.parent / "review"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            "--responses",
            str(folder / "responses.jsonl"),
            "--output-dir",
            str(dest),
            "--retrieve-only",
        ],
    )
    assert capstone_score.main() == 1
    sys.argv.extend(["--questions", str(key), "--manifest", str(pack)])
    for question, page in [
        ("Wrong?", "sample::p1"),
        ("Revenue?", "sample::p2"),
        ("Revenue?", "sample::p1"),
    ]:
        key.write_text(
            json.dumps(
                [
                    dict(
                        id="Q01",
                        question=question,
                        category="digital_prose",
                        expected_page_ids=[page],
                        expected_answer="1",
                    )
                ]
            )
        )
        if question == "Wrong?" or page.endswith("2"):
            assert capstone_score.main() == 1
            assert not dest.exists()
        else:
            assert capstone_score.main() == 0
    assert json.loads((dest / "retrieval-metrics.json").read_bytes())["retrieval"]["hit_at_5"] == 1


def test_reader_rejects_changed_manifest(pack, monkeypatch):
    from src.retrieval import page_retrieval

    output = pack.parent / "out.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "reader",
            "--manifest",
            str(pack),
            "--manifest-sha256",
            "0" * 64,
            "--output",
            str(output),
            "--retrieve-only",
        ],
    )
    with pytest.raises(SystemExit):
        page_retrieval.main()
    assert not output.exists()
