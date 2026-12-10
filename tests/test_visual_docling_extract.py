import hashlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "indexing" / "extract_docling.py"


@pytest.fixture
def case_file(tmp_path: Path) -> Path:
    source = tmp_path / "fixture.pdf"
    source.write_bytes(b"fixture bytes")
    path = tmp_path / "fixture-case.json"
    path.write_text(
        json.dumps(
            {
                "id": "fixture-case",
                "source_file": source.name,
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "pages": [{"pdf_page": 6}, {"pdf_page": 7}],
                "expected_answer": "hidden scoring answer",
            }
        ),
        encoding="utf-8",
    )
    return path


def test_preserves_page_order_and_records_evidence_hash(
    case_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main = runpy.run_path(str(SCRIPT))["main"]
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(case_file)])
    monkeypatch.setitem(main.__globals__, "find_spec", lambda name: True)
    monkeypatch.setitem(main.__globals__, "version", lambda name: "test-version")
    page_ranges: list[tuple[int, int]] = []

    class FakeConverter:
        def __init__(self, *, format_options: dict) -> None:
            options = format_options["pdf"].pipeline_options
            assert options.do_table_structure and not options.do_ocr
            assert options.table_structure_options.mode == "accurate"

        def convert(self, source: Path, *, page_range: tuple[int, int]) -> SimpleNamespace:
            assert source == case_file.with_name("fixture.pdf")
            page_ranges.append(page_range)
            return SimpleNamespace(
                status="success",
                document=SimpleNamespace(export_to_markdown=lambda: f"Evidence {page_range[0]}"),
            )

    docling_modules = {
        "accelerator_options": {
            "AcceleratorDevice": SimpleNamespace(CPU="cpu"),
            "AcceleratorOptions": SimpleNamespace,
        },
        "base_models": {
            "ConversionStatus": SimpleNamespace(SUCCESS="success"),
            "InputFormat": SimpleNamespace(PDF="pdf"),
        },
        "pipeline_options": {
            "PdfPipelineOptions": lambda **kwargs: SimpleNamespace(
                table_structure_options=SimpleNamespace(), **kwargs
            ),
            "TableFormerMode": SimpleNamespace(ACCURATE="accurate"),
        },
    }
    for name, attributes in docling_modules.items():
        monkeypatch.setitem(sys.modules, f"docling.datamodel.{name}", SimpleNamespace(**attributes))
    monkeypatch.setitem(
        sys.modules,
        "docling.document_converter",
        SimpleNamespace(
            DocumentConverter=FakeConverter,
            PdfFormatOption=SimpleNamespace,
        ),
    )

    main()

    output = case_file.parent / "storage" / "fixture-case"
    evidence = (output / "docling.md").read_bytes()
    metadata = json.loads((output / "docling.json").read_bytes())
    assert page_ranges == [(6, 6), (7, 7)]
    assert evidence == b"# PDF page 6\n\nEvidence 6\n\n# PDF page 7\n\nEvidence 7\n"
    assert metadata["pages"] == [6, 7]
    assert metadata["text_sha256"] == hashlib.sha256(evidence).hexdigest()


def test_rejects_mismatched_source(case_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    case_file.with_name("fixture.pdf").write_bytes(b"changed fixture bytes")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(case_file)])

    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert error.value.code == 2
    assert not (case_file.parent / "storage").exists()
