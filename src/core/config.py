"""Shared repository paths and verification constants."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PDFS_DIR = DATA_DIR / "pdfs"
TESSDATA_DIR = DATA_DIR / "tessdata"
QUESTIONS_PATH = DATA_DIR / "questions.json"
INGESTION_PROBES_PATH = DATA_DIR / "ingestion_fidelity_probes.json"
CASES_DIR = DATA_DIR / "cases"
SUITES_DIR = DATA_DIR / "suites"
HOLDOUT_DIR = DATA_DIR / "holdout"
RESULTS_DIR = ROOT / "results"
DOCLING_MODELS_DIR = ROOT / "models" / "docling"
PAGE_RETRIEVAL_RUNNER = ROOT / "src" / "retrieval" / "page_retrieval.py"

SUITES = {"pilot": "pilot.json", "regression": "regression.json"}
OCR_SHA256 = "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"


def sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
