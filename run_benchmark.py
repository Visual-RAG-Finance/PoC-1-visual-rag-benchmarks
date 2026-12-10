"""Root CLI entrypoint for the reviewed-commit Visual RAG benchmark runner."""

from src.evaluation.benchmark import (
    OCR_SHA256,
    RESULTS_DIR,
    ROOT,
    RUNNER,
    SUITES,
    SUITES_DIR,
    main,
)

__all__ = [
    "OCR_SHA256",
    "RESULTS_DIR",
    "ROOT",
    "RUNNER",
    "SUITES",
    "SUITES_DIR",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
