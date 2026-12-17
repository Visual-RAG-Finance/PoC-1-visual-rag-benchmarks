"""Phase 4 financial validation (E1), Decimal calculation (E2), and Docling compare (E3)."""

from __future__ import annotations

from typing import Any

from src.finance.calculator import (
    CalculationAudit,
    CalculationError,
    FinancialOperand,
    calculate,
    compute_difference,
    compute_percentage_change,
    compute_ratio,
    compute_sum,
    compute_variance,
)
from src.finance.types import (
    CURRENCY_ALIASES,
    SCALE_EXPONENTS,
    EvidenceRef,
    FinanceConfig,
    extract_currencies,
    extract_numeric_mentions,
    extract_periods,
    extract_scales,
    normalize_currency,
    normalize_evidence_map,
    normalize_period,
    normalize_scale,
    parse_signed_decimal,
)
from src.finance.validator import (
    ValidationFlag,
    ValidationReport,
    audit_response_record,
    validate_financial_answer,
)

_DOCLING_EXPORTS = {
    "analyze_extraction",
    "build_docling_converter",
    "build_docling_tesseract_ocr_converter",
    "compare_manifest_pages",
    "compare_page_texts",
    "compare_table_alignment",
    "extract_current_page",
    "extract_docling_page",
    "extract_docling_tesseract_ocr_page",
    "extract_table_relations",
    "parse_markdown_tables",
    "render_comparison_markdown",
    "resolve_docling_artifacts_identity",
    "resolve_ocr_resources",
    "resolve_tesseract_cli",
}


def __getattr__(name: str) -> Any:
    if name in _DOCLING_EXPORTS:
        from src.finance import docling_compare

        return getattr(docling_compare, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CURRENCY_ALIASES",
    "CalculationAudit",
    "CalculationError",
    "EvidenceRef",
    "FinanceConfig",
    "FinancialOperand",
    "SCALE_EXPONENTS",
    "ValidationFlag",
    "ValidationReport",
    "analyze_extraction",
    "audit_response_record",
    "build_docling_converter",
    "build_docling_tesseract_ocr_converter",
    "calculate",
    "compare_manifest_pages",
    "compare_page_texts",
    "compare_table_alignment",
    "compute_difference",
    "compute_percentage_change",
    "compute_ratio",
    "compute_sum",
    "compute_variance",
    "extract_currencies",
    "extract_current_page",
    "extract_docling_page",
    "extract_docling_tesseract_ocr_page",
    "extract_numeric_mentions",
    "extract_periods",
    "extract_scales",
    "extract_table_relations",
    "normalize_currency",
    "normalize_evidence_map",
    "normalize_period",
    "normalize_scale",
    "parse_markdown_tables",
    "parse_signed_decimal",
    "render_comparison_markdown",
    "resolve_docling_artifacts_identity",
    "resolve_ocr_resources",
    "resolve_tesseract_cli",
    "validate_financial_answer",
]
