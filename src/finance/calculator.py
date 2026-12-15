"""E2: Deterministic Decimal financial calculator with full audit logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from src.finance.types import (
    SCALE_EXPONENTS,
    EvidenceRef,
    normalize_currency,
    normalize_evidence_map,
    normalize_period,
    parse_signed_decimal,
)
from src.finance.types import (
    normalize_scale as normalize_scale_label,
)

SUPPORTED_OPERATIONS = {"difference", "variance", "pct_change", "ratio", "sum"}


@dataclass(frozen=True)
class FinancialOperand:
    """Single source-grounded operand for deterministic Decimal calculation."""

    name: str
    raw_value: str | int | Decimal
    currency: str | None
    scale: str | None
    period: str | None
    evidence_id: str
    source: str | None = None
    page: int | None = None


@dataclass(frozen=True)
class CalculationError:
    """Structured rejection reason when an operand or operation fails checks."""

    code: str
    message: str
    operand_names: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize error to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CalculationAudit:
    """Auditable Decimal calculation output including formula, inputs, and citations."""

    enabled: bool
    ok: bool | None
    status: str
    operation: str
    formula: str
    substituted_formula: str | None
    signed_inputs: list[dict[str, Any]]
    scale_conversions: list[dict[str, Any]]
    rounding: dict[str, Any]
    unrounded_result: str | None
    result: str | None
    result_unit: str | None
    evidence_ids: list[str]
    resolved_citations: list[dict[str, Any]]
    errors: list[CalculationError]

    def to_dict(self) -> dict[str, Any]:
        """Serialize calculation audit log to a JSON-compatible dictionary."""
        payload = asdict(self)
        payload["errors"] = [error.to_dict() for error in self.errors]
        return payload


def _decimal_to_str(value: Decimal, *, strip_trailing: bool = False) -> str:
    if value == 0:
        value = Decimal("0")
    rendered = format(value.normalize(), "f") if strip_trailing else format(value, "f")
    return rendered


def _formula_template(operation: str, names: list[str], *, as_percent: bool, use_abs_den: bool) -> str:
    if operation in {"difference", "variance"}:
        return f"{names[0]} - {names[1]}"
    if operation == "pct_change":
        denom = f"|{names[1]}|" if use_abs_den else names[1]
        return f"(({names[0]} - {names[1]}) / {denom}) * 100"
    if operation == "ratio":
        base = f"{names[0]} / {names[1]}"
        return f"({base}) * 100" if as_percent else base
    if operation == "sum":
        return " + ".join(names)
    return operation


def _rejected_audit(
    operation: str,
    formula: str,
    signed_inputs: list[dict[str, Any]],
    rounding_info: dict[str, Any],
    evidence_ids: list[str],
    resolved_citations: list[dict[str, Any]],
    errors: list[CalculationError],
) -> CalculationAudit:
    return CalculationAudit(
        enabled=True,
        ok=False,
        status="rejected",
        operation=operation,
        formula=formula,
        substituted_formula=None,
        signed_inputs=signed_inputs,
        scale_conversions=[],
        rounding=rounding_info,
        unrounded_result=None,
        result=None,
        result_unit=None,
        evidence_ids=evidence_ids,
        resolved_citations=resolved_citations,
        errors=errors,
    )


def calculate(
    operation: str,
    operands: list[FinancialOperand],
    *,
    evidence_map: dict[str, EvidenceRef | dict[str, Any]] | list[EvidenceRef | dict[str, Any]] | None = None,
    decimal_places: int = 2,
    rounding: str = ROUND_HALF_UP,
    normalize_scale_units: bool = False,
    normalize_scale: bool | None = None,
    require_same_period: bool | None = None,
    as_percent: bool = True,
    use_abs_denominator: bool = False,
    enabled: bool = True,
) -> CalculationAudit:
    """Compute a deterministic Decimal calculation with full provenance & unit checks.

    Pass `normalize_scale=True` (preferred alias) to explicitly convert compatible scales
    (e.g., thousands vs. millions) in the same currency and record the factor.
    """
    if normalize_scale is not None:
        normalize_scale_units = normalize_scale

    rounding_info = {"mode": rounding, "decimal_places": decimal_places}
    names = [op.name for op in operands] or ["operand"]
    formula = _formula_template(
        operation, names, as_percent=as_percent, use_abs_den=use_abs_denominator
    )

    if not enabled:
        return CalculationAudit(
            enabled=False,
            ok=None,
            status="disabled",
            operation=operation,
            formula=formula,
            substituted_formula=None,
            signed_inputs=[],
            scale_conversions=[],
            rounding=rounding_info,
            unrounded_result=None,
            result=None,
            result_unit=None,
            evidence_ids=[],
            resolved_citations=[],
            errors=[],
        )

    errors: list[CalculationError] = []
    if operation not in SUPPORTED_OPERATIONS:
        errors.append(
            CalculationError(
                code="UNSUPPORTED_OPERATION",
                message=f"Unsupported calculation operation: {operation!r}",
                operand_names=[],
            )
        )
    if operation == "sum" and len(operands) < 1:
        errors.append(
            CalculationError(
                code="INVALID_OPERAND_COUNT",
                message="Sum requires at least one operand.",
                operand_names=[],
            )
        )
    elif operation != "sum" and len(operands) != 2:
        errors.append(
            CalculationError(
                code="INVALID_OPERAND_COUNT",
                message=f"Operation {operation!r} requires exactly 2 operands, got {len(operands)}.",
                operand_names=names,
            )
        )
    if decimal_places < 0:
        errors.append(
            CalculationError(
                code="INVALID_ROUNDING",
                message=f"decimal_places must be non-negative, got {decimal_places}.",
                operand_names=[],
            )
        )

    normalized_evidence = normalize_evidence_map(evidence_map) if evidence_map is not None else None
    parsed_values: list[Decimal | None] = []
    norm_currencies: list[str | None] = []
    norm_scales: list[str | None] = []
    norm_periods: list[str | None] = []
    signed_inputs: list[dict[str, Any]] = []
    evidence_ids: list[str] = []
    resolved_citations: list[dict[str, Any]] = []
    seen_citation_keys: set[tuple[str, str | None, int | None]] = set()

    for op in operands:
        ev_id = op.evidence_id.strip() if isinstance(op.evidence_id, str) else ""
        if not ev_id:
            errors.append(
                CalculationError(
                    code="MISSING_EVIDENCE_ID",
                    message=f"Operand {op.name!r} has no evidence_id.",
                    operand_names=[op.name],
                )
            )
        else:
            if ev_id not in evidence_ids:
                evidence_ids.append(ev_id)
            if normalized_evidence is not None:
                if ev_id not in normalized_evidence:
                    errors.append(
                        CalculationError(
                            code="UNKNOWN_EVIDENCE_ID",
                            message=f"Operand {op.name!r} cites unknown evidence_id {ev_id!r}.",
                            operand_names=[op.name],
                        )
                    )
                else:
                    ref = normalized_evidence[ev_id]
                    key = (ref.id, ref.source, ref.page)
                    if key not in seen_citation_keys:
                        seen_citation_keys.add(key)
                        resolved_citations.append(ref.to_citation())
            elif op.source is not None and op.page is not None:
                key = (ev_id, op.source, op.page)
                if key not in seen_citation_keys:
                    seen_citation_keys.add(key)
                    resolved_citations.append(
                        {"evidence_id": ev_id, "source": op.source, "page": op.page}
                    )

        parsed_val: Decimal | None = None
        try:
            parsed_val = parse_signed_decimal(op.raw_value)
        except (TypeError, ValueError) as exc:
            errors.append(
                CalculationError(
                    code="INVALID_VALUE",
                    message=f"Operand {op.name!r} value error: {exc}",
                    operand_names=[op.name],
                )
            )
        parsed_values.append(parsed_val)

        cur = normalize_currency(op.currency)
        scl = normalize_scale_label(op.scale)
        per = normalize_period(op.period)
        norm_currencies.append(cur)
        norm_scales.append(scl)
        norm_periods.append(per)

        if cur is None or scl is None:
            missing_parts = [
                part for part, val in (("currency", cur), ("scale", scl)) if val is None
            ]
            errors.append(
                CalculationError(
                    code="MISSING_UNIT",
                    message=f"Operand {op.name!r} is missing valid {', '.join(missing_parts)}.",
                    operand_names=[op.name],
                )
            )
        if per is None:
            errors.append(
                CalculationError(
                    code="MISSING_PERIOD",
                    message=f"Operand {op.name!r} is missing a period.",
                    operand_names=[op.name],
                )
            )

        signed_inputs.append(
            {
                "name": op.name,
                "raw_value": str(op.raw_value),
                "signed_decimal": _decimal_to_str(parsed_val) if parsed_val is not None else None,
                "currency": cur,
                "scale": scl,
                "period": per,
                "evidence_id": ev_id,
            }
        )

    valid_currencies = {c for c in norm_currencies if c is not None}
    if len(valid_currencies) > 1:
        errors.append(
            CalculationError(
                code="CURRENCY_MISMATCH",
                message=f"Operands mix incompatible currencies: {sorted(valid_currencies)}.",
                operand_names=names,
            )
        )

    valid_scales = [s for s in norm_scales if s is not None]
    unique_scales = set(valid_scales)
    scale_conversions: list[dict[str, Any]] = []
    aligned_values: list[Decimal] = []

    if len(unique_scales) > 1 and not normalize_scale_units:
        errors.append(
            CalculationError(
                code="SCALE_MISMATCH",
                message=(
                    f"Operands mix scales {sorted(unique_scales)} with normalize_scale=False."
                ),
                operand_names=names,
            )
        )

    if require_same_period is None:
        require_same_period = operation in {"ratio", "variance", "sum"}
    valid_periods = {p for p in norm_periods if p is not None}
    if require_same_period and len(valid_periods) > 1:
        errors.append(
            CalculationError(
                code="PERIOD_MISMATCH",
                message=(
                    f"Operation {operation!r} requires identical periods, "
                    f"got {sorted(valid_periods)}."
                ),
                operand_names=names,
            )
        )

    if errors:
        return _rejected_audit(
            operation, formula, signed_inputs, rounding_info,
            evidence_ids, resolved_citations, errors,
        )

    # All units, values, and periods are valid here.
    raw_decimals = [val for val in parsed_values if val is not None]
    target_scale = min(valid_scales, key=lambda s: SCALE_EXPONENTS[s])
    target_exp = SCALE_EXPONENTS[target_scale]

    for op, dec_val, op_scale in zip(operands, raw_decimals, valid_scales, strict=True):
        if op_scale == target_scale:
            aligned_values.append(dec_val)
        else:
            factor = Decimal(10) ** (SCALE_EXPONENTS[op_scale] - target_exp)
            converted = dec_val * factor
            aligned_values.append(converted)
            scale_conversions.append(
                {
                    "name": op.name,
                    "from_scale": op_scale,
                    "to_scale": target_scale,
                    "factor": _decimal_to_str(factor),
                    "original_value": _decimal_to_str(dec_val),
                    "converted_value": _decimal_to_str(converted),
                }
            )

    currency = next(iter(valid_currencies))
    val_strs = [_decimal_to_str(val) for val in aligned_values]

    if operation in {"difference", "variance"}:
        unrounded = aligned_values[0] - aligned_values[1]
        substituted = f"{val_strs[0]} - {val_strs[1]}"
        result_unit = f"{currency} ({target_scale})"
    elif operation == "pct_change":
        current, baseline = aligned_values[0], aligned_values[1]
        if baseline == Decimal("0"):
            errors.append(
                CalculationError(
                    code="ZERO_DENOMINATOR",
                    message=f"Baseline operand {operands[1].name!r} is zero.",
                    operand_names=[operands[1].name],
                )
            )
            return _rejected_audit(
                operation, formula, signed_inputs, rounding_info,
                evidence_ids, resolved_citations, errors,
            )
        denom = abs(baseline) if use_abs_denominator else baseline
        unrounded = ((current - baseline) / denom) * Decimal("100")
        denom_str = f"|{val_strs[1]}|" if use_abs_denominator else val_strs[1]
        substituted = f"(({val_strs[0]} - {val_strs[1]}) / {denom_str}) * 100"
        result_unit = "%"
    elif operation == "ratio":
        numerator, denominator = aligned_values[0], aligned_values[1]
        if denominator == Decimal("0"):
            errors.append(
                CalculationError(
                    code="ZERO_DENOMINATOR",
                    message=f"Denominator operand {operands[1].name!r} is zero.",
                    operand_names=[operands[1].name],
                )
            )
            return _rejected_audit(
                operation, formula, signed_inputs, rounding_info,
                evidence_ids, resolved_citations, errors,
            )
        raw_ratio = numerator / denominator
        if as_percent:
            unrounded = raw_ratio * Decimal("100")
            substituted = f"({val_strs[0]} / {val_strs[1]}) * 100"
            result_unit = "%"
        else:
            unrounded = raw_ratio
            substituted = f"{val_strs[0]} / {val_strs[1]}"
            result_unit = "ratio"
    else:  # sum
        unrounded = sum(aligned_values, Decimal("0"))
        substituted = " + ".join(val_strs)
        result_unit = f"{currency} ({target_scale})"

    quantizer = Decimal(10) ** -decimal_places
    rounded = unrounded.quantize(quantizer, rounding=rounding)
    if rounded == 0:
        rounded = Decimal("0").quantize(quantizer, rounding=rounding)

    return CalculationAudit(
        enabled=True,
        ok=True,
        status="computed",
        operation=operation,
        formula=formula,
        substituted_formula=substituted,
        signed_inputs=signed_inputs,
        scale_conversions=scale_conversions,
        rounding=rounding_info,
        unrounded_result=_decimal_to_str(unrounded, strip_trailing=True),
        result=format(rounded, "f"),
        result_unit=result_unit,
        evidence_ids=evidence_ids,
        resolved_citations=resolved_citations,
        errors=[],
    )


def compute_difference(
    current: FinancialOperand, baseline: FinancialOperand, **kwargs: Any
) -> CalculationAudit:
    """Compute `current - baseline` (allows cross-period comparison by default)."""
    kwargs.setdefault("require_same_period", False)
    return calculate("difference", [current, baseline], **kwargs)


def compute_variance(
    actual: FinancialOperand, baseline: FinancialOperand, **kwargs: Any
) -> CalculationAudit:
    """Compute `actual - baseline` requiring the same period by default."""
    kwargs.setdefault("require_same_period", True)
    return calculate("variance", [actual, baseline], **kwargs)


def compute_percentage_change(
    current: FinancialOperand, baseline: FinancialOperand, **kwargs: Any
) -> CalculationAudit:
    """Compute `((current - baseline) / baseline) * 100` using Decimal."""
    kwargs.setdefault("require_same_period", False)
    return calculate("pct_change", [current, baseline], **kwargs)


def compute_ratio(
    numerator: FinancialOperand, denominator: FinancialOperand, **kwargs: Any
) -> CalculationAudit:
    """Compute `(numerator / denominator) * 100` (or raw ratio) for one period."""
    kwargs.setdefault("require_same_period", True)
    return calculate("ratio", [numerator, denominator], **kwargs)


def compute_sum(operands: list[FinancialOperand], **kwargs: Any) -> CalculationAudit:
    """Compute the exact Decimal sum across compatible operands."""
    kwargs.setdefault("require_same_period", True)
    return calculate("sum", operands, **kwargs)
