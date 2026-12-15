"""CPU-only unit tests for E2 deterministic Decimal financial calculator."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal

import pytest

from src.finance.calculator import (
    FinancialOperand,
    calculate,
    compute_difference,
    compute_percentage_change,
    compute_ratio,
    compute_sum,
    compute_variance,
)
from src.finance.types import parse_signed_decimal


def _evidence_map() -> dict[str, dict]:
    return {
        "E1": {"source": "annual-audit", "page": 6, "route": "image"},
        "E2": {"source": "annual-audit", "page": 7, "route": "image"},
    }


def test_decimal_growth_and_shares_match_exact_rounding_and_audit_log() -> None:
    ev = _evidence_map()
    total_2023 = FinancialOperand("total_2023", "1000000", "PKR", "units", "2023", "E1")
    total_2024 = FinancialOperand("total_2024", "1803710", "PKR", "units", "2024", "E1")

    diff = compute_difference(total_2024, total_2023, evidence_map=ev, decimal_places=0)
    assert diff.ok is True
    assert diff.status == "computed"
    assert diff.result == "803710"
    assert diff.result_unit == "PKR (units)"
    assert diff.evidence_ids == ["E1"]
    assert diff.resolved_citations == [{"evidence_id": "E1", "source": "annual-audit", "page": 6}]

    pct = compute_percentage_change(total_2024, total_2023, evidence_map=ev, decimal_places=2)
    assert pct.ok is True
    assert pct.formula == "((total_2024 - total_2023) / total_2023) * 100"
    assert pct.substituted_formula == "((1803710 - 1000000) / 1000000) * 100"
    assert pct.result == "80.37"
    assert pct.result_unit == "%"
    assert pct.rounding == {"mode": ROUND_HALF_UP, "decimal_places": 2}

    projects = FinancialOperand("projects", "981300", "PKR", "units", "2024", "E1")
    operating = FinancialOperand("operating", "18700", "PKR", "units", "2024", "E2")
    total_exp = FinancialOperand("total_exp", "1000000", "PKR", "units", "2024", "E1")

    proj_share = compute_ratio(projects, total_exp, evidence_map=ev)
    op_share = compute_ratio(operating, total_exp, evidence_map=ev)
    assert proj_share.result == "98.13"
    assert op_share.result == "1.87"
    assert op_share.evidence_ids == ["E2", "E1"]
    assert len(op_share.resolved_citations) == 2


def test_accounting_parentheses_signed_variance_and_rounding_modes() -> None:
    actual = FinancialOperand("actual_2024", "(565)", "USD", "millions", "2024", "E1")
    budget = FinancialOperand("budget_2024", "1,000", "USD", "millions", "2024", "E1")

    variance = compute_variance(actual, budget, evidence_map=_evidence_map(), decimal_places=0)
    assert variance.ok is True
    assert variance.signed_inputs[0]["signed_decimal"] == "-565"
    assert variance.signed_inputs[1]["signed_decimal"] == "1000"
    assert variance.substituted_formula == "-565 - 1000"
    assert variance.result == "-1565"

    half_val = FinancialOperand("part", "1", "USD", "units", "2024", "E1")
    denom = FinancialOperand("whole", "200", "USD", "units", "2024", "E1")
    half_up = compute_ratio(half_val, denom, decimal_places=1, rounding=ROUND_HALF_UP)
    half_even = compute_ratio(
        FinancialOperand("part", "3", "USD", "units", "2024", "E1"),
        FinancialOperand("whole", "200", "USD", "units", "2024", "E1"),
        decimal_places=0,
        rounding=ROUND_HALF_EVEN,
    )
    assert half_up.result == "0.5"
    assert half_even.result == "2"


def test_rejects_missing_units_and_missing_or_unknown_evidence_ids() -> None:
    no_unit_a = FinancialOperand("a", "100", None, "millions", "2024", "E1")
    no_unit_b = FinancialOperand("b", "50", "USD", "", "2024", "")

    rejected = compute_difference(no_unit_a, no_unit_b, evidence_map=_evidence_map())
    codes = {err.code for err in rejected.errors}
    assert rejected.ok is False
    assert rejected.status == "rejected"
    assert rejected.result is None
    assert "MISSING_UNIT" in codes
    assert "MISSING_EVIDENCE_ID" in codes

    unknown_ev = FinancialOperand("a", "100", "USD", "millions", "2024", "E9")
    valid_ev = FinancialOperand("b", "50", "USD", "millions", "2024", "E1")
    rejected_unknown = compute_difference(unknown_ev, valid_ev, evidence_map=_evidence_map())
    assert "UNKNOWN_EVIDENCE_ID" in {err.code for err in rejected_unknown.errors}


def test_rejects_zero_denominator() -> None:
    num = FinancialOperand("services", "96169", "USD", "millions", "2024", "E1")
    zero_den = FinancialOperand("total", "0", "USD", "millions", "2024", "E1")

    ratio_res = compute_ratio(num, zero_den)
    pct_res = compute_percentage_change(num, zero_den)
    assert ratio_res.ok is False and ratio_res.errors[0].code == "ZERO_DENOMINATOR"
    assert pct_res.ok is False and pct_res.errors[0].code == "ZERO_DENOMINATOR"


def test_rejects_mismatched_and_missing_periods() -> None:
    op_2024 = FinancialOperand("rev_2024", "2800", "USD", "millions", "2024", "E1")
    op_2023 = FinancialOperand("rev_2023", "2500", "USD", "millions", "2023", "E2")

    ratio_mismatch = compute_ratio(op_2024, op_2023)
    assert ratio_mismatch.ok is False
    assert ratio_mismatch.errors[0].code == "PERIOD_MISMATCH"

    sum_mismatch = compute_sum([op_2024, op_2023])
    assert sum_mismatch.ok is False
    assert sum_mismatch.errors[0].code == "PERIOD_MISMATCH"

    missing_period = FinancialOperand("rev", "100", "USD", "millions", "", "E1")
    missing_err = compute_difference(op_2024, missing_period)
    assert "MISSING_PERIOD" in {err.code for err in missing_err.errors}


def test_rejects_currency_and_scale_mismatch_unless_normalize_scale_enabled() -> None:
    usd_m = FinancialOperand("a", "2", "USD", "millions", "2024", "E1")
    eur_m = FinancialOperand("b", "1", "EUR", "millions", "2024", "E1")
    cur_err = compute_sum([usd_m, eur_m])
    assert cur_err.ok is False
    assert cur_err.errors[0].code == "CURRENCY_MISMATCH"

    usd_k = FinancialOperand("b", "500", "USD", "thousands", "2024", "E2")
    rejected_scale = compute_sum([usd_m, usd_k])
    assert rejected_scale.ok is False
    assert rejected_scale.errors[0].code == "SCALE_MISMATCH"

    normalized_sum = compute_sum([usd_m, usd_k], normalize_scale=True, decimal_places=0)
    assert normalized_sum.ok is True
    assert normalized_sum.result == "2500"
    assert normalized_sum.result_unit == "USD (thousands)"
    assert normalized_sum.scale_conversions == [
        {
            "name": "a",
            "from_scale": "millions",
            "to_scale": "thousands",
            "factor": "1000",
            "original_value": "2",
            "converted_value": "2000",
        }
    ]


def test_rejects_float_and_bool_inputs_and_respects_disabled_toggle() -> None:
    float_op = FinancialOperand("a", 12.34, "USD", "millions", "2024", "E1")  # type: ignore[arg-type]
    bool_op = FinancialOperand("b", True, "USD", "millions", "2024", "E1")  # type: ignore[arg-type]
    res = calculate("difference", [float_op, bool_op])
    assert res.ok is False
    assert all(err.code == "INVALID_VALUE" for err in res.errors)

    dec_a = FinancialOperand("a", Decimal("100.10"), "USD", "units", "2024", "E1")
    dec_b = FinancialOperand("b", Decimal("0.20"), "USD", "units", "2024", "E1")
    disabled = compute_sum([dec_a, dec_b], enabled=False)
    assert disabled.enabled is False
    assert disabled.ok is None
    assert disabled.status == "disabled"
    assert disabled.result is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,000", Decimal("1000")),
        ("12,345", Decimal("12345")),
        ("1,234,567.89", Decimal("1234567.89")),
        ("1000", Decimal("1000")),
        ("0", Decimal("0")),
        ("0.25", Decimal("0.25")),
        ("(565)", Decimal("-565")),
        ("(1,000)", Decimal("-1000")),
        ("(1,234.56)", Decimal("-1234.56")),
        ("-1,000", Decimal("-1000")),
        ("+1,000", Decimal("1000")),
        ("\u22121,000", Decimal("-1000")),
    ],
)
def test_parse_signed_decimal_accepts_valid_english_grouping(
    raw: str, expected: Decimal
) -> None:
    assert parse_signed_decimal(raw) == expected


def test_parse_signed_decimal_accepts_percent_when_enabled() -> None:
    assert parse_signed_decimal("1,000.5%", allow_percent=True) == Decimal("1000.5")
    assert parse_signed_decimal("(12.5%)", allow_percent=True) == Decimal("-12.5")


@pytest.mark.parametrize(
    "malformed",
    [
        "1,2",
        "12,34",
        "1,23",
        "1234,567",
        "1,000,00",
        "1,000,",
        ",100",
        "1,,000",
        "1.2,3",
        "1,000.2,3",
        "1.000,50",
        "1 000",
        "1_000",
        "(-565)",
        "(+565)",
    ],
)
def test_parse_signed_decimal_rejects_malformed_grouping_and_alternative_formats(
    malformed: str,
) -> None:
    with pytest.raises(ValueError):
        parse_signed_decimal(malformed)


def test_calculator_produces_auditable_rejection_for_malformed_numeric_operands() -> None:
    ev = _evidence_map()
    bad_a = FinancialOperand("rev_2024", "1,2", "USD", "millions", "2024", "E1")
    bad_b = FinancialOperand("rev_2023", "12,34", "USD", "millions", "2023", "E2")

    diff = compute_difference(bad_a, bad_b, evidence_map=ev)
    assert diff.ok is False
    assert diff.status == "rejected"
    assert diff.result is None
    assert diff.unrounded_result is None
    assert diff.substituted_formula is None
    assert [err.code for err in diff.errors] == ["INVALID_VALUE", "INVALID_VALUE"]
    assert [err.operand_names for err in diff.errors] == [["rev_2024"], ["rev_2023"]]
    assert diff.signed_inputs[0]["raw_value"] == "1,2"
    assert diff.signed_inputs[0]["signed_decimal"] is None
    assert diff.signed_inputs[1]["raw_value"] == "12,34"
    assert diff.signed_inputs[1]["signed_decimal"] is None
    assert diff.evidence_ids == ["E1", "E2"]
    assert len(diff.resolved_citations) == 2

    alt_fmt = FinancialOperand("rev_eu", "1.000,50", "EUR", "millions", "2024", "E1")
    sum_res = compute_sum([alt_fmt])
    assert sum_res.ok is False
    assert sum_res.status == "rejected"
    assert sum_res.errors[0].code == "INVALID_VALUE"
