"""Safe AST arithmetic evaluator and numeric value formatting."""

from __future__ import annotations

import ast
from typing import Callable

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


def safe_eval_arithmetic(expr: str, variables: dict[str, float]) -> float:
    """Safely evaluate basic arithmetic (+, -, *, /) over named numeric inputs via AST."""
    if not expr or not expr.strip():
        raise ValueError("Empty arithmetic expression")
    tree = ast.parse(expr.strip(), mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported constant: {node.value!r}")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"Unknown variable: {node.id}")
            return float(variables[node.id])
        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_BIN_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0.0:
                raise ValueError("Division by zero")
            return op_fn(left, right)
        raise ValueError(f"Disallowed AST node: {type(node.node if hasattr(node, 'node') else node).__name__}")

    return _eval(tree)


def format_calc_value(value: float, unit: str) -> str:
    """Format a computed numeric value cleanly according to its unit string."""
    unit_clean = unit.strip()
    if "%" in unit_clean or "percent" in unit_clean.casefold():
        return f"{value:.2f}%"
    if abs(value - round(value)) < 1e-6:
        num_str = f"{int(round(value)):,}"
    else:
        num_str = f"{value:,.2f}"
    return f"{num_str} {unit_clean}".strip() if unit_clean else num_str
