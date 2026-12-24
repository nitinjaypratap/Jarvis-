import ast
import operator
from typing import Callable

from src.tools.registry import Tool

_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def evaluate(expression: str) -> float | int:
    if not expression or len(expression) > 200:
        raise ValueError("Expression must contain 1 to 200 characters")

    def visit(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent magnitude must not exceed 100")
            value = _BINARY[type(node.op)](left, right)
            if abs(value) > 1e100:
                raise ValueError("Result magnitude is too large")
            return value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](visit(node.operand))
        raise ValueError("Only basic arithmetic expressions are allowed")

    try:
        return visit(ast.parse(expression, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Invalid arithmetic expression: {exc}") from exc


def calculate(arguments: dict[str, object]) -> float | int:
    expression = arguments.get("expression")
    if not isinstance(expression, str):
        raise ValueError("expression must be a string")
    return evaluate(expression)


def create_tool() -> Tool:
    return Tool(
        name="calculator_tool",
        description="Evaluate basic arithmetic. Accepts only numeric literals and operators.",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        handler=calculate,
    )
