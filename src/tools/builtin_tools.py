"""Safe starter tools registered with the assistant."""

import ast
import operator
import platform
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import psutil

from src.tools.registry import Tool

_BINARY_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _evaluate_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left, right = _evaluate_node(node.left), _evaluate_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent magnitude must not exceed 100")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        if abs(result) > 1e100:
            raise ValueError("Result magnitude is too large")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))
    raise ValueError("Only basic arithmetic expressions are allowed")


def calculate(arguments: dict[str, Any]) -> int | float:
    expression = arguments.get("expression")
    if not isinstance(expression, str) or not expression or len(expression) > 200:
        raise ValueError("expression must be a string of 1 to 200 characters")
    try:
        return _evaluate_node(ast.parse(expression, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Invalid arithmetic expression") from exc


def get_datetime(arguments: dict[str, Any]) -> str:
    timezone = arguments.get("timezone", "UTC")
    if not isinstance(timezone, str):
        raise ValueError("timezone must be a string")
    try:
        return datetime.now(ZoneInfo(timezone)).isoformat()
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown timezone: {timezone}") from exc


def get_system_info(_: dict[str, Any]) -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "operating_system": platform.system(),
        "platform_release": platform.release(),
        "cpu_count": psutil.cpu_count(),
        "memory_total_bytes": memory.total,
        "memory_available_bytes": memory.available,
    }


def datetime_tool() -> Tool:
    return Tool(
        name="datetime_tool",
        description="Get the current date and time in an IANA timezone.",
        parameters={
            "type": "object",
            "properties": {"timezone": {"type": "string", "default": "UTC"}},
            "additionalProperties": False,
        },
        handler=get_datetime,
    )


def calculator_tool() -> Tool:
    return Tool(
        name="calculator_tool",
        description="Evaluate basic arithmetic using numeric literals and operators.",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        handler=calculate,
    )


def system_info_tool() -> Tool:
    return Tool(
        name="system_info_tool",
        description="Get basic operating system, CPU, and memory status.",
        parameters={"type": "object", "properties": {}, "additionalProperties": False},
        handler=get_system_info,
    )
