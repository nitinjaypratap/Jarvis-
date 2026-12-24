import pytest

from src.tools.builtin_tools import calculate, get_datetime, get_system_info
from src.tools.builtins import create_registry


def test_registry_contains_starter_tools() -> None:
    names = {schema["function"]["name"] for schema in create_registry().schemas()}
    assert names == {"datetime_tool", "calculator_tool", "system_info_tool"}


def test_calculator_supports_arithmetic() -> None:
    assert calculate({"expression": "(2 + 3) * 4"}) == 20
    assert calculate({"expression": "2 ** 3"}) == 8


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('id')", "2 ** 101", "1 / 0"],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(expression: str) -> None:
    with pytest.raises(ValueError):
        calculate({"expression": expression})


def test_datetime_tool_returns_requested_timezone() -> None:
    assert get_datetime({"timezone": "UTC"}).endswith("+00:00")
    with pytest.raises(ValueError, match="Unknown timezone"):
        get_datetime({"timezone": "Not/A_Timezone"})


def test_system_info_tool_reports_basic_status() -> None:
    info = get_system_info({})
    assert info["operating_system"]
    assert info["cpu_count"] is None or info["cpu_count"] > 0
    assert info["memory_total_bytes"] > 0


def test_registry_rejects_unknown_tool() -> None:
    with pytest.raises(KeyError, match="Unknown tool"):
        create_registry().execute("shell", {})
