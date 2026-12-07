"""Smoke test for Google Gemini tool calling via get_llm()."""
import pytest
from langchain_core.tools import tool

from src.agent.llm import get_llm


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def test_gemini_tool_call_smoke():
    try:
        llm = get_llm()
    except ValueError as exc:
        pytest.skip(str(exc))

    try:
        response = llm.bind_tools([add]).invoke("What is 2 + 3?")
    except Exception as exc:
        pytest.skip(f"Gemini API unavailable: {type(exc).__name__}")

    tool_calls = getattr(response, "tool_calls", [])
    assert any(
        tc.get("name") == "add" and tc.get("args") == {"a": 2, "b": 3}
        for tc in tool_calls
    ), f"Expected add(a=2, b=3) tool call, got: {tool_calls}"
