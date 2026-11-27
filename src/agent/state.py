"""Shared LangGraph state."""
from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    messages: list[Any]
    employee_id: str | None
    prediction_result: dict | None
    retrieved_documents: list[dict]
    graph_results: list[dict]
    tool_results: list[dict]
    iteration_count: int
    final_answer: str | None
