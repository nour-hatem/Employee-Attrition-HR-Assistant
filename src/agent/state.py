"""Shared LangGraph state definition and initial state helper."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import add_messages
from src.ml.feature_extraction import parse_employee_message

MAX_ITERATIONS = 5


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    tool_results: Annotated[list[dict], operator.add]
    iteration_count: int
    employee_features: dict
    final_answer: str
    awaiting_user: bool


def create_initial_state(
    question: str, employee_features: dict | None = None
) -> AgentState:
    """Return an initial AgentState for a new user question."""
    return {
        "messages": [HumanMessage(content=question)],
        "tool_results": [],
        "iteration_count": 0,
        "employee_features": {**(employee_features or {}), **parse_employee_message(question)},
        "final_answer": "",
        "awaiting_user": False,
    }
