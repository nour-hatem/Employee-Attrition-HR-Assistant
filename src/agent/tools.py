"""Agent-callable tool wrappers and LangChain tool registrations."""
from __future__ import annotations

from langchain_core.tools import tool

from src.graph_db.connection import GraphConnectionError
from src.graph_db.queries import _is_graph_connectivity_error, query_hr_graph
from src.ml.predict import predict_attrition
from src.vector_db.retriever import search_hr_policies

__all__ = [
    "MAX_ITERATIONS",
    "ask_user",
    "get_available_tools",
    "graph_search",
    "ml_prediction",
    "run_graph_search",
    "run_ml_prediction",
    "run_vector_search",
    "tools",
    "tools_by_name",
    "vector_search",
]

MAX_ITERATIONS = 5
_ENVELOPE_KEYS = {"success", "data", "error"}


def _wrap_result(result: object) -> dict:
    if isinstance(result, dict) and _ENVELOPE_KEYS.issubset(result.keys()):
        return result
    return {"success": True, "data": result, "error": None}


def _error_response(code: str, message: str) -> dict:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


def run_ml_prediction(employee: dict) -> dict:
    """Run attrition prediction for an employee feature dictionary."""
    try:
        return _wrap_result(predict_attrition(employee))
    except Exception:
        return _error_response("tool_error", "Prediction failed.")


def run_vector_search(query: str, k: int = 3, filters: dict | None = None) -> dict:
    """Search HR policy passages in the vector database."""
    try:
        return _wrap_result(search_hr_policies(query=query, filters=filters, k=k))
    except Exception:
        return _error_response("tool_error", "Policy search failed.")


def run_graph_search(question_type: str, parameters: dict | None = None) -> dict:
    """Execute an approved, parameterized HR knowledge graph query."""
    try:
        return _wrap_result(
            query_hr_graph(question_type=question_type, parameters=parameters)
        )
    except GraphConnectionError:
        return _error_response("graph_unavailable", "The graph is unavailable.")
    except Exception as exc:
        if _is_graph_connectivity_error(exc):
            return _error_response("graph_unavailable", "The graph is unavailable.")
        return _error_response("tool_error", "Graph search failed.")


@tool
def ml_prediction() -> dict:
    """Predict attrition risk (label and probability) for the current employee.

    Use when the user asks about attrition risk for the employee whose features
    are already stored by the application. Takes no arguments; never ask the
    model to supply employee features. The probability is a risk signal, not a
    cause or employment decision. Read-only.
    """
    return _error_response(
        "tool_error", "Employee features come from the application state."
    )


@tool
def vector_search(query: str, k: int = 3) -> dict:
    """Search HR handbook and policy documents for benefits, policies, and retention rules.

    Use for policy wording or general HR guidance. Provide a non-empty query
    string and k >= 1 (default 3). Limitation: the corpus is sample data
    (Basecamp/37signals handbook), not the employer's real policy. Read-only.
    """
    return run_vector_search(query=query, k=k)


@tool
def graph_search(question_type: str, parameters: dict) -> dict:
    """Query roles, departments, benefits, training, and HR policies in the knowledge graph.

    Use for structured entity relationships. Allowed question_type(parameters):
    training_for_department(department), training_for_role(job_role),
    benefits_for_department(department), roles_in_department(department),
    policies_for_strategy(strategy), retention_resources_for_department(department),
    policies_for_department(department), policy_details(policy_id).
    Limitation: relationships such as SUPPORTS are synthetic/inferred. Read-only.
    """
    return run_graph_search(question_type=question_type, parameters=parameters)


@tool
def ask_user(question: str, missing_fields: list[str] = []) -> dict:
    """Ask the user for missing information, mainly missing employee features.

    Use only when required input is missing and cannot be obtained from tools.
    Provide a clear question and optional missing_fields names.
    Limitation: returns a prompt for user input and executes no action. Read-only.
    """
    return {
        "success": True,
        "data": {"question": question, "missing_fields": missing_fields},
        "error": None,
    }


tools = [ml_prediction, vector_search, graph_search, ask_user]
tools_by_name = {t.name: t for t in tools}


def get_available_tools(action_iteration: int) -> list:
    """Return all tools, excluding ask_user on or after the final iteration."""
    if action_iteration >= MAX_ITERATIONS - 1:
        return [ml_prediction, vector_search, graph_search]
    return list(tools)
