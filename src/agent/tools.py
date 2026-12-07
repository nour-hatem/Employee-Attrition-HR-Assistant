"""Agent-callable tool wrappers for ML prediction, vector search, and graph search."""
from __future__ import annotations

from src.graph_db.connection import GraphConnectionError
from src.graph_db.queries import _is_graph_connectivity_error, query_hr_graph
from src.ml.predict import predict_attrition
from src.vector_db.retriever import search_hr_policies

__all__ = ["ml_prediction", "vector_search", "graph_search"]

_ENVELOPE_KEYS = {"success", "data", "error"}


def _wrap_result(result: object) -> dict:
    if isinstance(result, dict) and _ENVELOPE_KEYS.issubset(result.keys()):
        return result
    return {"success": True, "data": result, "error": None}


def _error_response(code: str, message: str) -> dict:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


def ml_prediction(employee: dict) -> dict:
    """Run attrition prediction for an employee feature dictionary."""
    try:
        return _wrap_result(predict_attrition(employee))
    except Exception:
        return _error_response("tool_error", "Prediction failed.")


def vector_search(query: str, k: int = 3, filters: dict | None = None) -> dict:
    """Search HR policy passages in the vector database."""
    try:
        return _wrap_result(search_hr_policies(query=query, filters=filters, k=k))
    except Exception:
        return _error_response("tool_error", "Policy search failed.")


def graph_search(question_type: str, parameters: dict | None = None) -> dict:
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
