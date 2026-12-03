"""Unit coverage for graph query validation and failure handling."""

from src.graph_db import queries
from src.graph_db.connection import GraphConnectionError


def test_unknown_question_type_returns_error():
    result = queries.query_hr_graph("delete_everything", {})
    assert result["success"] is False
    assert result["error"]["code"] == "invalid_question_type"


def test_missing_parameters_returns_error():
    result = queries.query_hr_graph("training_for_department", {})
    assert result["error"]["code"] == "invalid_parameters"


def test_empty_string_returns_error():
    result = queries.query_hr_graph("training_for_department", {"department": "  "})
    assert result["error"]["code"] == "invalid_parameters"


def test_wrong_parameter_types_return_error():
    for value in (None, 7, ["Engineering"], {"name": "Engineering"}):
        result = queries.query_hr_graph("training_for_department", {"department": value})
        assert result["error"]["code"] == "invalid_parameters"


def test_connection_failure_maps_to_graph_unavailable(monkeypatch):
    def fail_connection():
        raise GraphConnectionError("unreachable")

    monkeypatch.setattr(queries, "get_driver", fail_connection)
    result = queries.query_hr_graph("training_for_department", {"department": "Engineering"})
    assert result["success"] is False
    assert result["error"]["code"] == "graph_unavailable"
