"""Tests for Milestone 3 real tool execution in action_node and tool contracts."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.agent.graph import build_graph
from src.agent.state import create_initial_state
from src.agent.tools import graph_search, run_ml_prediction, vector_search
from tests.agent.test_agent_tools import SYNTHETIC_EMPLOYEE

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_run_ml_prediction_complete_and_empty_features():
    valid = run_ml_prediction(SYNTHETIC_EMPLOYEE)
    assert valid["success"] is True
    assert set(valid["data"].keys()) == {"attrition", "probability"}
    assert valid["error"] is None

    empty = run_ml_prediction({})
    assert empty["success"] is False
    assert empty["data"] is None
    assert empty["error"]["code"] == "missing_features"
    assert len(empty["error"]["missing_fields"]) > 0


def test_vector_search_invalid_and_sanitized_failure():
    empty_q = vector_search.invoke({"query": "   ", "k": 2})
    assert empty_q["success"] is False
    assert empty_q["error"]["code"] == "empty_query"

    bad_k = vector_search.invoke({"query": "leave", "k": 0})
    assert bad_k["success"] is False
    assert bad_k["error"]["code"] == "invalid_k"

    leaked = {
        "success": False,
        "data": None,
        "error": {"code": "retrieval_failed", "message": "INTERNAL_SECRET_TRACE"},
    }
    with patch("src.agent.tools.search_hr_policies", return_value=leaked):
        res = vector_search.invoke({"query": "leave", "k": 2})
    assert res == {
        "success": False,
        "data": None,
        "error": {"code": "retrieval_failed", "message": "Policy search failed."},
    }


def test_graph_search_invalid_inputs():
    bad_type = graph_search.invoke({"question_type": "unknown_q", "parameters": {}})
    assert bad_type["success"] is False
    assert bad_type["error"]["code"] == "invalid_question_type"

    bad_params = graph_search.invoke(
        {"question_type": "roles_in_department", "parameters": {}}
    )
    assert bad_params["success"] is False
    assert bad_params["error"]["code"] == "invalid_parameters"


def test_graph_search_live_valid():
    if not (PROJECT_ROOT / ".env").exists():
        pytest.skip(".env file is absent")
    live = graph_search.invoke(
        {"question_type": "roles_in_department", "parameters": {"department": "sales"}}
    )
    if not live["success"] and live["error"]["code"] == "graph_unavailable":
        pytest.skip("Neo4j is unavailable")
    assert live["success"] is True
    assert "results" in live["data"]


def test_agent_one_tool_ml_prediction_from_state():
    step = {"n": 0}

    def scripted_decision(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "ml_prediction", "args": {}, "id": "call_ml_1"}
                        ],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Done.")]}

    graph = build_graph(decision_fn=scripted_decision)
    result = graph.invoke(
        create_initial_state(
            "Will this employee leave?", employee_features=SYNTHETIC_EMPLOYEE
        )
    )

    assert result["iteration_count"] == 1
    assert len(result["tool_results"]) == 1
    entry = result["tool_results"][0]
    assert entry["tool"] == "ml_prediction"
    assert entry["args"] == {}
    assert entry["result"]["success"] is True

    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_call_id == "call_ml_1"
    assert json.loads(tool_msgs[0].content) == entry["result"]


def test_agent_two_tool_sequence():
    step = {"n": 0}

    def scripted_decision(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "ml_prediction", "args": {}, "id": "call_1"}
                        ],
                    )
                ]
            }
        if step["n"] == 2:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "ask_user",
                                "args": {
                                    "question": "Please provide Age.",
                                    "missing_fields": ["Age"],
                                },
                                "id": "call_2",
                            }
                        ],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Finished.")]}

    graph = build_graph(decision_fn=scripted_decision)
    result = graph.invoke(create_initial_state("Check risk", employee_features={}))

    assert result["iteration_count"] == 2
    assert len(result["tool_results"]) == 2
    assert result["tool_results"][0]["result"]["error"]["code"] == "missing_features"
    assert result["tool_results"][1]["result"]["success"] is True

    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["call_1", "call_2"]


def test_agent_unknown_tool_and_invalid_arguments_finish_cleanly():
    step = {"n": 0}

    def scripted_decision(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "unknown_tool_xyz", "args": {}, "id": "call_unk"}
                        ],
                    )
                ]
            }
        if step["n"] == 2:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "vector_search",
                                "args": {"k": "not-an-int"},
                                "id": "call_bad_args",
                            }
                        ],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Recovered.")]}

    graph = build_graph(decision_fn=scripted_decision)
    result = graph.invoke(create_initial_state("Test errors"))

    assert result["iteration_count"] == 2
    assert result["tool_results"][0]["result"]["error"] == {
        "code": "unknown_tool",
        "message": "Unknown tool.",
    }
    assert result["tool_results"][1]["result"]["error"]["code"] == "invalid_arguments"
    assert "not-an-int" not in json.dumps(result["tool_results"][1]["result"])

    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_msgs] == ["call_unk", "call_bad_args"]
    assert json.loads(tool_msgs[0].content)["error"] == {
        "code": "unknown_tool",
        "message": "Unknown tool.",
    }
    assert json.loads(tool_msgs[1].content)["error"]["code"] == "invalid_arguments"
    assert "not-an-int" not in tool_msgs[1].content


def test_action_node_ml_prediction_uses_llm_fallback_and_updates_features(monkeypatch):
    from src.agent.nodes import action_node

    partial_features = {k: v for k, v in SYNTHETIC_EMPLOYEE.items() if k not in {"MonthlyIncome", "Department"}}

    class _ExtractorFakeLLM:
        def invoke(self, messages):
            return AIMessage(content='```json\n{"MonthlyIncome": 5993, "Department": "sales"}\n```')

    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: _ExtractorFakeLLM())

    state = create_initial_state(
        "What is the attrition risk? Income is 5993 and dept is Sales.",
        employee_features=partial_features,
    )
    # Remove MonthlyIncome/Department if regex picked any up so action_node exercises the LLM fallback.
    state["employee_features"] = dict(partial_features)
    state["messages"].append(
        AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "call_ml_fallback"}])
    )

    update = action_node(state)
    tool_result = update["tool_results"][0]["result"]
    assert tool_result["success"] is True
    assert update["employee_features"]["MonthlyIncome"] == 5993
    assert update["employee_features"]["Department"] == "Sales"


def test_action_node_ml_prediction_reduces_missing_fields_after_partial_llm_extraction(monkeypatch):
    from src.agent.nodes import action_node

    partial_features = {k: v for k, v in SYNTHETIC_EMPLOYEE.items() if k not in {"MonthlyIncome", "Department"}}

    class _PartialExtractorFakeLLM:
        def invoke(self, messages):
            return AIMessage(content='{"MonthlyIncome": 5993}')

    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: _PartialExtractorFakeLLM())

    state = create_initial_state("Check risk.", employee_features=partial_features)
    state["employee_features"] = dict(partial_features)
    state["messages"].append(
        AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "call_ml_partial"}])
    )

    update = action_node(state)
    tool_result = update["tool_results"][0]["result"]
    assert tool_result["success"] is False
    assert tool_result["error"]["code"] == "missing_features"
    assert tool_result["error"]["missing_fields"] == ["Department"]
    assert update["employee_features"]["MonthlyIncome"] == 5993


def test_action_node_natural_language_prompt_succeeds_with_defaults():
    from src.agent.nodes import action_node

    prompt = (
        "What is the attrition risk for a 26-year-old single female laboratory technician "
        "in Research & Development earning $2,450/month who works overtime, travels frequently, "
        "has work-life balance 1, and has 1 year at the company?"
    )
    state = create_initial_state(prompt)
    state["messages"].append(
        AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "call_ml_nl"}])
    )

    update = action_node(state)
    tool_result = update["tool_results"][0]["result"]
    assert tool_result["success"] is True
    assert tool_result["data"]["attrition"] in {"Yes", "No"}
    assert isinstance(tool_result["data"]["probability"], float)
    assert "defaulted_fields" in tool_result["data"]
    assert len(tool_result["data"]["defaulted_fields"]) == 20
    assert len(update["employee_features"]) == 10
    assert "DailyRate" not in update["employee_features"]
