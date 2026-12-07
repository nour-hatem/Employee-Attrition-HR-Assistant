"""Tests for JSONL iteration logging in action_node."""
import json

from langchain_core.messages import AIMessage

from src.agent import nodes
from src.agent.graph import build_graph
from src.agent.state import create_initial_state
from tests.agent.test_agent_tools import SYNTHETIC_EMPLOYEE


def test_single_tool_call_logs_one_line_with_four_keys():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {"messages": [AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c1"}])]}
        return {"messages": [AIMessage(content="Done.")]}

    build_graph(decision_fn=scripted).invoke(
        create_initial_state("Check risk", employee_features=SYNTHETIC_EMPLOYEE)
    )

    lines = nodes.LOG_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert set(record.keys()) == {"iteration", "action", "tool_input", "tool_output"}
    assert record["iteration"] == 1
    assert record["action"] == "ml_prediction"
    assert record["tool_input"] == {}
    assert record["tool_output"]["success"] is True


def test_two_tool_calls_log_two_lines_with_sequential_iterations():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {"messages": [AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c1"}])]}
        if step["n"] == 2:
            return {"messages": [AIMessage(content="", tool_calls=[{"name": "ask_user", "args": {"question": "Age?", "missing_fields": ["Age"]}, "id": "c2"}])]}
        return {"messages": [AIMessage(content="Done.")]}

    build_graph(decision_fn=scripted).invoke(create_initial_state("Check risk", employee_features={}))

    records = [json.loads(line) for line in nodes.LOG_PATH.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert [r["iteration"] for r in records] == [1, 2]
    assert [r["action"] for r in records] == ["ml_prediction", "ask_user"]


def test_failed_tool_is_still_logged():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {"messages": [AIMessage(content="", tool_calls=[{"name": "vector_search", "args": {"query": "leave", "k": 0}, "id": "c1"}])]}
        return {"messages": [AIMessage(content="Done.")]}

    build_graph(decision_fn=scripted).invoke(create_initial_state("Policy?"))

    record = json.loads(nodes.LOG_PATH.read_text(encoding="utf-8").splitlines()[0])
    assert record["tool_output"]["success"] is False
    assert record["tool_output"]["error"]["code"] == "invalid_k"


def test_log_contains_no_employee_features_and_no_reasoning_key():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {"messages": [AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c1"}])]}
        return {"messages": [AIMessage(content="Done.")]}

    build_graph(decision_fn=scripted).invoke(
        create_initial_state("Check risk", employee_features=SYNTHETIC_EMPLOYEE)
    )

    raw_lines = nodes.LOG_PATH.read_text(encoding="utf-8").splitlines()
    for line in raw_lines:
        record = json.loads(line)
        assert "reasoning" not in record
        assert "MonthlyIncome" not in line
        assert "JobRole" not in line
