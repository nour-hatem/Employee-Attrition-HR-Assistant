"""Behavior tests for pause/resume, iteration cap, and error recovery."""
from langchain_core.messages import AIMessage, HumanMessage

from src.agent.graph import build_graph
from src.agent.state import create_initial_state
from tests.agent.test_agent_tools import SYNTHETIC_EMPLOYEE


def test_missing_features_pause_and_continuation():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c1"}],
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
                                    "question": "Please provide employee features.",
                                    "missing_fields": ["Age"],
                                },
                                "id": "c2",
                            }
                        ],
                    )
                ]
            }
        if step["n"] == 3:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c3"}],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Done.")]}

    graph = build_graph(decision_fn=scripted)
    paused = graph.invoke(create_initial_state("Will this employee leave?"))

    assert paused["awaiting_user"] is True
    assert paused["final_answer"] == ""
    assert paused["iteration_count"] == 2

    resumed_input = {
        **paused,
        "employee_features": SYNTHETIC_EMPLOYEE,
        "messages": paused["messages"] + [HumanMessage(content="Provided features")],
        "awaiting_user": False,
    }
    resumed = graph.invoke(resumed_input)

    assert resumed["awaiting_user"] is False
    assert resumed["iteration_count"] == 3
    assert resumed["final_answer"] != ""
    assert resumed["tool_results"][-1]["result"]["success"] is True


def test_ask_user_as_fifth_action_routes_to_generation():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] < 5:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "ml_prediction",
                                "args": {},
                                "id": f"c{step['n']}",
                            }
                        ],
                    )
                ]
            }
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ask_user",
                            "args": {"question": "Q5"},
                            "id": "c5",
                        }
                    ],
                )
            ]
        }

    graph = build_graph(decision_fn=scripted)
    result = graph.invoke(create_initial_state("Loop to 5"))

    assert result["iteration_count"] == 5
    assert result["awaiting_user"] is True
    assert result["final_answer"] != ""


def test_unknown_tool_and_tool_error_finish_cleanly():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "nonexistent_tool", "args": {}, "id": "c1"}],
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
                                "args": {"query": "leave", "k": 0},
                                "id": "c2",
                            }
                        ],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Done.")]}

    graph = build_graph(decision_fn=scripted)
    result = graph.invoke(create_initial_state("Error recovery"))

    assert result["final_answer"] != ""
    assert result["tool_results"][0]["result"]["error"]["code"] == "unknown_tool"
    assert result["tool_results"][1]["result"]["error"]["code"] == "invalid_k"
