"""Unit tests for LangGraph state, routing, grounded generation, and graph loop."""
import json
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent.graph import build_graph
from src.agent.routing import route_after_action, route_after_decision
from src.agent.state import MAX_ITERATIONS, create_initial_state


def test_graph_compiles():
    graph = build_graph(decision_fn=lambda state: {"messages": [AIMessage(content="ok")]})
    assert hasattr(graph, "invoke")


def test_reducers_append_messages_and_accumulate_tool_results():
    calls = {"n": 0}

    def one_tool_then_done(state):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "fake_tool", "args": {"k": 1}, "id": "call_1"}],
                    )
                ]
            }
        return {"messages": [AIMessage(content="done")]}

    with patch(
        "src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")
    ):
        graph = build_graph(decision_fn=one_tool_then_done)
        result = graph.invoke(create_initial_state("hello"))

    assert isinstance(result["messages"][0], HumanMessage)
    assert len(result["messages"]) == 5  # Human + AI(tool) + Tool + AI(done) + AI(gen)
    assert len(result["tool_results"]) == 1


def test_decision_without_tool_call_goes_to_generation():
    with patch(
        "src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")
    ):
        graph = build_graph(
            decision_fn=lambda state: {"messages": [AIMessage(content="no tool")]}
        )
        result = graph.invoke(create_initial_state("What is the policy?"))

    assert result["iteration_count"] == 0
    assert result["tool_results"] == []
    assert "No supporting tool results were available" in result["final_answer"]
    assert isinstance(result["messages"][-1], AIMessage)
    assert result["messages"][-1].content == result["final_answer"]


def test_route_after_decision():
    with_tool = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": "fake_tool", "args": {}, "id": "call_1"}],
            )
        ]
    }
    without_tool = {"messages": [AIMessage(content="no tools")]}

    assert route_after_decision(with_tool) == "action_node"
    assert route_after_decision(without_tool) == "generation_node"


def test_route_after_action_thresholds():
    assert MAX_ITERATIONS == 5
    assert route_after_action({"iteration_count": 0}) == "decision_node"
    assert route_after_action({"iteration_count": 4}) == "decision_node"
    assert route_after_action({"iteration_count": 5}) == "generation_node"


def test_always_tool_decision_stops_at_max_iterations():
    requested_ids: list[str] = []

    def always_request_fake_tool(state):
        idx = len(requested_ids) + 1
        call_id_a = f"call_{idx}_a"
        call_id_b = f"call_{idx}_b"
        requested_ids.extend([call_id_a, call_id_b])
        return {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "fake_tool", "args": {"step": idx}, "id": call_id_a},
                        {"name": "fake_tool_extra", "args": {}, "id": call_id_b},
                    ],
                )
            ]
        }

    with patch(
        "src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")
    ):
        graph = build_graph(decision_fn=always_request_fake_tool)
        result = graph.invoke(create_initial_state("loop test"))

    assert result["iteration_count"] == 5
    assert len(result["tool_results"]) == 5
    assert "maximum agent iteration limit (5)" in result["final_answer"]

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == requested_ids
    assert any(
        json.loads(m.content)["error"]["code"] == "skipped" for m in tool_messages
    )
