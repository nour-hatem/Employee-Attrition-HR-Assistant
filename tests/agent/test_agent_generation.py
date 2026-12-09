"""Unit and smoke tests for generation_node."""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.graph import build_graph
from src.agent.nodes import (
    GENERATION_PROMPT,
    RESPONSIBLE_USE_NOTE,
    SAMPLE_DATA_NOTE,
    UNRESOLVED_NOTE,
    generation_node,
)
from src.agent.state import MAX_ITERATIONS, create_initial_state
from tests.agent.test_agent_tools import SYNTHETIC_EMPLOYEE


class _FakeLLM:
    def __init__(self, replies=None, exc=None):
        self.replies = list(replies or [])
        self.exc = exc
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return self.replies.pop(0)


def test_generation_node_success_results_and_notes(monkeypatch):
    fake = _FakeLLM(replies=[AIMessage("Risk is low (0.12).")])
    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: fake)
    state = {
        **create_initial_state("What is the risk?"),
        "tool_results": [
            {"tool": "ml_prediction", "args": {}, "result": {"success": True, "data": {"probability": 0.12}, "error": None}}
        ],
        "iteration_count": 1,
    }

    out = generation_node(state)

    assert out["final_answer"] == f"Risk is low (0.12).\n\n{RESPONSIBLE_USE_NOTE}\n{SAMPLE_DATA_NOTE}"
    assert UNRESOLVED_NOTE not in out["final_answer"]
    assert out["messages"][0].content == out["final_answer"]
    sent = fake.calls[0]
    assert isinstance(sent[0], SystemMessage) and sent[0].content == GENERATION_PROMPT
    assert isinstance(sent[1], HumanMessage) and '"probability": 0.12' in sent[1].content


def test_generation_node_passes_failed_result_json(monkeypatch):
    fake = _FakeLLM(replies=[AIMessage("vector_search failed.")])
    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: fake)
    state = {
        **create_initial_state("What is the leave policy?"),
        "tool_results": [
            {"tool": "vector_search", "args": {"query": "leave"}, "result": {"success": False, "data": None, "error": {"code": "retrieval_failed", "message": "down"}}}
        ],
        "iteration_count": 1,
    }

    generation_node(state)

    prompt_text = fake.calls[0][1].content
    assert '"success": false' in prompt_text
    assert "retrieval_failed" in prompt_text


def test_generation_node_reports_action_limit_without_claiming_incomplete():
    state = {
        **create_initial_state("Looping question"),
        "iteration_count": MAX_ITERATIONS,
    }

    out = generation_node(state)

    assert "before resolving" not in out["final_answer"]
    assert out["final_answer"] == (
        f"Fake grounded answer.\n\n{UNRESOLVED_NOTE}\n{RESPONSIBLE_USE_NOTE}\n{SAMPLE_DATA_NOTE}"
    )


def test_generation_node_handles_llm_exception(monkeypatch):
    fake = _FakeLLM(exc=RuntimeError("boom"))
    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: fake)

    out = generation_node(create_initial_state("Hi"))

    assert out["final_answer"] == (
        f"The answer model is unavailable.\n\n{RESPONSIBLE_USE_NOTE}\n{SAMPLE_DATA_NOTE}"
    )


def test_graph_smoke_with_scripted_llm(monkeypatch):
    fake = _FakeLLM(
        replies=[
            AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c1"}]),
            AIMessage(content=""),
            AIMessage("Fake grounded answer."),
        ]
    )
    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: fake)

    graph = build_graph()
    result = graph.invoke(create_initial_state("Check attrition risk.", SYNTHETIC_EMPLOYEE))

    assert result["iteration_count"] == 1
    assert result["tool_results"][0]["tool"] == "ml_prediction"
    assert result["tool_results"][0]["result"]["success"] is True
    assert result["final_answer"] == f"Fake grounded answer.\n\n{RESPONSIBLE_USE_NOTE}\n{SAMPLE_DATA_NOTE}"
    assert len(fake.calls) == 3
