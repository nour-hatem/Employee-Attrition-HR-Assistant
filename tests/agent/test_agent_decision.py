"""Unit tests for decision_node with a fake LLM."""
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.nodes import DECISION_PROMPT, decision_node
from src.agent.state import create_initial_state


class _FakeLLM:
    def __init__(self, reply=None, exc=None):
        self.reply = reply
        self.exc = exc
        self.last_messages = None
        self.bound_tools = None

    def bind_tools(self, bound_tools):
        self.bound_tools = bound_tools
        return self

    def invoke(self, messages):
        self.last_messages = messages
        if self.exc is not None:
            raise self.exc
        return self.reply


def test_decision_node_returns_tool_call_and_prepends_system_prompt():
    expected = AIMessage(
        content="",
        tool_calls=[{"name": "vector_search", "args": {"query": "pto"}, "id": "c1"}],
    )
    fake = _FakeLLM(reply=expected)
    state = create_initial_state("What is PTO?")

    with patch("src.agent.nodes.get_llm", return_value=fake):
        out = decision_node(state)

    assert out == {"messages": [expected]}
    assert isinstance(fake.last_messages[0], SystemMessage)
    assert fake.last_messages[0].content == DECISION_PROMPT
    assert isinstance(fake.last_messages[1], HumanMessage)


def test_decision_node_returns_no_tool_reply():
    expected = AIMessage(content="Ready to answer.")
    fake = _FakeLLM(reply=expected)

    with patch("src.agent.nodes.get_llm", return_value=fake):
        out = decision_node(create_initial_state("Hi"))

    assert out == {"messages": [expected]}


def test_invalid_prediction_does_not_prompt_for_missing_record():
    state = create_initial_state("What is this employee's risk?")
    state["tool_results"] = [{
        "tool": "ml_prediction", "args": {},
        "result": {"success": False, "data": None, "error": {"code": "invalid_features"}},
    }]
    ask = AIMessage(content="", tool_calls=[
        {"name": "ask_user", "args": {"question": "Provide the record."}, "id": "c2"}
    ])
    with patch("src.agent.nodes.get_llm", return_value=_FakeLLM(reply=ask)):
        reply = decision_node(state)["messages"][0]

    assert reply.tool_calls == []


def test_decision_node_handles_llm_exception_without_leaking_error():
    fake = _FakeLLM(exc=RuntimeError("SECRET_API_KEY_LEAK"))

    with patch("src.agent.nodes.get_llm", return_value=fake):
        out = decision_node(create_initial_state("Hi"))

    msg = out["messages"][0]
    assert isinstance(msg, AIMessage)
    assert msg.tool_calls == []
    assert msg.content == "The decision model is unavailable."
    assert "SECRET_API_KEY_LEAK" not in msg.content
