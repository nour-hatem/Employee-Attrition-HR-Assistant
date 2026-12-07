"""Tests for required Cover Sheet scenarios not covered elsewhere."""
from langchain_core.messages import AIMessage, ToolMessage

from src.agent.graph import build_graph
from src.agent.nodes import RESPONSIBLE_USE_NOTE, SAMPLE_DATA_NOTE
from src.agent.state import create_initial_state
from tests.agent.test_agent_tools import SYNTHETIC_EMPLOYEE


class _FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.replies.pop(0)


def test_two_tool_question_with_scripted_llm(monkeypatch):
    fake = _FakeLLM(
        [
            AIMessage(content="", tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c1"}]),
            AIMessage(content="", tool_calls=[{"name": "vector_search", "args": {"query": "leave", "k": 2}, "id": "c2"}]),
            AIMessage(content=""),
            AIMessage("High risk; see leave policy."),
        ]
    )
    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: fake)
    monkeypatch.setattr(
        "src.agent.tools.search_hr_policies",
        lambda query, filters=None, k=3: {
            "success": True,
            "data": {"documents": [{"content": "Leave policy.", "source": "sample/leave.md", "metadata": {}}], "count": 1},
            "error": None,
        },
    )

    result = build_graph().invoke(create_initial_state("Check risk and leave policy.", SYNTHETIC_EMPLOYEE))

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert result["iteration_count"] == 2
    assert len(tool_messages) == 2
    assert [r["tool"] for r in result["tool_results"]] == ["ml_prediction", "vector_search"]
    assert result["final_answer"] == f"High risk; see leave policy.\n\n{RESPONSIBLE_USE_NOTE}\n{SAMPLE_DATA_NOTE}"
