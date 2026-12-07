"""Shared pytest fixtures for agent tests."""
import pytest
from langchain_core.messages import AIMessage


class _DefaultFakeLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage("Fake grounded answer.")


@pytest.fixture(autouse=True)
def fake_nodes_llm(monkeypatch):
    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: _DefaultFakeLLM())


@pytest.fixture(autouse=True)
def temp_iteration_log(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.nodes.LOG_PATH", tmp_path / "agent_iterations.jsonl")
