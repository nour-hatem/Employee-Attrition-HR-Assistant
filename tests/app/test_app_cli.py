"""Tests for the CLI entry point."""
import json

from langchain_core.messages import AIMessage, HumanMessage

from src.agent.graph import build_graph
from src.agent.nodes import RESPONSIBLE_USE_NOTE, SAMPLE_DATA_NOTE
from src.app import cli
from tests.agent.test_agent_tools import SYNTHETIC_EMPLOYEE


def test_cli_direct_answer(monkeypatch, capsys):
    def scripted(state):
        return {"messages": [AIMessage(content="Done.")]}

    inputs = iter(["What is the policy?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    monkeypatch.setattr("sys.argv", ["cli"])
    monkeypatch.setattr(cli, "build_graph", lambda: build_graph(decision_fn=scripted))

    cli.main()
    out = capsys.readouterr().out
    assert "Fake grounded answer." in out
    assert RESPONSIBLE_USE_NOTE in out
    assert SAMPLE_DATA_NOTE in out


def test_cli_ask_user_pause_and_json_reply(monkeypatch, capsys):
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
                                    "question": "Provide employee JSON.",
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

    inputs = iter(["Check attrition risk", json.dumps(SYNTHETIC_EMPLOYEE), "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    monkeypatch.setattr("sys.argv", ["cli"])
    monkeypatch.setattr(cli, "build_graph", lambda: build_graph(decision_fn=scripted))

    cli.main()
    out = capsys.readouterr().out
    assert "Provide employee JSON." in out
    assert "Fake grounded answer." in out
    assert RESPONSIBLE_USE_NOTE in out
    assert SAMPLE_DATA_NOTE in out


def test_cli_one_tool_prints_iteration_log(monkeypatch, capsys):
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
        return {"messages": [AIMessage(content="Done.")]}

    inputs = iter(["Check attrition risk", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    monkeypatch.setattr("sys.argv", ["cli"])
    monkeypatch.setattr(cli, "build_graph", lambda: build_graph(decision_fn=scripted))

    cli.main()
    out = capsys.readouterr().out
    assert "Iteration log:" in out
    log_line = out.split("Iteration log:\n", 1)[1].splitlines()[0]
    entry = json.loads(log_line)
    assert set(entry.keys()) == {"iteration", "action", "tool_input", "tool_output"}
    assert entry["iteration"] == 1
    assert entry["action"] == "ml_prediction"


def test_cli_no_tool_omits_iteration_log(monkeypatch, capsys):
    def scripted(state):
        return {"messages": [AIMessage(content="Done.")]}

    inputs = iter(["What is the policy?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    monkeypatch.setattr("sys.argv", ["cli"])
    monkeypatch.setattr(cli, "build_graph", lambda: build_graph(decision_fn=scripted))

    cli.main()
    out = capsys.readouterr().out
    assert "Iteration log:" not in out


class _FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_cli_second_question_drops_first_question(monkeypatch):
    fake = _FakeLLM(
        [
            AIMessage(content=""),
            AIMessage("Answer 1."),
            AIMessage(content=""),
            AIMessage("Answer 2."),
        ]
    )
    monkeypatch.setattr("src.agent.nodes.get_llm", lambda: fake)
    inputs = iter(["first question text", "second question text", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    monkeypatch.setattr("sys.argv", ["cli"])

    cli.main()

    gen_human = fake.calls[3][1]
    assert isinstance(gen_human, HumanMessage)
    assert "second question text" in gen_human.content
    assert "first question text" not in gen_human.content
