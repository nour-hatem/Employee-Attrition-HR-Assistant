"""Tests for the CLI entry point."""
import json

from langchain_core.messages import AIMessage

from src.agent.graph import build_graph
from src.app import cli
from tests.test_agent_tools import SYNTHETIC_EMPLOYEE


def test_cli_direct_answer(monkeypatch, capsys):
    def scripted(state):
        return {"messages": [AIMessage(content="Done.")]}

    inputs = iter(["What is the policy?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    monkeypatch.setattr("sys.argv", ["cli"])
    monkeypatch.setattr(cli, "build_graph", lambda: build_graph(decision_fn=scripted))

    cli.main()
    out = capsys.readouterr().out
    assert "Stub answer based on 0 tool result(s)." in out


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
    assert "Stub answer based on 3 tool result(s)." in out
