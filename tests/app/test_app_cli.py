"""Tests for the CLI entry point."""
import json

from langchain_core.messages import AIMessage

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
