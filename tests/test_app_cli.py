"""Tests for the CLI entry point."""
import json
from unittest.mock import patch

import pytest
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

    with patch("src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")):
        cli.main()
    out = capsys.readouterr().out
    assert "No supporting tool results were available" in out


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

    with patch("src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")):
        cli.main()
    out = capsys.readouterr().out
    assert "Provide employee JSON." in out
    assert "Missing fields: Age" in out
    assert "Attrition Risk Signal" in out


def test_cli_handles_eof_and_malformed_json_notice(monkeypatch, capsys):
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "ask_user",
                                "args": {
                                    "question": "Provide Age.",
                                    "missing_fields": ["Age"],
                                },
                                "id": "c1",
                            }
                        ],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Done.")]}

    def fake_input(prompt=""):
        if step["n"] == 0:
            return "Check risk"
        if step["n"] == 1:
            step["n"] = 2
            return "not-json-at-all"
        raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("sys.argv", ["cli"])
    monkeypatch.setattr(cli, "build_graph", lambda: build_graph(decision_fn=scripted))

    with patch("src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")):
        cli.main()
    out = capsys.readouterr().out
    assert "forwarding reply as plain text" in out


def test_cli_invalid_employee_json_exits_cleanly(tmp_path, monkeypatch, capsys):
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["cli", "--employee-json", str(bad_file)])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    assert "invalid JSON" in capsys.readouterr().err
