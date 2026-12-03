"""CLI tests for argument handling and structured output."""

import json

import pytest

from src.graph_db import cli
from src.graph_db.connection import GraphConnectionError, close_driver, get_driver
from src.graph_db.seed import seed_database


def _printed_json(capsys):
    return json.loads(capsys.readouterr().out)


def test_list_uses_question_type_registry(monkeypatch, capsys):
    expected = {
        "training_for_department": {
            "required_params": ["department"],
            "description": "Question from registry.",
        }
    }
    monkeypatch.setattr(cli, "list_question_types", lambda: expected)
    monkeypatch.setattr(cli, "query_hr_graph", lambda *_args: pytest.fail("list must not query Neo4j"))

    assert cli.main(["--list"]) == 0
    assert _printed_json(capsys) == expected


def test_arguments_are_passed_to_query_tool(monkeypatch, capsys):
    calls = []
    result = {"success": True, "data": {"results": []}, "error": None}
    monkeypatch.setattr(cli, "query_hr_graph", lambda *args: calls.append(args) or result)

    assert cli.main(["training_for_department", "--param", "department=Designers", "--param", "extra=a=b"]) == 2
    assert _printed_json(capsys)["error"]["code"] == "invalid_parameters"
    assert calls == []

    assert cli.main(["training_for_department", "--param", "department=Designers"]) == 0
    assert calls == [("training_for_department", {"department": "Designers"})]
    assert _printed_json(capsys) == result


def test_malformed_arguments_print_structured_error_without_traceback(capsys):
    assert cli.main(["training_for_department", "--param", "department"]) == 2
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["success"] is False
    assert result["error"]["code"] == "invalid_parameters"
    assert "Traceback" not in output


def test_unknown_cli_option_prints_structured_error(capsys):
    assert cli.main(["training_for_department", "--unexpected"]) == 2
    result = _printed_json(capsys)
    assert result["error"]["code"] == "invalid_parameters"


def test_query_error_is_printed_and_returns_nonzero(monkeypatch, capsys):
    result = {
        "success": False,
        "data": None,
        "error": {"code": "invalid_question_type", "message": "Unsupported question."},
    }
    monkeypatch.setattr(cli, "query_hr_graph", lambda *_args: result)

    assert cli.main(["unknown_type"]) == 1
    assert _printed_json(capsys) == result


def test_unexpected_query_exception_does_not_print_traceback(monkeypatch, capsys):
    def fail_query(*_args):
        raise RuntimeError("internal details")

    monkeypatch.setattr(cli, "query_hr_graph", fail_query)
    assert cli.main(["training_for_department", "--param", "department=Designers"]) == 1
    output = capsys.readouterr().out
    result = json.loads(output)
    assert result["error"]["code"] == "query_failed"
    assert "Traceback" not in output
    assert "internal details" not in output


@pytest.mark.integration
def test_cli_executes_a_query_against_live_graph(capsys):
    try:
        driver = get_driver()
    except GraphConnectionError as exc:
        pytest.skip(f"Neo4j is unreachable: {exc}")
    try:
        seed_database(driver)
    finally:
        close_driver(driver)

    assert cli.main(["roles_in_department", "--param", "department=QA"]) == 0
    result = _printed_json(capsys)
    assert result["success"] is True
    assert {row["entity"] for row in result["data"]["results"]} == {
        "Senior QA Tester (L3)",
        "Lead QA Tester (L4)",
    }
