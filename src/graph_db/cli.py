"""Manual command-line interface for the registered HR graph queries."""

import argparse
import json

from src.graph_db.queries import list_question_types, query_hr_graph


class _ArgumentError(Exception):
    """Raised for command-line syntax errors that need JSON output."""


class _JSONArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise _ArgumentError(message)


def _error(code: str, message: str) -> dict:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


def _parse_parameters(items: list[str]) -> tuple[dict | None, str | None]:
    parameters = {}
    for item in items:
        if "=" not in item:
            return None, "Each --param must use key=value syntax."
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            return None, "Parameter keys must not be empty."
        if key in parameters:
            return None, f"Parameter '{key}' was provided more than once."
        parameters[key] = value
    return parameters, None


def _print_json(value: dict) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    """Run one registered graph query or list the available question types."""
    parser = _JSONArgumentParser(
        description="Run a registered HR graph question.",
        allow_abbrev=False,
    )
    parser.add_argument("question_type", nargs="?", help="Question type from the graph query registry.")
    parser.add_argument("--param", action="append", default=[], metavar="key=value")
    parser.add_argument("--list", action="store_true", help="List registered question types and parameters.")

    try:
        arguments = parser.parse_args(argv)
    except _ArgumentError as exc:
        _print_json(_error("invalid_parameters", str(exc)))
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)
    except Exception:
        _print_json(_error("invalid_parameters", "The command-line arguments could not be parsed."))
        return 2

    if arguments.list:
        if arguments.question_type is not None or arguments.param:
            _print_json(_error("invalid_parameters", "--list cannot be combined with a question or parameters."))
            return 2
        try:
            _print_json(list_question_types())
            return 0
        except Exception:
            _print_json(_error("query_failed", "The graph question list could not be generated."))
            return 1

    parameters, parse_error = _parse_parameters(arguments.param)
    if parse_error:
        _print_json(_error("invalid_parameters", parse_error))
        return 2

    try:
        question_types = list_question_types()
    except Exception:
        _print_json(_error("query_failed", "The graph question list could not be generated."))
        return 1
    if arguments.question_type in question_types:
        required = set(question_types[arguments.question_type]["required_params"])
        unexpected = set(parameters) - required
        if unexpected:
            _print_json(_error("invalid_parameters", "Unknown parameter key(s): " + ", ".join(sorted(unexpected))))
            return 2

    try:
        result = query_hr_graph(arguments.question_type or "", parameters)
        _print_json(result)
        return 0 if result.get("success") is True else 1
    except Exception:
        _print_json(_error("query_failed", "The graph query could not be completed."))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
