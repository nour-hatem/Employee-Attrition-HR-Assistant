"""CLI entry point for the HR assistant agent."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src.agent.graph import build_graph
from src.app.chat_service import extract_ask_user_prompt, run_agent_turn


def _coerce_scalar(raw: str) -> Any:
    text = raw.strip()
    if text.isdigit() or (text.startswith("-") and text[1:].isdigit()):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _parse_feature_reply(reply: str) -> dict[str, Any] | None:
    """Parse either a JSON object or comma-separated Key=Value pairs."""
    stripped = reply.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    if "=" in stripped:
        parsed_pairs: dict[str, Any] = {}
        for part in stripped.split(","):
            if "=" not in part:
                return None
            key, val = part.split("=", 1)
            key = key.strip()
            if not key:
                return None
            parsed_pairs[key] = _coerce_scalar(val)
        return parsed_pairs or None

    return None


def _load_employee_json(path_str: str | None) -> dict[str, Any]:
    if not path_str:
        return {}
    path = Path(path_str)
    if not path.is_file():
        print(f"Error: employee JSON file not found: {path}", file=sys.stderr)
        raise SystemExit(1)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Error: invalid JSON in {path}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if not isinstance(data, dict):
        print(f"Error: employee JSON in {path} must be a JSON object.", file=sys.stderr)
        raise SystemExit(1)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--employee-json", default=None)
    args = parser.parse_args()

    employee_features = _load_employee_json(args.employee_json)
    graph = build_graph()
    state = None

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        state = run_agent_turn(
            question=question,
            employee_features=employee_features if state is None else None,
            state=state,
            graph=graph,
        )

        cancelled = False
        while state.get("awaiting_user") and not state.get("final_answer"):
            follow_up = extract_ask_user_prompt(state.get("tool_results", []))
            prompt_text = (
                follow_up["question"]
                if follow_up
                else "Please provide the requested information:"
            )
            missing_fields = follow_up.get("missing_fields", []) if follow_up else []
            print(prompt_text)
            if missing_fields:
                print(f"Missing fields: {', '.join(missing_fields)}")

            try:
                reply = input("Reply (JSON or Key=Value, or 'cancel')> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                cancelled = True
                break

            if reply.lower() == "cancel":
                state = {**state, "awaiting_user": False}
                cancelled = True
                print("Cancelled follow-up for this question.")
                break

            parsed_features = _parse_feature_reply(reply)
            if parsed_features is None and missing_fields:
                print("Notice: input was not JSON or Key=Value; forwarding reply as plain text.")

            state = run_agent_turn(
                question=reply,
                employee_features=parsed_features,
                state=state,
                graph=graph,
            )

        if not cancelled and state.get("final_answer"):
            print(state["final_answer"])
            print()


if __name__ == "__main__":
    main()
