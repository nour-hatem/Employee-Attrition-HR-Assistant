"""CLI entry point for the HR assistant agent."""
import argparse
import json
from pathlib import Path

from langchain_core.messages import HumanMessage

from src.agent.graph import build_graph
from src.agent.state import create_initial_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--employee-json", default=None)
    args = parser.parse_args()

    employee_features = {}
    if args.employee_json:
        employee_features = json.loads(Path(args.employee_json).read_text(encoding="utf-8"))

    graph = build_graph()
    state = None

    while True:
        question = input("Question: ").strip()
        if question.lower() == "exit":
            break

        if state is None:
            state = create_initial_state(question, employee_features)
        else:
            state = {
                **state,
                "messages": state["messages"] + [HumanMessage(content=question)],
                "iteration_count": 0,
                "tool_results": [],
                "final_answer": "",
                "awaiting_user": False,
            }

        state = graph.invoke(state)
        while not state["final_answer"]:
            prompt = state["tool_results"][-1]["result"]["data"]["question"]
            print(prompt)
            reply = input("JSON> ")
            updated_features = state["employee_features"]
            try:
                parsed = json.loads(reply)
                if isinstance(parsed, dict):
                    updated_features = {**updated_features, **parsed}
            except json.JSONDecodeError:
                pass
            state = {
                **state,
                "messages": state["messages"] + [HumanMessage(content=reply)],
                "employee_features": updated_features,
                "awaiting_user": False,
            }
            state = graph.invoke(state)

        print(state["final_answer"])
        if state["tool_results"]:
            print("\nIteration log:")
            for i, r in enumerate(state["tool_results"], 1):
                print(json.dumps({"iteration": i, "action": r["tool"], "tool_input": r["args"], "tool_output": r["result"]}))


if __name__ == "__main__":
    main()
