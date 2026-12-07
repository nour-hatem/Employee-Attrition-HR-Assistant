"""LangGraph node implementations."""
import json

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from src.agent.llm import get_llm
from src.agent.state import AgentState
from src.agent.tools import error_response, run_ml_prediction, tools, tools_by_name

DECISION_PROMPT = (
    "You are the decision step of an HR assistant agent. Each turn, choose exactly one next action or stop.\n"
    "- ml_prediction: attrition risk of the current employee. Use it only when the question is about this employee's attrition risk. If its result has error code missing_features, call ask_user with the missing_fields from that result.\n"
    "- vector_search: HR policy and handbook text.\n"
    "- graph_search: relationships between roles, departments, benefits, training and policies.\n"
    "- ask_user: only when required information is missing.\n"
    "To stop, reply without calling a tool and without writing the answer; a separate step writes it.\n"
    "Use previous tool results (JSON with success, data, error) before choosing. Never repeat a call that already failed with the same arguments. Stop as soon as the results answer the question or no tool fits."
)


def decision_node(state: AgentState) -> dict:
    try:
        reply = (
            get_llm()
            .bind_tools(tools)
            .invoke([SystemMessage(DECISION_PROMPT)] + state["messages"])
        )
    except Exception:
        reply = AIMessage(content="The decision model is unavailable.")
    return {"messages": [reply]}


def action_node(state: AgentState) -> dict:
    """Execute the first allow-listed tool call and record structured results."""
    tool_calls = state["messages"][-1].tool_calls
    first_call = tool_calls[0]
    tool_name = first_call["name"]
    args = first_call["args"]

    tool = tools_by_name.get(tool_name)
    if tool is None:
        result = error_response("unknown_tool", "Unknown tool.")
    elif tool_name == "ml_prediction":
        result = run_ml_prediction(state["employee_features"])
    else:
        try:
            result = tool.invoke(args)
        except ValidationError:
            result = error_response("invalid_arguments", "Invalid tool arguments.")
        except Exception:
            result = error_response("tool_error", "Tool execution failed.")

    tool_messages = [
        ToolMessage(
            content=json.dumps(result),
            tool_call_id=first_call["id"],
            name=tool_name,
        )
    ]
    skipped = json.dumps(error_response("skipped", "Only one action per iteration."))
    for extra_call in tool_calls[1:]:
        tool_messages.append(
            ToolMessage(
                content=skipped,
                tool_call_id=extra_call["id"],
                name=extra_call["name"],
            )
        )

    return {
        "messages": tool_messages,
        "tool_results": [{"tool": tool_name, "args": args, "result": result}],
        "iteration_count": state["iteration_count"] + 1,
        "awaiting_user": tool_name == "ask_user",
    }


def generation_node(state: AgentState) -> dict:
    """Stub generation node: returns a deterministic answer mentioning tool_results count."""
    count = len(state.get("tool_results", []))
    answer = f"Stub answer based on {count} tool result(s)."
    return {
        "final_answer": answer,
        "messages": [AIMessage(content=answer)],
    }
