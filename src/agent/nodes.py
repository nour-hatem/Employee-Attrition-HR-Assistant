"""LangGraph node implementations."""
import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from src.agent.llm import get_llm
from src.agent.state import MAX_ITERATIONS, AgentState
from src.agent.tools import error_response, run_ml_prediction, tools, tools_by_name

LOG_PATH = Path("logs/agent_iterations.jsonl")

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

    iteration = state["iteration_count"] + 1
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"iteration": iteration, "action": tool_name, "tool_input": args, "tool_output": result}) + "\n")

    return {
        "messages": tool_messages,
        "tool_results": [{"tool": tool_name, "args": args, "result": result}],
        "iteration_count": iteration,
        "awaiting_user": tool_name == "ask_user",
    }


GENERATION_PROMPT = (
    "You are the answer step of an HR assistant agent. Answer the user's latest question using only the tool results JSON you are given.\n"
    "- Never invent numbers, probabilities, policy details or source names.\n"
    "- If a tool failed (success false), say which tool, its error, and what could not be answered.\n"
    "- If the results do not fully answer the question, list what remains unresolved.\n"
    "- Earlier user messages may be old questions that were already answered. Only report unresolved parts of the user's current question.\n"
    "- If there are no tool results, say no HR data was checked.\n"
    "- Keep it short. Do not add disclaimers; they are added after your answer."
)
UNRESOLVED_NOTE = f"Note: the agent reached the limit of {MAX_ITERATIONS} actions before resolving this question."
RESPONSIBLE_USE_NOTE = "Responsible use: the attrition prediction is a risk signal, not a hiring, firing or promotion decision."
SAMPLE_DATA_NOTE = "Data note: the HR handbook content (Basecamp) is sample data."


def generation_node(state: AgentState) -> dict:
    user_text = "\n".join(
        m.content for m in state["messages"] if isinstance(m, HumanMessage)
    )
    results_json = json.dumps(state.get("tool_results", []), indent=2)
    prompt = (
        f"User messages (latest last):\n{user_text}\n\n"
        f"Tool results JSON:\n{results_json}"
    )
    try:
        reply = get_llm().invoke(
            [SystemMessage(GENERATION_PROMPT), HumanMessage(prompt)]
        )
        answer = reply.text
    except Exception:
        answer = "The answer model is unavailable."

    notes = []
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        notes.append(UNRESOLVED_NOTE)
    notes.extend([RESPONSIBLE_USE_NOTE, SAMPLE_DATA_NOTE])
    final = f"{answer}\n\n" + "\n".join(notes)
    return {"final_answer": final, "messages": [AIMessage(content=final)]}
