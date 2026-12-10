"""LangGraph node implementations."""
import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from src.agent.llm import get_llm
from src.agent.state import MAX_ITERATIONS, AgentState
from src.agent.tools import error_response, run_ml_prediction, tools, tools_by_name
from src.ml.feature_extraction import extract_employee_features_with_llm

LOG_PATH = Path("logs/agent_iterations.jsonl")

DECISION_PROMPT = (
    "You are the decision step of an HR assistant agent. Each turn, choose exactly one next action or stop.\n"
    "- ml_prediction: attrition risk of the current employee. Always call ml_prediction FIRST for attrition-risk questions (employee features may already be loaded in application state). Only call ask_user AFTER ml_prediction returns error code missing_features.\n"
    "- vector_search: HR policy and handbook text. If a retrieved document includes a policy_id (e.g. RAG-37S-###), you can pass it to graph_search(question_type='policy_details', parameters={'policy_id': ...}) to inspect linked benefits and retention strategies.\n"
    "- graph_search: relationships between roles, departments, benefits, training and policies.\n"
    "- ask_user: ONLY when a tool returned missing_features or when a specific lookup genuinely cannot proceed without clarification. When ml_prediction returns error.code == 'missing_features', you MUST pass EVERY field from error.missing_fields in ask_user's missing_fields argument and ask the user for ALL of them—never omit a field from error.missing_fields just because it appeared in earlier prose, since ml_prediction reads only state['employee_features']. NEVER call ask_user for greetings, small talk, or general questions (like 'hi' or 'what can you do?')—for those, stop immediately without calling any tool.\n"
    "For HR policy, handbook, department, role, benefit, or training questions, call vector_search or graph_search directly instead of ask_user.\n"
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
    results = state.get("tool_results", [])
    if results and reply.tool_calls and reply.tool_calls[0]["name"] == "ask_user":
        last = results[-1]
        if last["tool"] == "ml_prediction" and (last["result"].get("error") or {}).get("code") == "invalid_features":
            reply = AIMessage(content="Report the invalid employee fields.")
    return {"messages": [reply]}


def action_node(state: AgentState) -> dict:
    """Execute the first allow-listed tool call and record structured results."""
    tool_calls = state["messages"][-1].tool_calls
    first_call = tool_calls[0]
    tool_name = first_call["name"]
    args = first_call["args"]

    tool = tools_by_name.get(tool_name)
    features = None
    if tool is None:
        result = error_response("unknown_tool", "Unknown tool.")
    elif tool_name == "ml_prediction":
        features = dict(state["employee_features"])
        result = run_ml_prediction(features)
        if not result["success"] and (result.get("error") or {}).get("code") == "missing_features":
            human_text = "\n".join(
                m.content
                for m in state["messages"]
                if isinstance(m, HumanMessage) and isinstance(m.content, str) and m.content.strip()
            )
            extracted = extract_employee_features_with_llm(
                human_text,
                result["error"]["missing_fields"],
                llm_factory=get_llm,
            )
            if extracted:
                features = {**features, **extracted}
                result = run_ml_prediction(features)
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

    update = {
        "messages": tool_messages,
        "tool_results": [{"tool": tool_name, "args": args, "result": result}],
        "iteration_count": iteration,
        "awaiting_user": tool_name == "ask_user",
    }
    if features is not None:
        update["employee_features"] = features
    return update


GENERATION_PROMPT = (
    "You are the response generation step of a human-centered HR assistant.\n"
    "Write a clear, concise answer grounded strictly in the provided tool_results, sources, and limitations JSON.\n"
    "Rules:\n"
    "1. Never invent policies, entities, employee attributes, or causal explanations.\n"
    "2. If the user sent a greeting or asked what you can do (and tool_results is empty), reply politely and briefly explain your capabilities (attrition risk prediction from loaded employee features, HR handbook search, and knowledge graph queries for departments, roles, benefits, training, and retention strategies) without inventing any HR data or policies.\n"
    "3. If ml_prediction succeeded, report the predicted attrition label, probability, and top_factors (if present) as a statistical risk signal for supportive human review—never as causal proof or an automated employment decision. If defaulted_fields is present in ml_prediction's data, clearly list or summarize which unstated optional fields were filled with dataset baseline median/mode defaults and note that the score is an estimate that can be refined by providing exact values.\n"
    "4. Cite RAG documents by source, section, page (if present), and policy_id (if present). Cite Graph HRPolicy records by policy_id, title, source_file, and section_heading.\n"
    "5. Respect data boundaries: note when retrieved handbook passages are sample Basecamp/37signals data, when graph training programs or retention strategies are synthetic fixtures, when SUPPORTS links have basis='inferred', and that graph benefits are company-wide.\n"
    "6. If any tool failed or returned empty results, state what remains unresolved.\n"
    "7. End with brief 'Sources' and 'Limitations' sections when applicable."
)
UNRESOLVED_NOTE = f"Note: the agent reached the limit of {MAX_ITERATIONS} actions."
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
