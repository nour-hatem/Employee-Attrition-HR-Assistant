"""LangGraph node implementations."""
import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from src.agent.llm import get_llm
from src.agent.state import AgentState
from src.agent.tools import error_response, run_ml_prediction, tools, tools_by_name
from src.app.chat_service import (
    build_fallback_answer,
    extract_limitations,
    extract_sources,
)
from src.ml.feature_extraction import extract_features_from_text
from src.utils.logger import get_logger, log_agent_event, log_iteration_trace

logger = get_logger(__name__)

DECISION_PROMPT = (
    "You are the decision step of an HR assistant agent. Each turn, choose exactly one next action or stop.\n"
    "- ml_prediction: attrition risk of the current employee. Always call ml_prediction FIRST for attrition-risk questions (employee features may already be loaded in application state). Only call ask_user AFTER ml_prediction returns error code missing_features.\n"
    "- vector_search: HR policy and handbook text. If a retrieved document includes a policy_id (e.g. RAG-37S-###), you can pass it to graph_search(question_type='policy_details', parameters={'policy_id': ...}) to inspect linked benefits and retention strategies.\n"
    "- graph_search: relationships between roles, departments, benefits, training and policies.\n"
    "- ask_user: ONLY when a tool returned missing_features or when a specific lookup genuinely cannot proceed without clarification. NEVER call ask_user for greetings, small talk, or general questions (like 'hi' or 'what can you do?')—for those, stop immediately without calling any tool.\n"
    "For HR policy, handbook, department, role, benefit, or training questions, call vector_search or graph_search directly instead of ask_user.\n"
    "To stop, reply without calling a tool and without writing the answer; a separate step writes it.\n"
    "Use previous tool results (JSON with success, data, error) before choosing. Never repeat a call that already failed with the same arguments. Stop as soon as the results answer the question or no tool fits."
)

GENERATION_PROMPT = (
    "You are the response generation step of a human-centered HR assistant.\n"
    "Write a clear, concise answer grounded strictly in the provided tool_results, sources, and limitations JSON.\n"
    "Rules:\n"
    "1. Never invent policies, entities, employee attributes, or causal explanations.\n"
    "2. If the user sent a greeting or asked what you can do (and tool_results is empty), reply politely and briefly explain your capabilities (attrition risk prediction from loaded employee features, HR handbook search, and knowledge graph queries for departments, roles, benefits, training, and retention strategies) without inventing any HR data or policies.\n"
    "3. If ml_prediction succeeded, report the predicted attrition label, probability, and top_factors (if present) as a statistical risk signal for supportive human review—never as causal proof or an automated employment decision.\n"
    "4. Cite RAG documents by source, section, page (if present), and policy_id (if present). Cite Graph HRPolicy records by policy_id, title, source_file, and section_heading.\n"
    "5. Respect data boundaries: note when retrieved handbook passages are sample Basecamp/37signals data, when graph training programs or retention strategies are synthetic fixtures, when SUPPORTS links have basis='inferred', and that graph benefits are company-wide.\n"
    "6. If any tool failed or returned empty results, state what remains unresolved.\n"
    "7. End with brief 'Sources' and 'Limitations' sections when applicable."
)


def _latest_question(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return str(msg.content)
    return ""


def _extract_text_content(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def decision_node(state: AgentState) -> dict:
    try:
        reply = (
            get_llm()
            .bind_tools(tools)
            .invoke([SystemMessage(DECISION_PROMPT)] + state["messages"])
        )
        log_agent_event(
            logger,
            "decision_completed",
            node="decision_node",
            iteration_count=state.get("iteration_count", 0),
        )
    except Exception:
        log_agent_event(
            logger,
            "decision_unavailable",
            node="decision_node",
            iteration_count=state.get("iteration_count", 0),
            fallback=True,
        )
        reply = AIMessage(content="The decision model is unavailable.")
    return {"messages": [reply]}


def _extract_turn_features(messages: list) -> dict:
    """Extract employee attributes mentioned across HumanMessages in the active turn."""
    turn_human_texts: list[str] = []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            turn_human_texts.append(str(msg.content))
        elif isinstance(msg, AIMessage) and not getattr(msg, "tool_calls", None):
            break
    merged: dict = {}
    for text in reversed(turn_human_texts):
        merged.update(extract_features_from_text(text))
    return merged


def action_node(state: AgentState) -> dict:
    """Execute the first allow-listed tool call and record structured results."""
    tool_calls = state["messages"][-1].tool_calls
    first_call = tool_calls[0]
    tool_name = first_call["name"]
    args = first_call["args"]

    updated_features: dict | None = None
    tool = tools_by_name.get(tool_name)
    if tool is None:
        result = error_response("unknown_tool", "Unknown tool.")
    elif tool_name == "ml_prediction":
        extracted = _extract_turn_features(state.get("messages", []))
        updated_features = {**dict(state.get("employee_features") or {}), **extracted}
        result = run_ml_prediction(
            updated_features,
            include_explanation=True,
            allow_defaults=bool(updated_features),
        )
    else:
        try:
            result = tool.invoke(args)
        except ValidationError:
            result = error_response("invalid_arguments", "Invalid tool arguments.")
        except Exception:
            result = error_response("tool_error", "Tool execution failed.")

    next_iteration = state["iteration_count"] + 1
    awaiting_user = tool_name == "ask_user"
    log_agent_event(
        logger,
        "action_executed",
        node="action_node",
        tool=tool_name,
        success=result.get("success"),
        error_code=(result.get("error") or {}).get("code"),
        iteration_count=next_iteration,
        awaiting_user=awaiting_user,
    )
    log_iteration_trace(
        iteration=next_iteration,
        selected_action=tool_name,
        tool_input=updated_features if tool_name == "ml_prediction" else args,
        tool_output=result,
    )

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

    update: dict = {
        "messages": tool_messages,
        "tool_results": [{"tool": tool_name, "args": args, "result": result}],
        "iteration_count": next_iteration,
        "awaiting_user": awaiting_user,
    }
    if updated_features is not None:
        update["employee_features"] = updated_features
    return update


def generation_node(state: AgentState) -> dict:
    """Synthesize a grounded final response from tool_results with safe fallback."""
    question = _latest_question(state.get("messages", []))
    tool_results = state.get("tool_results", [])
    iteration_count = state.get("iteration_count", 0)
    sources = extract_sources(tool_results)
    limitations = extract_limitations(tool_results, iteration_count)

    payload = {
        "question": question,
        "tool_results": tool_results,
        "sources": sources,
        "limitations": limitations,
    }

    answer = ""
    llm_error_note: str | None = None
    try:
        reply = get_llm().invoke(
            [
                SystemMessage(GENERATION_PROMPT),
                HumanMessage(content=json.dumps(payload, default=str)),
            ]
        )
        answer = _extract_text_content(getattr(reply, "content", ""))
        log_agent_event(
            logger,
            "generation_completed",
            node="generation_node",
            iteration_count=iteration_count,
            fallback=False,
        )
    except Exception as exc:
        err_text = f"{type(exc).__name__} {exc}".lower()
        if "429" in err_text or "resource_exhausted" in err_text or "quota" in err_text:
            llm_error_note = (
                "The language model hit its API rate limit or daily quota (429). "
                "Retry later or switch LLM_MODEL in .env."
            )
        else:
            llm_error_note = (
                "The language model was unavailable, so this response was generated from tool results only."
            )
        log_agent_event(
            logger,
            "generation_fallback",
            node="generation_node",
            iteration_count=iteration_count,
            fallback=True,
        )
        answer = ""

    if not answer:
        answer = build_fallback_answer(
            question,
            tool_results,
            iteration_count,
            llm_error_note=llm_error_note,
        )
    elif limitations and "limitation" not in answer.lower():
        limitation_lines = "\n".join(f"- {note}" for note in limitations)
        answer = f"{answer}\n\n### Limitations\n{limitation_lines}"

    return {
        "final_answer": answer,
        "messages": [AIMessage(content=answer)],
    }
