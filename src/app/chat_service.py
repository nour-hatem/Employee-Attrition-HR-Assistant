"""Shared conversation orchestration, source extraction, and fallback formatting."""
from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from src.agent.state import MAX_ITERATIONS, AgentState, create_initial_state


def extract_sources(tool_results: list[dict]) -> list[dict]:
    """Extract deduplicated RAG and knowledge-graph citations from tool results."""
    sources: list[dict] = []
    seen: set[tuple] = set()

    for entry in tool_results:
        tool_name = entry.get("tool")
        result = entry.get("result") or {}
        if not result.get("success"):
            continue
        data = result.get("data") or {}

        if tool_name == "vector_search":
            for doc in data.get("documents", []):
                meta = doc.get("metadata") or {}
                policy_id = doc.get("policy_id") or meta.get("policy_id")
                item = {
                    "type": "rag",
                    "source": doc.get("source") or meta.get("source", "unknown"),
                    "section": meta.get("section"),
                    "page": doc.get("page") if doc.get("page") is not None else meta.get("page_number"),
                    "policy_id": policy_id,
                    "is_sample": meta.get("is_sample"),
                    "source_url": meta.get("source_url"),
                }
                key = ("rag", item["source"], item["section"], item["page"], item["policy_id"])
                if key not in seen:
                    seen.add(key)
                    sources.append(item)

        elif tool_name == "graph_search":
            args = entry.get("args") or {}
            question_type = args.get("question_type")
            for row in data.get("results", []):
                props = row.get("properties") or {}
                rel_props = row.get("relationship_properties") or {}
                policy_id = props.get("policy_id")
                item: dict[str, Any] = {
                    "type": "graph",
                    "question_type": question_type,
                    "entity": row.get("entity"),
                    "relationship": row.get("relationship"),
                }
                if policy_id:
                    item["policy_id"] = policy_id
                    item["title"] = props.get("title")
                    item["source_file"] = props.get("source_file")
                    item["section_heading"] = props.get("section_heading")
                if rel_props:
                    item["basis"] = rel_props.get("basis")
                key = (
                    "graph",
                    question_type,
                    item["entity"],
                    item["relationship"],
                    item.get("policy_id"),
                )
                if key not in seen:
                    seen.add(key)
                    sources.append(item)

    return sources


def extract_limitations(
    tool_results: list[dict],
    iteration_count: int = 0,
    max_iterations: int = MAX_ITERATIONS,
) -> list[str]:
    """Collect responsible-use caveats and unresolved-tool notices from execution."""
    limitations: list[str] = []

    def _add(note: str) -> None:
        if note not in limitations:
            limitations.append(note)

    for entry in tool_results:
        tool_name = entry.get("tool")
        args = entry.get("args") or {}
        result = entry.get("result") or {}
        success = result.get("success")
        data = result.get("data") or {}

        if tool_name == "ml_prediction" and success:
            _add(
                "Attrition prediction is a statistical risk signal for supportive human review—not causal proof and not an automated employment decision."
            )
            imputed_count = data.get("imputed_count") or 0
            if isinstance(imputed_count, int) and imputed_count > 0:
                _add(
                    f"{imputed_count} of 30 model features were not provided and were filled with IBM HR dataset baseline defaults; supply more details or load a complete JSON profile for higher fidelity."
                )

        elif tool_name == "vector_search" and success:
            docs = data.get("documents", [])
            if any((doc.get("metadata") or {}).get("is_sample") for doc in docs):
                _add(
                    "Retrieved HR handbook passages come from sample Basecamp/37signals documentation, not your organization's official policy."
                )

        elif tool_name == "graph_search" and success:
            q_type = args.get("question_type", "")
            rows = data.get("results", [])
            if not rows:
                _add("The knowledge graph returned no matching records for at least one query.")
            if q_type in {
                "training_for_department",
                "training_for_role",
                "retention_resources_for_department",
                "policies_for_strategy",
            } or any(
                (row.get("properties") or {}).get("program_id")
                or (row.get("properties") or {}).get("strategy_id")
                for row in rows
            ):
                _add(
                    "Training programs and retention strategies in the knowledge graph are synthetic sample fixtures."
                )
            if any(
                (row.get("relationship_properties") or {}).get("basis") == "inferred"
                for row in rows
            ):
                _add(
                    "Policy-to-retention-strategy links marked 'inferred' are modeled associations, not direct handbook rules."
                )
            if q_type == "benefits_for_department" or any(
                row.get("relationship") == "OFFERS" for row in rows
            ):
                _add(
                    "Benefits in the knowledge graph are company-wide and not exclusive to a single department."
                )

        elif success is False:
            error = result.get("error") or {}
            code = error.get("code", "unknown_error")
            if code != "skipped":
                message = error.get("message", "Execution failed.")
                _add(f"Tool '{tool_name}' did not complete ({code}): {message}")

    if iteration_count >= max_iterations:
        _add(
            f"Reached the maximum agent iteration limit ({max_iterations}); additional lookups were not performed."
        )

    return limitations


def extract_ask_user_prompt(tool_results: list[dict]) -> dict | None:
    """Return the most recent ask_user prompt payload if present."""
    for entry in reversed(tool_results):
        if entry.get("tool") == "ask_user":
            result = entry.get("result") or {}
            if result.get("success") and isinstance(result.get("data"), dict):
                data = result["data"]
                question = data.get("question")
                if question:
                    return {
                        "question": question,
                        "missing_fields": list(data.get("missing_fields") or []),
                    }
    return None


def build_fallback_answer(
    question: str,
    tool_results: list[dict],
    iteration_count: int = 0,
    max_iterations: int = MAX_ITERATIONS,
    llm_error_note: str | None = None,
) -> str:
    """Build a deterministic grounded response when the synthesis LLM is unavailable."""
    lines: list[str] = []
    sources = extract_sources(tool_results)
    limitations = extract_limitations(tool_results, iteration_count, max_iterations)
    if llm_error_note and llm_error_note not in limitations:
        limitations = [llm_error_note, *limitations]

    findings: list[str] = []
    for entry in tool_results:
        tool_name = entry.get("tool")
        result = entry.get("result") or {}
        if not result.get("success"):
            continue
        data = result.get("data") or {}

        if tool_name == "ml_prediction":
            attrition = data.get("attrition", "Unknown")
            probability = data.get("probability")
            prob_str = f"{probability:.1%}" if isinstance(probability, (int, float)) else str(probability)
            summary = f"- **Attrition Risk Signal**: Predicted `{attrition}` (estimated probability: {prob_str})."
            top_factors = data.get("top_factors") or []
            if top_factors:
                factor_bits = [
                    f"`{f['feature']}`={f['value']} ({f['direction']}, impact {f['impact']:+.4f})"
                    for f in top_factors[:5]
                ]
                summary += "\n  - Top local sensitivity factors: " + "; ".join(factor_bits)
            findings.append(summary)

        elif tool_name == "vector_search":
            docs = data.get("documents", [])
            if docs:
                for doc in docs[:3]:
                    meta = doc.get("metadata") or {}
                    label = doc.get("source", "unknown")
                    section = meta.get("section")
                    policy_id = doc.get("policy_id") or meta.get("policy_id")
                    header = f"{label}" + (f" > {section}" if section else "") + (f" [{policy_id}]" if policy_id else "")
                    snippet = " ".join(str(doc.get("text", "")).split())
                    if len(snippet) > 280:
                        snippet = snippet[:277] + "..."
                    findings.append(f"- **Policy Passage ({header})**: {snippet}")
            else:
                findings.append("- **Policy Search**: No matching HR handbook passages were found.")

        elif tool_name == "graph_search":
            rows = data.get("results", [])
            q_type = (entry.get("args") or {}).get("question_type", "query")
            if rows:
                entities = [str(row.get("entity")) for row in rows[:8] if row.get("entity")]
                findings.append(
                    f"- **Knowledge Graph ({q_type})**: Found {len(rows)} record(s): {', '.join(entities)}."
                )
            else:
                findings.append(f"- **Knowledge Graph ({q_type})**: No matching records found.")

    if findings:
        lines.append("### Grounded Summary")
        lines.extend(findings)
    else:
        lines.append(
            f"No supporting tool results were available to answer: \"{question}\"."
        )

    if sources:
        lines.append("\n### Sources")
        for src in sources:
            if src["type"] == "rag":
                parts = [f"RAG: `{src['source']}`"]
                if src.get("section"):
                    parts.append(f"section `{src['section']}`")
                if src.get("page") is not None:
                    parts.append(f"page {src['page']}")
                if src.get("policy_id"):
                    parts.append(f"policy `{src['policy_id']}`")
                if src.get("is_sample"):
                    parts.append("(sample handbook)")
                lines.append("- " + ", ".join(parts))
            else:
                parts = [f"Graph ({src.get('question_type')}): `{src.get('entity')}` via `{src.get('relationship')}`"]
                if src.get("policy_id"):
                    parts.append(
                        f"policy `{src['policy_id']}` ({src.get('title')}, `{src.get('source_file')}` / `{src.get('section_heading')}`)"
                    )
                if src.get("basis"):
                    parts.append(f"basis: `{src['basis']}`")
                lines.append("- " + ", ".join(parts))

    if limitations:
        lines.append("\n### Limitations")
        for note in limitations:
            lines.append(f"- {note}")

    return "\n".join(lines)


def run_agent_turn(
    question: str,
    employee_features: dict | None = None,
    state: AgentState | None = None,
    graph: Any = None,
) -> AgentState:
    """Execute one conversation turn (initial, follow-up resume, or next question)."""
    if graph is None:
        from src.agent.graph import build_graph

        graph = build_graph()

    if state is None:
        next_state = create_initial_state(question, employee_features)
    elif state.get("awaiting_user"):
        merged_features = dict(state.get("employee_features") or {})
        if employee_features:
            merged_features.update(employee_features)
        next_state = {
            **state,
            "messages": list(state.get("messages") or []) + [HumanMessage(content=question)],
            "employee_features": merged_features,
            "awaiting_user": False,
        }
    else:
        merged_features = dict(state.get("employee_features") or {})
        if employee_features:
            merged_features.update(employee_features)
        next_state = {
            **state,
            "messages": list(state.get("messages") or []) + [HumanMessage(content=question)],
            "employee_features": merged_features,
            "iteration_count": 0,
            "tool_results": [],
            "final_answer": "",
            "awaiting_user": False,
        }

    return graph.invoke(next_state)
