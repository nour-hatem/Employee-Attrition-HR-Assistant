"""LangGraph assembly entry point (Milestone 2 skeleton)."""
from __future__ import annotations

from collections.abc import Callable

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import action_node, decision_node, generation_node
from src.agent.routing import route_after_action, route_after_decision
from src.agent.state import AgentState


def build_graph(
    decision_fn: Callable[[AgentState], dict] | None = None,
    generation_fn: Callable[[AgentState], dict] | None = None,
):
    """Assemble and compile the minimal LangGraph workflow."""
    graph = StateGraph(AgentState)
    graph.add_node("decision_node", decision_fn or decision_node)
    graph.add_node("action_node", action_node)
    graph.add_node("generation_node", generation_fn or generation_node)

    graph.add_edge(START, "decision_node")
    graph.add_conditional_edges(
        "decision_node",
        route_after_decision,
        {
            "action_node": "action_node",
            "generation_node": "generation_node",
        },
    )
    graph.add_conditional_edges(
        "action_node",
        route_after_action,
        {
            "decision_node": "decision_node",
            "generation_node": "generation_node",
            END: END,
        },
    )
    graph.add_edge("generation_node", END)

    return graph.compile()
