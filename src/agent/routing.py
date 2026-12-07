"""Safe routing and iteration-limit logic."""
from __future__ import annotations

from src.agent.state import MAX_ITERATIONS, AgentState


def should_continue(iteration_count: int, has_tool_call: bool) -> str:
    if iteration_count >= MAX_ITERATIONS:
        return "finalize"
    return "tools" if has_tool_call else "finalize"


def route_after_decision(state: AgentState) -> str:
    """Route to action_node if the last message has tool_calls, else generation_node."""
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    tool_calls = getattr(last_message, "tool_calls", None)
    return "action_node" if tool_calls else "generation_node"


def route_after_action(state: AgentState) -> str:
    """Route to generation_node at MAX_ITERATIONS, else loop back to decision_node."""
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        return "generation_node"
    return "decision_node"
