"""Safe routing and iteration-limit logic."""
from langgraph.graph import END

from src.agent.state import MAX_ITERATIONS, AgentState


def route_after_decision(state: AgentState) -> str:
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    tool_calls = getattr(last_message, "tool_calls", None)
    return "action_node" if tool_calls else "generation_node"


def route_after_action(state: AgentState) -> str:
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        return "generation_node"
    if state.get("awaiting_user"):
        return END
    return "decision_node"
