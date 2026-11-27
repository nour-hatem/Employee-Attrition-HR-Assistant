"""LangGraph node implementations."""


def agent_node(state: dict) -> dict:
    """Ask the configured LLM to choose the next safe action."""
    raise NotImplementedError("Connect the selected LLM and structured tool schemas.")


def tool_node(state: dict) -> dict:
    """Execute approved tool calls and append structured results."""
    raise NotImplementedError("Implement tool execution and failure handling.")


def finalization_node(state: dict) -> dict:
    """Produce an evidence-grounded answer with limitations and next steps."""
    raise NotImplementedError("Implement grounded response generation.")
