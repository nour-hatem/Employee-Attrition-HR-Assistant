"""Safe routing and iteration-limit logic."""

MAX_ITERATIONS = 5


def should_continue(iteration_count: int, has_tool_call: bool) -> str:
    if iteration_count >= MAX_ITERATIONS:
        return "finalize"
    return "tools" if has_tool_call else "finalize"
