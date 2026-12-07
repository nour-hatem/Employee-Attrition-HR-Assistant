"""PII-conscious application logging and iteration trace persistence."""
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from src.utils.config import LOG_LEVEL

AGENT_ITERATION_LOG_PATH = (
    Path(__file__).resolve().parents[2] / "logs" / "agent_iterations.log"
)

_ALLOWED_EVENT_FIELDS = frozenset(
    {
        "awaiting_user",
        "error_code",
        "fallback",
        "iteration_count",
        "node",
        "provider",
        "success",
        "tool",
    }
)


def get_logger(name: str = "hr_assistant") -> logging.Logger:
    level = getattr(logging, str(LOG_LEVEL).upper(), logging.INFO)
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    logger.setLevel(level)
    return logger


def log_agent_event(logger: logging.Logger, event: str, **fields: object) -> None:
    """Emit a structured info log containing only allow-listed non-PII fields."""
    safe_parts = [f"event={event}"]
    for key in sorted(fields):
        if key not in _ALLOWED_EVENT_FIELDS:
            continue
        value = fields[key]
        if value is not None:
            safe_parts.append(f"{key}={value}")
    logger.info(" ".join(safe_parts))


def _truncate_text(text: str, limit: int = 200) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _summarize_tool_input(tool_name: str, tool_input: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(tool_input, dict):
        return {}
    if tool_name == "ml_prediction":
        return {
            "feature_count": len(tool_input),
            "provided_keys": sorted(str(k) for k in tool_input.keys()),
        }
    return dict(tool_input)


def _summarize_tool_output(tool_output: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(tool_output, dict):
        return {}
    summary: dict[str, Any] = {
        "success": tool_output.get("success"),
        "error": tool_output.get("error"),
    }
    data = tool_output.get("data")
    if isinstance(data, dict):
        if "documents" in data and isinstance(data["documents"], list):
            docs_summary = [
                {
                    "source": doc.get("source"),
                    "page": doc.get("page"),
                    "policy_id": doc.get("policy_id"),
                    "distance": doc.get("distance"),
                    "text": _truncate_text(str(doc.get("text") or ""), limit=200),
                }
                for doc in data["documents"]
            ]
            summary["data"] = {
                "count": data.get("count", len(docs_summary)),
                "documents": docs_summary,
            }
        elif "results" in data and isinstance(data["results"], list):
            rows = data["results"]
            compact_data: dict[str, Any] = {
                "count": len(rows),
                "results": rows[:5],
            }
            if data.get("note"):
                compact_data["note"] = data["note"]
            summary["data"] = compact_data
        else:
            summary["data"] = data
    else:
        summary["data"] = data
    return summary


def log_iteration_trace(
    iteration: int,
    selected_action: str,
    tool_input: dict[str, Any] | None,
    tool_output: dict[str, Any] | None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Append a structured JSONL trace for an agent iteration and log a summary."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "iteration": iteration,
        "selected_action": selected_action,
        "tool_input": _summarize_tool_input(selected_action, tool_input),
        "tool_output": _summarize_tool_output(tool_output),
    }
    target = Path(log_path) if log_path is not None else AGENT_ITERATION_LOG_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except OSError:
        pass

    iter_logger = get_logger("src.agent.iterations")
    iter_logger.info(
        "iteration=%s selected_action=%s tool_input=%s success=%s",
        iteration,
        selected_action,
        json.dumps(record["tool_input"], default=str),
        record["tool_output"].get("success"),
    )
    return record
