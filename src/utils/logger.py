"""PII-conscious application logging."""
import logging

from src.utils.config import LOG_LEVEL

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
