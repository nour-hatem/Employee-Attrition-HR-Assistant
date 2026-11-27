"""PII-conscious application logging."""
import logging


def get_logger(name: str = "hr_assistant") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return logger
