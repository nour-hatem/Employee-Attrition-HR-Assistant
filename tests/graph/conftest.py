"""Shared graph test configuration and privacy-conscious result logging."""

import logging
from pathlib import Path

import pytest

from src.utils.logger import get_logger


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires a reachable Neo4j server")
    log_path = Path(__file__).resolve().parents[2] / "logs" / "graph_tests.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = get_logger("graph_tests")
    if not any(isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_path for handler in logger.handlers):
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    config._graph_test_logger = logger


def pytest_runtest_logreport(report):
    if report.when == "call":
        logger = getattr(report, "_graph_test_logger", None)
        if logger is not None:
            logger.info("test=%s outcome=%s duration=%.3f", report.nodeid.split("[")[0], report.outcome, report.duration)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    report._graph_test_logger = item.config._graph_test_logger
