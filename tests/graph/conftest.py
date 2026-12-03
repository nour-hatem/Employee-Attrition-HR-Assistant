"""Shared pytest configuration for graph tests."""


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: requires a reachable Neo4j server")
