"""Neo4j connection helpers."""

from src.utils import config


class GraphConnectionError(RuntimeError):
    """Raised when Neo4j cannot be reached with the configured settings."""


def get_driver():
    """Create a configured Neo4j driver and verify that it can connect."""
    driver = None
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(
            config.NEO4J_URI,
            auth=(config.NEO4J_USERNAME, config.NEO4J_PASSWORD),
        )
        driver.verify_connectivity()
        return driver
    except Exception as exc:
        if driver is not None:
            try:
                driver.close()
            except Exception:
                pass
        raise GraphConnectionError(
            f"Could not connect to Neo4j at {config.NEO4J_URI}. Check the URI, credentials, and server status."
        ) from exc


def close_driver(driver) -> None:
    """Close a Neo4j driver when it is no longer needed."""
    if driver is not None:
        driver.close()
