"""Load the versioned JSON graph seed into Neo4j."""

import json
from pathlib import Path

from src.graph_db.connection import close_driver, get_driver
from src.graph_db.schema import SCHEMA, apply_schema
from src.utils import config

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "graph"
NODE_FILES = {
    "departments.json": "Department",
    "job_roles.json": "JobRole",
    "benefits.json": "Benefit",
    "training_programs.json": "TrainingProgram",
    "hr_policies.json": "HRPolicy",
    "retention_strategies.json": "RetentionStrategy",
}
UNIQUE_KEYS = {label: key for label, key in SCHEMA["constraints"]}


def _load_json(filename: str):
    with (DATA_DIR / filename).open(encoding="utf-8") as seed_file:
        return json.load(seed_file)


def _merge_nodes(tx, label: str, key: str, rows: list[dict]) -> None:
    query = (
        f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.{key}}}) "
        "SET n += row"
    )
    tx.run(query, rows=rows).consume()


def _merge_relationships(tx, rows: list[dict]) -> None:
    allowed = {}
    for from_label, rel_type, to_label in SCHEMA["relationships"]:
        allowed.setdefault(rel_type, []).append((from_label, to_label))
    grouped = {}
    for row in rows:
        rel_type = row["type"]
        endpoints = next(
            (pair for pair in allowed[rel_type]
             if UNIQUE_KEYS[pair[0]] in row["from"] and UNIQUE_KEYS[pair[1]] in row["to"]),
            None,
        )
        if endpoints is None:
            raise ValueError(f"Seed relationship {rel_type} does not match the schema")
        keys = (UNIQUE_KEYS[endpoints[0]], UNIQUE_KEYS[endpoints[1]])
        grouped.setdefault((rel_type, endpoints, keys), []).append(row)

    for (rel_type, endpoints, keys), batch in grouped.items():
        from_label, to_label = endpoints
        from_key, to_key = keys
        query = (
            f"UNWIND $rows AS row "
            f"MATCH (a:{from_label} {{{from_key}: row.from.{from_key}}}) "
            f"MATCH (b:{to_label} {{{to_key}: row.to.{to_key}}}) "
            f"MERGE (a)-[:{rel_type}]->(b)"
        )
        tx.run(query, rows=batch).consume()


def _counts(driver) -> dict:
    counts = {"nodes": {}, "relationships": {}}
    with driver.session(database=config.NEO4J_DATABASE) as session:
        for label in SCHEMA["nodes"]:
            record = session.run(f"MATCH (n:{label}) RETURN count(n) AS count").single()
            counts["nodes"][label] = record["count"]
        for _, rel_type, _ in SCHEMA["relationships"]:
            record = session.run(
                f"MATCH ()-[r:{rel_type}]->() RETURN count(r) AS count"
            ).single()
            counts["relationships"][rel_type] = record["count"]
    return counts


def seed_database(driver) -> dict:
    """Apply constraints and merge each seed file in its own transaction."""
    apply_schema(driver)
    for filename, label in NODE_FILES.items():
        rows = _load_json(filename)
        with driver.session(database=config.NEO4J_DATABASE) as session:
            session.execute_write(_merge_nodes, label, UNIQUE_KEYS[label], rows)

    relationship_rows = _load_json("relationships.json")
    with driver.session(database=config.NEO4J_DATABASE) as session:
        session.execute_write(_merge_relationships, relationship_rows)
    return _counts(driver)


def main() -> None:
    """Seed the configured database and print resulting graph counts."""
    driver = get_driver()
    try:
        print(json.dumps(seed_database(driver), indent=2, sort_keys=True))
    finally:
        close_driver(driver)


if __name__ == "__main__":
    main()
