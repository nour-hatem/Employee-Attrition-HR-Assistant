"""Validate and seed the HR graph from its registry and JSON samples."""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from src.graph_db.connection import close_driver, get_driver
from src.graph_db.schema import SCHEMA, apply_schema
from src.utils import config

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data" / "graph"
REGISTRY_PATH = ROOT_DIR / "docs" / "rag-policy-sections.json"
ML_DATASET_VOCABULARY = "ml_dataset_vocabulary.json"
POLICY_ID_PATTERN = re.compile(r"^RAG-37S-\d{3}$")
UNIQUE_KEYS = {label: key for label, key in SCHEMA["constraints"]}
NODE_FILES = {
    "departments.json": "Department",
    "job_roles.json": "JobRole",
    "training_programs.json": "TrainingProgram",
    "retention_strategies.json": "RetentionStrategy",
}
GOVERNED_BY_SOURCE = {
    "titles-for-designers.md": "Designers",
    "titles-for-ops.md": "Ops",
    "titles-for-programmers.md": "Programmers",
    "titles-for-QA.md": "QA",
    "titles-for-support.md": "Customer Support",
}


class SeedValidationError(ValueError):
    """Raised when graph seed input is malformed or internally inconsistent."""


def load_registry(path: Path = REGISTRY_PATH) -> list[dict]:
    """Load and validate all registry policy rows without changing their source."""
    try:
        with Path(path).open(encoding="utf-8") as registry_file:
            registry = json.load(registry_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise SeedValidationError(f"Could not read policy registry: {exc}") from exc

    if not isinstance(registry, dict) or not isinstance(registry.get("sections"), list):
        raise SeedValidationError("Policy registry must be an object containing a sections list.")

    sections = registry["sections"]
    seen = set()
    for index, row in enumerate(sections, start=1):
        if not isinstance(row, dict):
            raise SeedValidationError(f"Policy registry section {index} must be an object.")
        required = ("policy_id", "title", "source_file", "section_heading", "topics")
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required[:4]):
            raise SeedValidationError(f"Policy registry section {index} has missing text fields.")
        policy_id = row["policy_id"]
        if not POLICY_ID_PATTERN.fullmatch(policy_id):
            raise SeedValidationError(f"Invalid policy ID in registry section {index}: {policy_id!r}.")
        if policy_id in seen:
            raise SeedValidationError(f"Duplicate policy ID in registry: {policy_id}.")
        seen.add(policy_id)
        topics = row["topics"]
        if (
            not isinstance(topics, list)
            or any(not isinstance(topic, str) or not topic.strip() for topic in topics)
            or len(topics) != len(set(topics))
        ):
            raise SeedValidationError(f"Policy {policy_id} must have a list of unique topic strings.")

    expected = {f"RAG-37S-{number:03d}" for number in range(1, 37)}
    if seen != expected:
        raise SeedValidationError("Policy registry must contain IDs RAG-37S-001 through RAG-37S-036 exactly once.")
    return sections


def _load_json(filename: str):
    try:
        with (DATA_DIR / filename).open(encoding="utf-8") as seed_file:
            return json.load(seed_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise SeedValidationError(f"Could not read graph seed file {filename}: {exc}") from exc


def _load_ml_dataset_vocabulary() -> dict:
    """Load the versioned department and role snapshot derived from the ML CSV."""
    vocabulary = _load_json(ML_DATASET_VOCABULARY)
    expected_keys = {
        "schema_version",
        "source_file",
        "departments",
        "job_roles",
        "department_job_role_pairs",
    }
    if not isinstance(vocabulary, dict) or set(vocabulary) != expected_keys:
        raise SeedValidationError(
            f"{ML_DATASET_VOCABULARY} must contain exactly the version, source, departments, job_roles, and department_job_role_pairs fields."
        )
    if type(vocabulary["schema_version"]) is not int or vocabulary["schema_version"] != 1:
        raise SeedValidationError(f"{ML_DATASET_VOCABULARY} has an unsupported schema_version.")
    if not isinstance(vocabulary["source_file"], str) or not vocabulary["source_file"].strip():
        raise SeedValidationError(f"{ML_DATASET_VOCABULARY} needs a non-empty source_file.")

    value_sets = {}
    for key in ("departments", "job_roles"):
        values = vocabulary[key]
        if (
            not isinstance(values, list)
            or any(not isinstance(value, str) or not value.strip() for value in values)
            or len(values) != len(set(values))
        ):
            raise SeedValidationError(f"{ML_DATASET_VOCABULARY} {key} must be unique non-empty strings.")
        value_sets[key] = set(values)

    pairs = vocabulary["department_job_role_pairs"]
    if not isinstance(pairs, list):
        raise SeedValidationError(f"{ML_DATASET_VOCABULARY} department_job_role_pairs must be a list.")
    seen_pairs = set()
    for index, pair in enumerate(pairs, start=1):
        if (
            not isinstance(pair, dict)
            or set(pair) != {"department", "job_role"}
            or not isinstance(pair.get("department"), str)
            or not isinstance(pair.get("job_role"), str)
            or pair.get("department") not in value_sets["departments"]
            or pair.get("job_role") not in value_sets["job_roles"]
        ):
            raise SeedValidationError(
                f"{ML_DATASET_VOCABULARY} pair {index} must reference a listed department and job role."
            )
        identity = (pair["department"], pair["job_role"])
        if identity in seen_pairs:
            raise SeedValidationError(f"{ML_DATASET_VOCABULARY} contains a duplicate department/job role pair.")
        seen_pairs.add(identity)
    if not seen_pairs or {department for department, _ in seen_pairs} != value_sets["departments"] or {
        role for _, role in seen_pairs
    } != value_sets["job_roles"]:
        raise SeedValidationError(f"{ML_DATASET_VOCABULARY} pairs must cover every listed department and job role.")
    return vocabulary


def _identity(label: str, row: dict) -> tuple[str, str]:
    key = UNIQUE_KEYS[label]
    if key not in row or not isinstance(row[key], str) or not row[key].strip():
        raise SeedValidationError(f"A {label} seed row needs a non-empty {key}.")
    return label, row[key]


def _validate_seed(nodes_by_label: dict, relationships: list[dict]) -> None:
    if set(nodes_by_label) != set(SCHEMA["nodes"]):
        raise SeedValidationError("Seed node labels must match the graph schema exactly.")
    identities = set()
    for label, rows in nodes_by_label.items():
        if label not in SCHEMA["nodes"] or not isinstance(rows, list):
            raise SeedValidationError(f"Invalid node seed collection for {label}.")
        expected_properties = set(SCHEMA["nodes"][label])
        property_types = SCHEMA["property_types"][label]
        if set(property_types) != expected_properties:
            raise SeedValidationError(f"Schema property types are incomplete for {label}.")
        normalized_names = {}
        for index, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                raise SeedValidationError(f"{label} row {index} must be a JSON object.")
            missing = expected_properties - set(row)
            extra = set(row) - expected_properties
            if missing or extra:
                details = []
                if missing:
                    details.append("missing " + ", ".join(sorted(missing)))
                if extra:
                    details.append("unknown " + ", ".join(sorted(extra)))
                raise SeedValidationError(f"{label} row {index} has invalid properties: {'; '.join(details)}.")
            for property_name, expected_type in property_types.items():
                value = row[property_name]
                if isinstance(expected_type, tuple):
                    valid = (
                        isinstance(value, expected_type[0])
                        and all(isinstance(item, expected_type[1]) and item.strip() for item in value)
                    )
                else:
                    valid = isinstance(value, expected_type)
                    if expected_type is str:
                        valid = valid and bool(value.strip())
                    if expected_type is bool:
                        valid = type(value) is bool
                if not valid:
                    raise SeedValidationError(
                        f"{label} row {index} property '{property_name}' has an invalid type or value."
                    )
            if label in {"Department", "JobRole"} and row["source"] not in {"handbook", "ml_dataset"}:
                raise SeedValidationError(
                    f"{label} row {index} property 'source' must be 'handbook' or 'ml_dataset'."
                )
            identity = _identity(label, row)
            if identity in identities:
                raise SeedValidationError(f"Duplicate {label} seed identity: {identity[1]}.")
            identities.add(identity)
            if "name" in row and "aliases" in row:
                for name in (row["name"], *row["aliases"]):
                    normalized = " ".join(name.split()).lower()
                    previous_owner = normalized_names.get(normalized)
                    if previous_owner is not None:
                        raise SeedValidationError(
                            f"Normalized alias collision in {label}: {name!r} matches {previous_owner!r}."
                        )
                    normalized_names[normalized] = row["name"]

    if not isinstance(relationships, list):
        raise SeedValidationError("Seed relationships must be a JSON list.")
    allowed = defaultdict(list)
    for from_label, rel_type, to_label in SCHEMA["relationships"]:
        allowed[rel_type].append((from_label, to_label))
    for index, row in enumerate(relationships, start=1):
        if not isinstance(row, dict) or row.get("type") not in allowed:
            raise SeedValidationError(f"Seed relationship {index} has an unknown type.")
        if set(row) - {"type", "from", "to", "properties"}:
            raise SeedValidationError(f"Seed relationship {index} has unknown properties.")
        endpoints = None
        endpoint_labels = None
        for from_label, to_label in allowed[row["type"]]:
            start_key, end_key = UNIQUE_KEYS[from_label], UNIQUE_KEYS[to_label]
            if isinstance(row.get("from"), dict) and isinstance(row.get("to"), dict):
                if set(row["from"]) == {start_key} and set(row["to"]) == {end_key}:
                    start_value, end_value = row["from"][start_key], row["to"][end_key]
                    if not isinstance(start_value, str) or not start_value.strip():
                        continue
                    if not isinstance(end_value, str) or not end_value.strip():
                        continue
                    endpoint_labels = (from_label, to_label)
                    endpoints = (
                        (from_label, start_value),
                        (to_label, end_value),
                    )
                    break
        if endpoints is None:
            raise SeedValidationError(f"Seed relationship {index} does not match its schema endpoints.")
        if any(endpoint not in identities for endpoint in endpoints):
            raise SeedValidationError(f"Seed relationship {index} references a missing node.")
        properties = row.get("properties", {})
        valid_properties = set(SCHEMA["relationship_properties"].get(
            (endpoint_labels[0], row["type"], endpoint_labels[1]), ()
        ))
        if not isinstance(properties, dict) or set(properties) - valid_properties:
            raise SeedValidationError(f"Seed relationship {index} has unsupported properties.")
        if valid_properties and properties != {"basis": "inferred"}:
            raise SeedValidationError(f"Seed relationship {index} must use basis='inferred'.")


def _build_seed_data() -> tuple[dict[str, list[dict]], list[dict]]:
    """Build all graph rows, deriving policies and benefits from the registry."""
    policy_rows = load_registry()
    ml_vocabulary = _load_ml_dataset_vocabulary()
    aliases = _load_json("aliases.json")
    if not isinstance(aliases, dict):
        raise SeedValidationError("aliases.json must contain an object.")
    dataset_aliases = aliases.get("dataset_aliases_pending_ml_owner")
    if (
        not isinstance(dataset_aliases, dict)
        or set(dataset_aliases) != {"Department", "JobRole"}
    ):
        raise SeedValidationError(
            "dataset_aliases_pending_ml_owner must contain Department and JobRole mappings."
        )

    nodes_by_label = {}
    for filename, label in NODE_FILES.items():
        rows = _load_json(filename)
        if not isinstance(rows, list):
            raise SeedValidationError(f"{filename} must contain a JSON list.")
        for index, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                raise SeedValidationError(f"{filename} row {index} must be a JSON object.")
            if not isinstance(row.get("name"), str) or not row["name"].strip():
                raise SeedValidationError(f"{filename} row {index} needs a non-empty name.")
        nodes_by_label[label] = rows

    nodes_by_label["Department"].extend(
        {"name": name, "source": "ml_dataset"}
        for name in ml_vocabulary["departments"]
    )
    nodes_by_label["JobRole"].extend(
        {"name": name, "source": "ml_dataset", "synthetic": False}
        for name in ml_vocabulary["job_roles"]
    )
    dataset_program_ids = {}
    for department in ml_vocabulary["departments"]:
        slug = re.sub(r"[^a-z0-9]+", "-", department.lower()).strip("-")
        program_id = f"synthetic-training:ml-dataset:{slug}"
        dataset_program_ids[department] = program_id
        nodes_by_label["TrainingProgram"].append(
            {
                "program_id": program_id,
                "name": f"Synthetic ML Dataset Training — {department}",
                "level": "sample",
                "synthetic": True,
            }
        )

    aliases_by_label = {
        "Department": aliases.get("departments"),
        "JobRole": aliases.get("job_roles"),
    }
    for label, mapping in aliases_by_label.items():
        if not isinstance(mapping, dict):
            raise SeedValidationError(f"aliases.json must contain a {label} mapping.")
        expected_names = {row["name"] for row in nodes_by_label[label]}
        if set(mapping) != expected_names:
            raise SeedValidationError(f"aliases.json {label} names must match the graph seed names exactly.")
        dataset_mapping = dataset_aliases[label]
        if not isinstance(dataset_mapping, dict) or set(dataset_mapping) - expected_names:
            raise SeedValidationError(
                f"Dataset aliases for {label} must map existing graph names to alias lists."
            )
        for row in nodes_by_label[label]:
            values = mapping[row["name"]]
            if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
                raise SeedValidationError(f"Aliases for {row['name']} must be a list of non-empty strings.")
            dataset_values = dataset_mapping.get(row["name"], [])
            if not isinstance(dataset_values, list) or any(
                not isinstance(value, str) or not value.strip() for value in dataset_values
            ):
                raise SeedValidationError(
                    f"Dataset aliases for {row['name']} must be a list of non-empty strings."
                )
            row["aliases"] = values + dataset_values
            if label == "JobRole" and not isinstance(row.get("synthetic"), bool):
                raise SeedValidationError(f"JobRole {row['name']} must declare whether it is synthetic.")

    policies = [
        {
            "policy_id": row["policy_id"],
            "title": row["title"],
            "source_file": row["source_file"],
            "section_heading": row["section_heading"],
            "topics": row["topics"],
            "synthetic": False,
        }
        for row in policy_rows
    ]
    nodes_by_label["HRPolicy"] = policies
    benefits = [
        {"benefit_id": f"benefit:{row['policy_id']}", "name": row["title"]}
        for row in policy_rows
        if "benefits" in row["topics"]
    ]
    nodes_by_label["Benefit"] = benefits

    relationships = _load_json("relationships.json")
    if not isinstance(relationships, list):
        raise SeedValidationError("relationships.json must contain a JSON list.")
    for relationship in relationships:
        if isinstance(relationship, dict):
            relationship.setdefault("properties", {})
    for pair in ml_vocabulary["department_job_role_pairs"]:
        relationships.extend(
            (
                {
                    "type": "HAS_ROLE",
                    "from": {"name": pair["department"]},
                    "to": {"name": pair["job_role"]},
                },
                {
                    "type": "RECOMMENDS",
                    "from": {"name": pair["job_role"]},
                    "to": {"program_id": dataset_program_ids[pair["department"]]},
                },
            )
        )
    for department in nodes_by_label["Department"]:
        for policy in policy_rows:
            source_name = Path(policy["source_file"]).name
            if "career_development" in policy["topics"] and GOVERNED_BY_SOURCE.get(source_name) == department["name"]:
                relationships.append(
                    {"type": "GOVERNED_BY", "from": {"name": department["name"]}, "to": {"policy_id": policy["policy_id"]}}
                )
        for benefit in benefits:
            relationships.append(
                {"type": "OFFERS", "from": {"name": department["name"]}, "to": {"benefit_id": benefit["benefit_id"]}}
            )
    for policy in policy_rows:
        if "benefits" in policy["topics"]:
            relationships.append(
                {
                    "type": "DEFINED_IN",
                    "from": {"benefit_id": f"benefit:{policy['policy_id']}"},
                    "to": {"policy_id": policy["policy_id"]},
                }
            )

    strategy_ids = [row["strategy_id"] for row in nodes_by_label["RetentionStrategy"]]
    if not strategy_ids:
        raise SeedValidationError("At least one synthetic retention strategy is required.")
    strategy_index = 0
    for policy in policy_rows:
        if "retention_related" in policy["topics"]:
            relationships.append(
                {
                    "type": "SUPPORTS",
                    "from": {"policy_id": policy["policy_id"]},
                    "to": {"strategy_id": strategy_ids[strategy_index % len(strategy_ids)]},
                    "properties": {"basis": "inferred"},
                }
            )
            strategy_index += 1

    _validate_seed(nodes_by_label, relationships)
    return nodes_by_label, relationships


def _merge_nodes(tx, label: str, key: str, rows: list[dict]) -> None:
    query = f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.{key}}}) SET n += row"
    tx.run(query, rows=rows).consume()


def _merge_relationships(tx, rows: list[dict]) -> None:
    endpoints = defaultdict(list)
    for from_label, rel_type, to_label in SCHEMA["relationships"]:
        endpoints[rel_type].append((from_label, to_label))
    grouped = defaultdict(list)
    for row in rows:
        for from_label, to_label in endpoints[row["type"]]:
            from_key, to_key = UNIQUE_KEYS[from_label], UNIQUE_KEYS[to_label]
            if from_key in row["from"] and to_key in row["to"]:
                grouped[(row["type"], from_label, from_key, to_label, to_key)].append(row)
                break

    for (rel_type, from_label, from_key, to_label, to_key), batch in grouped.items():
        query = (
            f"UNWIND $rows AS row "
            f"MATCH (a:{from_label} {{{from_key}: row.from.{from_key}}}) "
            f"MATCH (b:{to_label} {{{to_key}: row.to.{to_key}}}) "
            f"MERGE (a)-[r:{rel_type}]->(b) "
            "SET r += coalesce(row.properties, {})"
        )
        tx.run(query, rows=batch).consume()


def _clear_application_nodes(tx, labels: list[str]) -> None:
    tx.run(
        "MATCH (n) WHERE any(label IN labels(n) WHERE label IN $labels) "
        "DETACH DELETE n",
        labels=labels,
    ).consume()


def _seed_transaction(tx, nodes_by_label: dict, relationships: list[dict], reset: bool) -> None:
    """Reset and write the complete application graph in one transaction."""
    if reset:
        _clear_application_nodes(tx, list(SCHEMA["nodes"]))
    for label in NODE_FILES.values():
        _merge_nodes(tx, label, UNIQUE_KEYS[label], nodes_by_label[label])
    for label in ("HRPolicy", "Benefit"):
        _merge_nodes(tx, label, UNIQUE_KEYS[label], nodes_by_label[label])
    _merge_relationships(tx, relationships)


def _counts(driver) -> dict:
    counts = {"nodes": {}, "relationships": {}}
    with driver.session(database=config.NEO4J_DATABASE) as session:
        for label in SCHEMA["nodes"]:
            record = session.run(f"MATCH (n:{label}) RETURN count(n) AS count").single()
            counts["nodes"][label] = record["count"]
        for from_label, rel_type, to_label in SCHEMA["relationships"]:
            record = session.run(
                f"MATCH (a:{from_label})-[r:{rel_type}]->(b:{to_label}) RETURN count(r) AS count"
            ).single()
            counts["relationships"][rel_type] = counts["relationships"].get(rel_type, 0) + record["count"]
    return counts


def seed_database(driver, reset: bool = False) -> dict:
    """Validate and merge the registry and graph samples into Neo4j."""
    nodes_by_label, relationships = _build_seed_data()
    apply_schema(driver)
    with driver.session(database=config.NEO4J_DATABASE) as session:
        session.execute_write(_seed_transaction, nodes_by_label, relationships, reset)
    return _counts(driver)


def main(argv: list[str] | None = None) -> None:
    """Seed the configured database and print counts by node label and relationship type."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="Delete only graph application labels before seeding.")
    arguments = parser.parse_args(argv)
    driver = get_driver()
    try:
        print(json.dumps(seed_database(driver, reset=arguments.reset), indent=2, sort_keys=True))
    except SeedValidationError as exc:
        print(f"Seed validation failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    finally:
        close_driver(driver)


if __name__ == "__main__":
    main()
