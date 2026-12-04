"""Neo4j labels, properties, relationships, and constraints."""

from src.utils import config

SCHEMA = {
    "nodes": {
        "Department": ("name", "aliases", "source"),
        "JobRole": ("name", "aliases", "synthetic", "source"),
        "Benefit": ("benefit_id", "name"),
        "TrainingProgram": ("program_id", "name", "level", "synthetic"),
        "HRPolicy": (
            "policy_id",
            "title",
            "source_file",
            "section_heading",
            "topics",
            "synthetic",
        ),
        "RetentionStrategy": ("strategy_id", "name", "description", "synthetic"),
    },
    "property_types": {
        "Department": {"name": str, "aliases": (list, str), "source": str},
        "JobRole": {"name": str, "aliases": (list, str), "synthetic": bool, "source": str},
        "Benefit": {"benefit_id": str, "name": str},
        "TrainingProgram": {
            "program_id": str,
            "name": str,
            "level": str,
            "synthetic": bool,
        },
        "HRPolicy": {
            "policy_id": str,
            "title": str,
            "source_file": str,
            "section_heading": str,
            "topics": (list, str),
            "synthetic": bool,
        },
        "RetentionStrategy": {
            "strategy_id": str,
            "name": str,
            "description": str,
            "synthetic": bool,
        },
    },
    "relationships": (
        ("Department", "HAS_ROLE", "JobRole"),
        ("Department", "OFFERS", "Benefit"),
        ("Department", "GOVERNED_BY", "HRPolicy"),
        ("JobRole", "RECOMMENDS", "TrainingProgram"),
        ("HRPolicy", "SUPPORTS", "RetentionStrategy"),
        ("TrainingProgram", "SUPPORTS", "RetentionStrategy"),
        ("Benefit", "DEFINED_IN", "HRPolicy"),
    ),
    "relationship_properties": {
        ("HRPolicy", "SUPPORTS", "RetentionStrategy"): ("basis",),
    },
    "constraints": (
        ("Department", "name"),
        ("JobRole", "name"),
        ("Benefit", "benefit_id"),
        ("TrainingProgram", "program_id"),
        ("HRPolicy", "policy_id"),
        ("RetentionStrategy", "strategy_id"),
    ),
}


def apply_schema(driver) -> None:
    """Create the graph's uniqueness constraints if they do not exist."""
    with driver.session(database=config.NEO4J_DATABASE) as session:
        for label, property_name in SCHEMA["constraints"]:
            session.run(
                f"CREATE CONSTRAINT {label.lower()}_{property_name}_unique "
                f"IF NOT EXISTS FOR (n:{label}) REQUIRE n.{property_name} IS UNIQUE"
            ).consume()
