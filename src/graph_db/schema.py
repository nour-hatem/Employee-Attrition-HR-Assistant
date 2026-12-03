"""Neo4j labels, properties, relationships, and constraints."""

from src.utils import config

SCHEMA = {
    "nodes": {
        "Department": ("name", "aliases"),
        "JobRole": ("name", "aliases"),
        "Benefit": ("benefit_id", "name", "description"),
        "TrainingProgram": ("program_id", "name", "level", "synthetic"),
        "HRPolicy": ("policy_id", "title", "source", "section"),
        "RetentionStrategy": ("strategy_id", "name", "description", "synthetic"),
    },
    "relationships": (
        ("Department", "HAS_ROLE", "JobRole"),
        ("Department", "OFFERS", "Benefit"),
        ("JobRole", "RECOMMENDS", "TrainingProgram"),
        ("HRPolicy", "SUPPORTS", "RetentionStrategy"),
        ("TrainingProgram", "SUPPORTS", "RetentionStrategy"),
        ("Benefit", "DEFINED_IN", "HRPolicy"),
    ),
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
