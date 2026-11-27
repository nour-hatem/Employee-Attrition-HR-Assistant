"""Neo4j schema and constraints."""

SCHEMA = {
    "nodes": ["Department", "JobRole", "Benefit", "TrainingProgram", "HRPolicy", "RetentionStrategy", "Employee"],
    "relationships": ["WORKS_IN", "HAS_ROLE", "OFFERS", "RECOMMENDS", "SUPPORTS"],
}
