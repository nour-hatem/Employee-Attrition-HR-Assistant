"""Predefined, parameterized Neo4j queries for HR graph questions."""

from src.graph_db.connection import GraphConnectionError, close_driver, get_driver
from src.utils import config


QUESTION_REGISTRY = {
    "training_for_department": {
        "cypher": """
            MATCH (d:Department)-[:HAS_ROLE]->(:JobRole)-[:RECOMMENDS]->(p:TrainingProgram)
            WHERE toLower(d.name) = toLower($department)
               OR any(alias IN d.aliases WHERE toLower(alias) = toLower($department))
            RETURN p.name AS entity, 'RECOMMENDS' AS relationship, properties(p) AS properties
            ORDER BY entity
        """,
        "required_params": ("department",),
        "description": "Find training programs recommended for roles in a department.",
    },
    "training_for_role": {
        "cypher": """
            MATCH (j:JobRole)-[:RECOMMENDS]->(p:TrainingProgram)
            WHERE toLower(j.name) = toLower($job_role)
               OR any(alias IN j.aliases WHERE toLower(alias) = toLower($job_role))
            RETURN p.name AS entity, 'RECOMMENDS' AS relationship, properties(p) AS properties
            ORDER BY entity
        """,
        "required_params": ("job_role",),
        "description": "Find training programs recommended for a job role.",
    },
    "benefits_for_department": {
        "cypher": """
            MATCH (d:Department)-[:OFFERS]->(b:Benefit)
            WHERE toLower(d.name) = toLower($department)
               OR any(alias IN d.aliases WHERE toLower(alias) = toLower($department))
            RETURN b.name AS entity, 'OFFERS' AS relationship, properties(b) AS properties
            ORDER BY entity
        """,
        "required_params": ("department",),
        "description": "Find benefits offered by a department.",
    },
    "roles_in_department": {
        "cypher": """
            MATCH (d:Department)-[:HAS_ROLE]->(j:JobRole)
            WHERE toLower(d.name) = toLower($department)
               OR any(alias IN d.aliases WHERE toLower(alias) = toLower($department))
            RETURN j.name AS entity, 'HAS_ROLE' AS relationship, properties(j) AS properties
            ORDER BY entity
        """,
        "required_params": ("department",),
        "description": "Find job roles in a department.",
    },
    "policies_for_strategy": {
        "cypher": """
            MATCH (p:HRPolicy)-[:SUPPORTS]->(s:RetentionStrategy)
            WHERE toLower(s.name) = toLower($strategy)
               OR toLower(s.strategy_id) = toLower($strategy)
            RETURN p.title AS entity, 'SUPPORTS' AS relationship, properties(p) AS properties
            ORDER BY entity
        """,
        "required_params": ("strategy",),
        "description": "Find HR policies linked to a retention strategy.",
    },
    "retention_resources_for_department": {
        "cypher": """
            MATCH (d:Department)
            WHERE toLower(d.name) = toLower($department)
               OR any(alias IN d.aliases WHERE toLower(alias) = toLower($department))
            CALL {
                WITH d
                MATCH (d)-[:OFFERS]->(b:Benefit)
                RETURN b.name AS entity, 'OFFERS' AS relationship, properties(b) AS properties
                UNION ALL
                WITH d
                MATCH (d)-[:HAS_ROLE]->(:JobRole)-[:RECOMMENDS]->(t:TrainingProgram)
                RETURN t.name AS entity, 'RECOMMENDS' AS relationship, properties(t) AS properties
                UNION ALL
                WITH d
                MATCH (d)-[:HAS_ROLE]->(:JobRole)-[:RECOMMENDS]->(:TrainingProgram)-[:SUPPORTS]->(s:RetentionStrategy)
                RETURN s.name AS entity, 'SUPPORTS' AS relationship, properties(s) AS properties
            }
            RETURN entity, relationship, properties
            ORDER BY relationship, entity
        """,
        "required_params": ("department",),
        "description": "Aggregate benefits, training programs, and retention strategies for a department.",
    },
}


def list_question_types() -> dict:
    """Return public descriptions and required parameters for graph questions."""
    return {
        name: {
            "required_params": list(spec["required_params"]),
            "description": spec["description"],
        }
        for name, spec in QUESTION_REGISTRY.items()
    }


def _error(code: str, message: str) -> dict:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


def query_hr_graph(question_type: str, parameters: dict | None = None) -> dict:
    """Execute an approved graph question and return a stable result shape."""
    if not isinstance(question_type, str) or question_type not in QUESTION_REGISTRY:
        return _error("invalid_question_type", "The requested graph question type is not supported.")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict):
        return _error("invalid_parameters", "Parameters must be provided as an object.")

    spec = QUESTION_REGISTRY[question_type]
    cleaned = {}
    for name in spec["required_params"]:
        value = parameters.get(name)
        if not isinstance(value, str) or not value.strip():
            return _error("invalid_parameters", f"Parameter '{name}' must be a non-empty string.")
        cleaned[name] = value.strip()

    driver = None
    try:
        driver = get_driver()
        with driver.session(database=config.NEO4J_DATABASE) as session:
            records = session.run(spec["cypher"], **cleaned)
            results = [
                {
                    "entity": record["entity"],
                    "relationship": record["relationship"],
                    "properties": dict(record["properties"] or {}),
                }
                for record in records
            ]
        data = {"results": results}
        if not results:
            data["note"] = "No matching graph records were found."
        return {"success": True, "data": data, "error": None}
    except GraphConnectionError:
        return _error("graph_unavailable", "The HR knowledge graph is unavailable.")
    except Exception:
        return _error("query_failed", "The HR graph query could not be completed.")
    finally:
        if driver is not None:
            try:
                close_driver(driver)
            except Exception:
                pass
