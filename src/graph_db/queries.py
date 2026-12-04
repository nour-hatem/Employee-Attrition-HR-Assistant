"""Static, parameterized Neo4j queries for HR graph questions."""

import re

from src.graph_db.connection import GraphConnectionError, close_driver, get_driver
from src.utils import config

POLICY_ID_PATTERN = re.compile(r"^RAG-37S-\d{3}$")
_NORMALIZE_DEPARTMENT = "replace(toLower(trim(d.name)), '\\\\s+', ' ')"
_NORMALIZE_ROLE = "replace(toLower(trim(j.name)), '\\\\s+', ' ')"
_NORMALIZE_DEPARTMENT_ALIAS = "replace(toLower(trim(alias)), '\\\\s+', ' ')"
_NORMALIZE_ROLE_ALIAS = "replace(toLower(trim(alias)), '\\\\s+', ' ')"


def _department_match() -> str:
    return (
        f"{_NORMALIZE_DEPARTMENT} = $department OR any(alias IN d.aliases "
        f"WHERE {_NORMALIZE_DEPARTMENT_ALIAS} = $department)"
    )


def _role_match() -> str:
    return (
        f"{_NORMALIZE_ROLE} = $job_role OR any(alias IN j.aliases "
        f"WHERE {_NORMALIZE_ROLE_ALIAS} = $job_role)"
    )


DEPARTMENT_MATCH = _department_match()
ROLE_MATCH = _role_match()
QUESTION_REGISTRY = {
    "training_for_department": {
        "cypher": f"""
            MATCH (d:Department)-[:HAS_ROLE]->(:JobRole)-[:RECOMMENDS]->(p:TrainingProgram)
            WHERE {DEPARTMENT_MATCH}
            RETURN DISTINCT p.name AS entity, 'RECOMMENDS' AS relationship, properties(p) AS properties
            ORDER BY entity
        """,
        "required_params": ("department",),
        "description": "Find synthetic training programs recommended for roles in a department.",
    },
    "training_for_role": {
        "cypher": f"""
            MATCH (j:JobRole)-[:RECOMMENDS]->(p:TrainingProgram)
            WHERE {ROLE_MATCH}
            RETURN p.name AS entity, 'RECOMMENDS' AS relationship, properties(p) AS properties
            ORDER BY entity
        """,
        "required_params": ("job_role",),
        "description": "Find training programs recommended for a job role.",
    },
    "benefits_for_department": {
        "cypher": f"""
            MATCH (d:Department)-[:OFFERS]->(b:Benefit)
            WHERE {DEPARTMENT_MATCH}
            RETURN b.name AS entity, 'OFFERS' AS relationship, properties(b) AS properties
            ORDER BY entity
        """,
        "required_params": ("department",),
        "description": "Find company-wide benefits offered in a department.",
    },
    "roles_in_department": {
        "cypher": f"""
            MATCH (d:Department)-[:HAS_ROLE]->(j:JobRole)
            WHERE {DEPARTMENT_MATCH}
            RETURN j.name AS entity, 'HAS_ROLE' AS relationship, properties(j) AS properties
            ORDER BY entity
        """,
        "required_params": ("department",),
        "description": "Find handbook job titles in a department.",
    },
    "policies_for_strategy": {
        "cypher": f"""
            MATCH (p:HRPolicy)-[r:SUPPORTS]->(s:RetentionStrategy)
            WHERE replace(toLower(trim(s.name)), '\\\\s+', ' ') = $strategy
               OR replace(toLower(trim(s.strategy_id)), '\\\\s+', ' ') = $strategy
            RETURN p.title AS entity, 'SUPPORTS' AS relationship, properties(p) AS properties,
                   CASE WHEN r.basis IS NULL THEN null ELSE {{basis: r.basis}} END AS relationship_properties
            ORDER BY entity
        """,
        "required_params": ("strategy",),
        "description": "Find policies tagged retention-related and inferred to support a strategy.",
    },
    "retention_resources_for_department": {
        "cypher": f"""
            MATCH (d:Department)
            WHERE {DEPARTMENT_MATCH}
            CALL {{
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
            }}
            RETURN DISTINCT entity, relationship, properties
            ORDER BY relationship, entity
        """,
        "required_params": ("department",),
        "description": "Aggregate benefits, training programs, and synthetic retention strategies for a department.",
    },
    "policies_for_department": {
        "cypher": f"""
            MATCH (d:Department)
            WHERE {DEPARTMENT_MATCH}
            CALL {{
                WITH d
                MATCH (d)-[:GOVERNED_BY]->(p:HRPolicy)
                RETURN p, 'GOVERNED_BY' AS relationship
                UNION
                WITH d
                MATCH (:Benefit)-[:DEFINED_IN]->(p:HRPolicy)
                RETURN p, 'DEFINED_IN' AS relationship
            }}
            RETURN DISTINCT p.title AS entity, relationship, properties(p) AS properties
            ORDER BY entity
        """,
        "required_params": ("department",),
        "description": "Find department career policies and company-wide benefit policies.",
    },
    "policy_details": {
        "cypher": """
            MATCH (p:HRPolicy {policy_id: $policy_id})
            RETURN p.title AS entity, 'POLICY_DETAILS' AS relationship, properties(p) AS properties,
                   null AS relationship_properties
            UNION ALL
            MATCH (b:Benefit)-[:DEFINED_IN]->(p:HRPolicy {policy_id: $policy_id})
            RETURN b.name AS entity, 'DEFINED_IN' AS relationship, properties(b) AS properties,
                   null AS relationship_properties
            UNION ALL
            MATCH (p:HRPolicy {policy_id: $policy_id})-[r:SUPPORTS]->(s:RetentionStrategy)
            RETURN s.name AS entity, 'SUPPORTS' AS relationship, properties(s) AS properties,
                   CASE WHEN r.basis IS NULL THEN null ELSE {basis: r.basis} END AS relationship_properties
        """,
        "required_params": ("policy_id",),
        "description": "Resolve a RAG policy ID to its graph policy, benefits, and inferred strategies.",
    },
}


def list_question_types() -> dict:
    """Return descriptions and required parameters for registered questions."""
    return {
        name: {
            "required_params": list(spec["required_params"]),
            "description": spec["description"],
        }
        for name, spec in QUESTION_REGISTRY.items()
    }


def _error(code: str, message: str) -> dict:
    return {"success": False, "data": None, "error": {"code": code, "message": message}}


def _normalize_parameter(value: str) -> str:
    return " ".join(value.split()).lower()


def _is_graph_connectivity_error(error: Exception) -> bool:
    """Identify Neo4j connection errors, including wrapped driver exceptions."""
    try:
        from neo4j.exceptions import ServiceUnavailable, SessionExpired
    except ImportError:
        return False

    current = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ServiceUnavailable, SessionExpired)):
            return True
        current = current.__cause__ or current.__context__
    return False


def query_hr_graph(question_type: str, parameters: dict | None = None) -> dict:
    """Execute an approved graph question and return structured entity results."""
    try:
        if question_type is None or not isinstance(question_type, str) or question_type not in QUESTION_REGISTRY:
            return _error("invalid_question_type", "The requested graph question type is not supported.")
        if parameters is None:
            return _error("invalid_parameters", "Parameters must be provided as an object.")
        if not isinstance(parameters, dict):
            return _error("invalid_parameters", "Parameters must be provided as an object.")

        spec = QUESTION_REGISTRY[question_type]
        unexpected = set(parameters) - set(spec["required_params"])
        if unexpected:
            return _error(
                "invalid_parameters",
                "Unknown parameter key(s): " + ", ".join(sorted(unexpected)),
            )
        cleaned = {}
        for name in spec["required_params"]:
            value = parameters.get(name)
            if not isinstance(value, str) or not value.strip():
                return _error("invalid_parameters", f"Parameter '{name}' must be a non-empty string.")
            if len(value) > 200:
                return _error("invalid_parameters", f"Parameter '{name}' must be at most 200 characters.")
            normalized = _normalize_parameter(value)
            if name == "policy_id" and not POLICY_ID_PATTERN.fullmatch(value.strip()):
                return _error("invalid_parameters", "policy_id must match RAG-37S-###.")
            cleaned[name] = value.strip() if name == "policy_id" else normalized
    except Exception:
        return _error("invalid_parameters", "The supplied graph question parameters are invalid.")

    driver = None
    try:
        driver = get_driver()
        with driver.session(database=config.NEO4J_DATABASE) as session:
            records = session.run(spec["cypher"], **cleaned)
            results = []
            for record in records:
                properties = dict(record["properties"] or {})
                if record["relationship"] in {"GOVERNED_BY", "DEFINED_IN", "SUPPORTS", "POLICY_DETAILS"} and (
                    "policy_id" in properties
                ):
                    properties = {
                        "policy_id": properties.get("policy_id"),
                        "title": properties.get("title"),
                        "source_file": properties.get("source_file"),
                        "section_heading": properties.get("section_heading"),
                        **properties,
                    }
                results.append(
                    {
                        **{
                            "entity": record["entity"],
                            "relationship": record["relationship"],
                            "properties": properties,
                        },
                        **(
                            {"relationship_properties": dict(record["relationship_properties"])}
                            if record.get("relationship_properties") is not None
                            else {}
                        ),
                    }
                )
        data = {"results": results}
        if not results:
            data["note"] = "No matching graph records were found."
        return {"success": True, "data": data, "error": None}
    except GraphConnectionError:
        return _error("graph_unavailable", "The HR knowledge graph is unavailable.")
    except Exception as exc:
        if _is_graph_connectivity_error(exc):
            return _error("graph_unavailable", "The HR knowledge graph is unavailable.")
        return _error("query_failed", "The HR graph query could not be completed.")
    finally:
        if driver is not None:
            try:
                close_driver(driver)
            except Exception:
                pass
