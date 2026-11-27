"""Predefined, parameterized Neo4j queries."""


def query_hr_graph(question_type: str, parameters: dict | None = None) -> dict:
    """Return structured relationship results for an approved question type."""
    return {"success": False, "data": None, "error": {"code": "not_configured", "message": "Configure Neo4j queries first."}}
