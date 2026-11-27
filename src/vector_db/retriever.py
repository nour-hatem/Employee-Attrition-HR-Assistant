"""ChromaDB retrieval interface."""


def search_hr_policies(query: str, filters: dict | None = None, k: int = 4) -> dict:
    """Return relevant passages with source metadata; never invent policy text."""
    if not query or not query.strip():
        return {"success": False, "data": None, "error": {"code": "empty_query", "message": "A query is required."}}
    return {"success": False, "data": None, "error": {"code": "not_configured", "message": "Configure ChromaDB and the embedding model first."}}
