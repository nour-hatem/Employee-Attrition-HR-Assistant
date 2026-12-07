"""Find the most relevant HR passages in ChromaDB."""
import chromadb

from src.utils.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIRECTORY
from src.vector_db.embeddings import get_embedding_model


def search_hr_policies(query: str, filters: dict | None = None, k: int = 4) -> dict:
    """Return passages and source details for the agent's answer."""
    if not query or not query.strip():
        return {"success": False, "data": None, "error": {"code": "empty_query", "message": "A query is required."}}
    if k < 1:
        return {"success": False, "data": None, "error": {"code": "invalid_k", "message": "k must be at least 1."}}

    try:
        client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIRECTORY)
        collection = client.get_collection(CHROMA_COLLECTION_NAME, embedding_function=get_embedding_model())
        if collection.count() == 0:
            result = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        else:
            result = collection.query(
                query_texts=[query.strip()], n_results=k, where=filters or None,
                include=["documents", "metadatas", "distances"],
            )
    except Exception as error:
        return {"success": False, "data": None, "error": {"code": "retrieval_failed", "message": str(error)}}

    documents = result["documents"][0] or []
    metadatas = result["metadatas"][0] or []
    distances = result["distances"][0] or []
    matches = [
        {
            "text": text,
            "source": metadata.get("source", "unknown"),
            "page": metadata.get("page_number"),
            "policy_id": metadata.get("policy_id"),
            "metadata": metadata,
            "distance": distance,
        }
        for text, metadata, distance in zip(documents, metadatas, distances)
    ]
    return {"success": True, "data": {"documents": matches, "count": len(matches)}, "error": None}
