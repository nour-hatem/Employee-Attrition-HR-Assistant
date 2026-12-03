"""Small HTTP API for searching the HR document index."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.vector_db.retriever import search_hr_policies

app = FastAPI(title="HR Assistant RAG API")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)
    filters: dict | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
def search(request: SearchRequest):
    """Return relevant HR passages and their source details."""
    result = search_hr_policies(request.query, filters=request.filters, k=request.k)
    if not result["success"]:
        error = result["error"]
        status = 400 if error["code"] in {"empty_query", "invalid_k"} else 503
        raise HTTPException(status_code=status, detail=error)
    return result
