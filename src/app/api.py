"""HTTP API for searching the HR document index and conversing with the HR agent."""
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent.graph import build_graph
from src.agent.state import AgentState
from src.app.chat_service import (
    extract_ask_user_prompt,
    extract_limitations,
    extract_sources,
    run_agent_turn,
)
from src.vector_db.retriever import search_hr_policies

app = FastAPI(title="HR Assistant API")

_MAX_SESSIONS = 200
_SESSIONS: dict[str, AgentState] = {}
_AGENT_GRAPH: Any = None


def get_agent_graph():
    """Lazily compile and cache the LangGraph workflow."""
    global _AGENT_GRAPH
    if _AGENT_GRAPH is None:
        _AGENT_GRAPH = build_graph()
    return _AGENT_GRAPH


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=4, ge=1, le=20)
    filters: dict | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    employee_features: dict[str, Any] | None = None
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    awaiting_user: bool
    follow_up: dict[str, Any] | None = None
    sources: list[dict[str, Any]]
    limitations: list[str]
    tool_results: list[dict[str, Any]]
    iteration_count: int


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


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Run one conversational turn of the LangGraph HR assistant."""
    session_id = request.session_id or uuid4().hex
    existing_state = _SESSIONS.get(session_id)

    state = run_agent_turn(
        question=request.question,
        employee_features=request.employee_features,
        state=existing_state,
        graph=get_agent_graph(),
    )

    if session_id not in _SESSIONS and len(_SESSIONS) >= _MAX_SESSIONS:
        oldest_key = next(iter(_SESSIONS))
        _SESSIONS.pop(oldest_key, None)
    _SESSIONS[session_id] = state

    awaiting = bool(state.get("awaiting_user"))
    tool_results = list(state.get("tool_results") or [])
    iteration_count = int(state.get("iteration_count") or 0)
    follow_up = extract_ask_user_prompt(tool_results) if awaiting else None

    return ChatResponse(
        session_id=session_id,
        answer=str(state.get("final_answer") or ""),
        awaiting_user=awaiting,
        follow_up=follow_up,
        sources=extract_sources(tool_results),
        limitations=extract_limitations(tool_results, iteration_count),
        tool_results=tool_results,
        iteration_count=iteration_count,
    )
