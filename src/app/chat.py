"""Browser chat endpoints for the existing HR agent."""
import secrets
import time
from dataclasses import dataclass, field
from threading import Lock

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from src.ml.feature_extraction import parse_employee_message

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=16000)
    features: dict | None = None
    conversation: str | None = None
    example: bool = False


@dataclass
class Conversation:
    history: list = field(default_factory=list)
    state: dict | None = None
    touched: float = field(default_factory=time.monotonic)
    lock: Lock = field(default_factory=Lock)


# Tokens live in tab memory. Expire inactive conversations when handling requests.
conversations: dict[str, Conversation] = {}
registry_lock = Lock()


def summarize(state):
    """Build display evidence from successful tool calls in this analysis."""
    answer = {"role": "assistant", "text": state["final_answer"]}
    sources = {}
    for call in state["tool_results"]:
        result = call["result"]
        if not result["success"]:
            continue
        data = result["data"]
        if call["tool"] == "ml_prediction":
            score = data["probability"]
            answer.update(score=score, status="Elevated" if data["attrition"].lower() == "yes" else "Low risk")
            sources["ML model"] = f"Attrition risk score {score}"
        elif call["tool"] == "vector_search":
            sources["ChromaDB"] = f"Policy passages returned: {len(data['documents'])}"
        elif call["tool"] == "graph_search":
            sources["Neo4j"] = f"Matching graph records: {len(data['results'])}"
    answer["sources"] = list(sources.items())
    if state.get("employee_features") and any(call["tool"] == "ml_prediction" for call in state["tool_results"]):
        answer["employee_features"] = state["employee_features"]
    if state["awaiting_user"]:
        answer["text"] = state["tool_results"][-1]["result"]["data"]["question"]
    return answer


def respond(request: ChatRequest, conversation: Conversation):
    from langchain_core.messages import AIMessage, HumanMessage

    from src.agent.graph import build_graph
    from src.agent.state import create_initial_state

    question = request.question
    previous = conversation.state
    attached = request.features
    features = attached if attached is not None else (previous or {}).get("employee_features", {})
    if previous and previous["awaiting_user"]:
        if attached is None:
            features = {**features, **parse_employee_message(question)}
        state = {**previous, "messages": [*previous["messages"], HumanMessage(content=question)],
                 "employee_features": features, "awaiting_user": False}
    else:
        state = create_initial_state(question, features)
        history = []
        for turn in conversation.history:
            message = HumanMessage if turn["role"] == "user" else AIMessage
            history.append(message(content=turn["text"]))
        if request.example and not conversation.history and question in {"Why is the risk elevated?", "Compare with team average"}:
            history.append(AIMessage(content=(
                "The user is following up on the illustrative Maya Chen example. Its example score "
                "was 0.72, with workload changes, tenure and limited internal mobility mentioned. "
                "No real employee record or team average was supplied."
            )))
        state["messages"] = history + state["messages"]
    completed = build_graph().invoke(state)
    reply = summarize(completed)
    conversation.state = completed
    conversation.history.extend([
        {"role": "user", "text": question},
        {"role": "assistant", "text": reply["text"]},
    ])
    return reply


@router.post("/chat")
def chat(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(422, "Enter a question.")
    now = time.monotonic()
    with registry_lock:
        expired = [key for key, value in conversations.items()
                   if now - value.touched > 3600 and not value.lock.locked()]
        for key in expired:
            del conversations[key]
        token = request.conversation or secrets.token_urlsafe(32)
        if request.conversation and token not in conversations:
            raise HTTPException(410, "Conversation expired. Start a new conversation.")
        convo = conversations.setdefault(token, Conversation())
        convo.touched = now
    with convo.lock:
        try:
            reply = respond(request, convo)
        except Exception as exc:
            if not request.conversation:
                with registry_lock:
                    conversations.pop(token, None)
            raise HTTPException(503, "I couldn’t complete that analysis. Try again, or include the employee ID.") from exc
        convo.touched = time.monotonic()
    return {"conversation": token, "answer": reply}


class ResetRequest(BaseModel):
    conversation: str


@router.post("/chat/reset")
def reset(request: ResetRequest):
    with registry_lock:
        conversations.pop(request.conversation, None)
    return {"ok": True}
