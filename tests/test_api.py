"""Tests for the RAG and HR assistant HTTP API."""
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.agent.graph import build_graph
from src.app import api
from tests.test_agent_tools import SYNTHETIC_EMPLOYEE


def test_health_endpoint():
    response = TestClient(api.app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_search_endpoint_returns_retriever_result(monkeypatch):
    expected = {
        "success": True,
        "data": {"documents": [{"text": "Example policy", "source": "policy.md"}], "count": 1},
        "error": None,
    }
    calls = {}

    def fake_search(query, filters=None, k=4):
        calls.update(query=query, filters=filters, k=k)
        return expected

    monkeypatch.setattr(api, "search_hr_policies", fake_search)
    response = TestClient(api.app).post(
        "/search", json={"query": "What benefits are available?", "k": 3}
    )

    assert response.status_code == 200
    assert response.json() == expected
    assert calls == {"query": "What benefits are available?", "filters": None, "k": 3}


def test_chat_endpoint_direct_answer_and_validation(monkeypatch):
    api._SESSIONS.clear()
    client = TestClient(api.app)

    assert client.post("/chat", json={"question": ""}).status_code == 422

    def scripted(state):
        return {"messages": [AIMessage(content="Ready")]}

    monkeypatch.setattr(api, "get_agent_graph", lambda: build_graph(decision_fn=scripted))
    with patch("src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")):
        resp = client.post("/chat", json={"question": "What is our PTO policy?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"]
    assert body["awaiting_user"] is False
    assert body["follow_up"] is None
    assert "No supporting tool results were available" in body["answer"]


def test_chat_endpoint_pause_and_resume_with_session(monkeypatch):
    api._SESSIONS.clear()
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "ask_user",
                                "args": {
                                    "question": "Please provide employee features.",
                                    "missing_fields": ["Age"],
                                },
                                "id": "c1",
                            }
                        ],
                    )
                ]
            }
        if step["n"] == 2:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c2"}],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Done.")]}

    monkeypatch.setattr(api, "get_agent_graph", lambda: build_graph(decision_fn=scripted))
    client = TestClient(api.app)

    with patch("src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")):
        first = client.post("/chat", json={"question": "Check attrition risk"})
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["awaiting_user"] is True
        assert first_body["follow_up"] == {
            "question": "Please provide employee features.",
            "missing_fields": ["Age"],
        }

        second = client.post(
            "/chat",
            json={
                "session_id": first_body["session_id"],
                "question": "Provided features",
                "employee_features": SYNTHETIC_EMPLOYEE,
            },
        )
        assert second.status_code == 200
        second_body = second.json()
        assert second_body["session_id"] == first_body["session_id"]
        assert second_body["awaiting_user"] is False
        assert "Attrition Risk Signal" in second_body["answer"]
        assert "not an automated employment decision" in second_body["answer"]
