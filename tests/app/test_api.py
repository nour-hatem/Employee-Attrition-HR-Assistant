"""Tests for the small RAG HTTP API."""
from fastapi.testclient import TestClient

from src.app import api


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
