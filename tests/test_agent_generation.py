"""Unit tests for grounded generation_node and fallback behavior."""
import json
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.nodes import GENERATION_PROMPT, generation_node
from src.agent.state import MAX_ITERATIONS, create_initial_state


class _FakeGenerationLLM:
    def __init__(self, reply=None, exc=None):
        self.reply = reply
        self.exc = exc
        self.last_messages = None

    def invoke(self, messages):
        self.last_messages = messages
        if self.exc is not None:
            raise self.exc
        return self.reply


def test_generation_node_uses_llm_with_grounded_payload():
    fake = _FakeGenerationLLM(
        reply=AIMessage(
            content="Predicted attrition is Yes (87.5%).\n\n### Sources\n- RAG: `sample/basecamp-handbook/benefits-and-perks.md` [`RAG-37S-010`]"
        )
    )
    state = {
        **create_initial_state("What is the attrition risk and PTO policy?"),
        "tool_results": [
            {
                "tool": "ml_prediction",
                "args": {},
                "result": {
                    "success": True,
                    "data": {
                        "attrition": "Yes",
                        "probability": 0.8753,
                        "top_factors": [
                            {
                                "feature": "OverTime",
                                "value": "Yes",
                                "impact": 0.21,
                                "direction": "increases_risk",
                            }
                        ],
                    },
                    "error": None,
                },
            },
            {
                "tool": "vector_search",
                "args": {"query": "PTO"},
                "result": {
                    "success": True,
                    "data": {
                        "documents": [
                            {
                                "text": "20 days of vacation",
                                "source": "sample/basecamp-handbook/benefits-and-perks.md",
                                "page": None,
                                "policy_id": "RAG-37S-010",
                                "metadata": {
                                    "section": "Paid Time Off",
                                    "is_sample": True,
                                    "policy_id": "RAG-37S-010",
                                },
                            }
                        ],
                        "count": 1,
                    },
                    "error": None,
                },
            },
        ],
        "iteration_count": 2,
    }

    with patch("src.agent.nodes.get_llm", return_value=fake):
        out = generation_node(state)

    assert isinstance(fake.last_messages[0], SystemMessage)
    assert fake.last_messages[0].content == GENERATION_PROMPT
    payload = json.loads(fake.last_messages[1].content)
    assert payload["question"] == "What is the attrition risk and PTO policy?"
    assert len(payload["sources"]) == 1
    assert payload["sources"][0]["policy_id"] == "RAG-37S-010"
    assert len(payload["limitations"]) >= 2
    assert "Predicted attrition is Yes" in out["final_answer"]
    assert "### Limitations" in out["final_answer"]
    assert out["messages"][-1].content == out["final_answer"]


def test_generation_node_fallback_never_leaks_secret_and_surfaces_evidence():
    fake = _FakeGenerationLLM(exc=RuntimeError("SECRET_TOKEN_XYZ"))
    state = {
        **create_initial_state("Check policy and retention strategies"),
        "tool_results": [
            {
                "tool": "ml_prediction",
                "args": {},
                "result": {
                    "success": True,
                    "data": {"attrition": "No", "probability": 0.1462},
                    "error": None,
                },
            },
            {
                "tool": "vector_search",
                "args": {"query": "sabbatical"},
                "result": {
                    "success": True,
                    "data": {
                        "documents": [
                            {
                                "text": "6-week paid sabbatical every 3 years",
                                "source": "sample/basecamp-handbook/benefits-and-perks.md",
                                "page": None,
                                "policy_id": "RAG-37S-011",
                                "metadata": {
                                    "section": "Sabbatical",
                                    "is_sample": True,
                                    "policy_id": "RAG-37S-011",
                                },
                            }
                        ],
                        "count": 1,
                    },
                    "error": None,
                },
            },
            {
                "tool": "graph_search",
                "args": {
                    "question_type": "policy_details",
                    "parameters": {"policy_id": "RAG-37S-011"},
                },
                "result": {
                    "success": True,
                    "data": {
                        "results": [
                            {
                                "entity": "Sabbatical",
                                "relationship": "SUPPORTS",
                                "properties": {
                                    "policy_id": "RAG-37S-011",
                                    "title": "Sabbatical",
                                    "source_file": "sample/basecamp-handbook/benefits-and-perks.md",
                                    "section_heading": "Sabbatical",
                                },
                                "relationship_properties": {"basis": "inferred"},
                            }
                        ]
                    },
                    "error": None,
                },
            },
            {
                "tool": "graph_search",
                "args": {
                    "question_type": "roles_in_department",
                    "parameters": {"department": "QA"},
                },
                "result": {
                    "success": False,
                    "data": None,
                    "error": {
                        "code": "graph_unavailable",
                        "message": "The HR knowledge graph is unavailable.",
                    },
                },
            },
        ],
        "iteration_count": MAX_ITERATIONS,
    }

    with patch("src.agent.nodes.get_llm", return_value=fake):
        out = generation_node(state)

    answer = out["final_answer"]
    assert "SECRET_TOKEN_XYZ" not in answer
    assert "RAG-37S-011" in answer
    assert "sample" in answer.lower()
    assert "inferred" in answer.lower()
    assert "graph_unavailable" in answer
    assert "iteration limit" in answer.lower()
    assert "not an automated employment decision" in answer.lower()


def test_generation_node_empty_tool_results_fallback():
    fake = _FakeGenerationLLM(exc=ValueError("Missing GOOGLE_API_KEY"))
    state = create_initial_state("Hello?")

    with patch("src.agent.nodes.get_llm", return_value=fake):
        out = generation_node(state)

    assert "No supporting tool results were available" in out["final_answer"]
    assert "language model was unavailable" in out["final_answer"]
    assert isinstance(out["messages"][-1], AIMessage)


def test_generation_node_429_quota_fallback_sanitizes_secret():
    fake = _FakeGenerationLLM(
        exc=RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded SECRET_KEY_999")
    )
    state = create_initial_state("hi")

    with patch("src.agent.nodes.get_llm", return_value=fake):
        out = generation_node(state)

    answer = out["final_answer"]
    assert "SECRET_KEY_999" not in answer
    assert "rate limit or daily quota (429)" in answer
    assert "No supporting tool results were available" in answer
