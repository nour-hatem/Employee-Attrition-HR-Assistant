"""Unit tests for shared chat_service helpers."""
from unittest.mock import MagicMock

from src.app.chat_service import (
    build_fallback_answer,
    extract_ask_user_prompt,
    extract_limitations,
    extract_sources,
    run_agent_turn,
)


def test_extract_sources_deduplicates_rag_and_graph():
    rag_doc = {
        "text": "20 days PTO",
        "source": "sample/basecamp-handbook/benefits-and-perks.md",
        "page": None,
        "policy_id": "RAG-37S-010",
        "metadata": {
            "section": "Paid Time Off",
            "is_sample": True,
            "policy_id": "RAG-37S-010",
        },
    }
    tool_results = [
        {
            "tool": "vector_search",
            "args": {"query": "PTO"},
            "result": {"success": True, "data": {"documents": [rag_doc, rag_doc]}, "error": None},
        },
        {
            "tool": "graph_search",
            "args": {"question_type": "policy_details", "parameters": {"policy_id": "RAG-37S-010"}},
            "result": {
                "success": True,
                "data": {
                    "results": [
                        {
                            "entity": "Paid Time Off",
                            "relationship": "SUPPORTS",
                            "properties": {
                                "policy_id": "RAG-37S-010",
                                "title": "Paid Time Off",
                                "source_file": "sample/basecamp-handbook/benefits-and-perks.md",
                                "section_heading": "Paid Time Off",
                            },
                            "relationship_properties": {"basis": "inferred"},
                        }
                    ]
                },
                "error": None,
            },
        },
    ]

    sources = extract_sources(tool_results)
    assert len(sources) == 2
    assert sources[0]["type"] == "rag"
    assert sources[0]["policy_id"] == "RAG-37S-010"
    assert sources[1]["type"] == "graph"
    assert sources[1]["basis"] == "inferred"


def test_extract_limitations_covers_synthetic_inferred_benefits_and_errors():
    tool_results = [
        {
            "tool": "graph_search",
            "args": {"question_type": "benefits_for_department", "parameters": {"department": "Ops"}},
            "result": {
                "success": True,
                "data": {
                    "results": [
                        {"entity": "Medical Insurance", "relationship": "OFFERS", "properties": {}}
                    ]
                },
                "error": None,
            },
        },
        {
            "tool": "graph_search",
            "args": {"question_type": "training_for_department", "parameters": {"department": "Ops"}},
            "result": {"success": True, "data": {"results": []}, "error": None},
        },
        {
            "tool": "vector_search",
            "args": {"query": "x"},
            "result": {
                "success": False,
                "data": None,
                "error": {"code": "retrieval_failed", "message": "Policy search failed."},
            },
        },
    ]

    limitations = extract_limitations(tool_results, iteration_count=5, max_iterations=5)
    joined = "\n".join(limitations).lower()
    assert "company-wide" in joined
    assert "no matching records" in joined
    assert "synthetic sample fixtures" in joined
    assert "retrieval_failed" in joined
    assert "iteration limit" in joined


def test_extract_ask_user_prompt_returns_latest():
    tool_results = [
        {
            "tool": "ask_user",
            "args": {},
            "result": {"success": True, "data": {"question": "First?", "missing_fields": []}, "error": None},
        },
        {
            "tool": "ask_user",
            "args": {},
            "result": {
                "success": True,
                "data": {"question": "Second?", "missing_fields": ["Age", "OverTime"]},
                "error": None,
            },
        },
    ]
    assert extract_ask_user_prompt(tool_results) == {
        "question": "Second?",
        "missing_fields": ["Age", "OverTime"],
    }


def test_build_fallback_answer_and_run_agent_turn():
    fake_graph = MagicMock()
    fake_graph.invoke.side_effect = lambda s: {**s, "final_answer": "ok"}

    first = run_agent_turn("Hello", employee_features={"Age": 40}, graph=fake_graph)
    assert first["employee_features"] == {"Age": 40}
    assert first["final_answer"] == "ok"

    paused = {**first, "awaiting_user": True, "final_answer": ""}
    resumed = run_agent_turn("Here is OverTime", employee_features={"OverTime": "Yes"}, state=paused, graph=fake_graph)
    assert resumed["employee_features"] == {"Age": 40, "OverTime": "Yes"}
    assert resumed["awaiting_user"] is False

    summary = build_fallback_answer("Question?", [], iteration_count=0)
    assert "No supporting tool results were available" in summary


def test_streamlit_pure_helpers():
    from src.app.streamlit_app import (
        extract_ml_prediction,
        extract_tool_errors,
        format_latency_caption,
        get_preset_features,
        parse_employee_json,
    )

    high = get_preset_features("Sample High-Risk (IBM HR synthetic)")
    assert high["OverTime"] == "Yes"
    assert parse_employee_json('{"Age": 40}') == ({"Age": 40}, None)
    assert parse_employee_json("{bad")[0] is None
    assert parse_employee_json("[1, 2]")[0] is None

    ml_payload = {"attrition": "Yes", "probability": 0.87}
    tr = [
        {"tool": "ml_prediction", "result": {"success": True, "data": ml_payload}},
        {
            "tool": "graph_search",
            "result": {"success": False, "error": {"code": "graph_unavailable", "message": "down"}},
        },
    ]
    assert extract_ml_prediction(tr) == ml_payload
    assert extract_tool_errors(tr) == [
        {"tool": "graph_search", "code": "graph_unavailable", "message": "down"}
    ]
    assert format_latency_caption(None, tr, 2) == ""
    assert (
        format_latency_caption(4.123, tr, 2)
        == "⏱️ Response time: 4.12s · Tools: ml_prediction, graph_search · Steps: 2"
    )
    assert (
        format_latency_caption(1.85, [], 0)
        == "⏱️ Response time: 1.85s · Direct response (no tools)"
    )
