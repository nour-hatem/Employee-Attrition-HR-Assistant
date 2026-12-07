"""Unit tests for iteration trace logging."""
import json

from src.utils.logger import log_iteration_trace


def test_log_iteration_trace_writes_jsonl_for_all_tools(tmp_path):
    log_file = tmp_path / "agent_iterations.log"
    long_text = "A" * 260

    rec_rag = log_iteration_trace(
        iteration=1,
        selected_action="vector_search",
        tool_input={"query": "sabbatical", "k": 2},
        tool_output={
            "success": True,
            "data": {
                "count": 1,
                "documents": [
                    {
                        "source": "sample/basecamp-handbook/benefits-and-perks.md",
                        "page": None,
                        "policy_id": "RAG-37S-011",
                        "distance": 0.21,
                        "text": long_text,
                    }
                ],
            },
            "error": None,
        },
        log_path=log_file,
    )
    rec_graph = log_iteration_trace(
        iteration=2,
        selected_action="graph_search",
        tool_input={"question_type": "policy_details", "parameters": {"policy_id": "RAG-37S-011"}},
        tool_output={
            "success": True,
            "data": {"results": [{"entity": "Sabbatical", "relationship": "SUPPORTS"}]},
            "error": None,
        },
        log_path=log_file,
    )
    rec_ml = log_iteration_trace(
        iteration=3,
        selected_action="ml_prediction",
        tool_input={"Age": 26, "OverTime": "Yes", "MonthlyIncome": 2450},
        tool_output={
            "success": True,
            "data": {"attrition": "Yes", "probability": 0.72},
            "error": None,
        },
        log_path=log_file,
    )

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3

    assert lines[0]["iteration"] == 1
    assert lines[0]["selected_action"] == "vector_search"
    assert lines[0]["tool_input"] == {"query": "sabbatical", "k": 2}
    doc_text = lines[0]["tool_output"]["data"]["documents"][0]["text"]
    assert len(doc_text) == 200
    assert doc_text.endswith("...")
    assert rec_rag["tool_output"]["success"] is True

    assert lines[1]["iteration"] == 2
    assert lines[1]["selected_action"] == "graph_search"
    assert lines[1]["tool_output"]["data"]["count"] == 1
    assert rec_graph["selected_action"] == "graph_search"

    assert lines[2]["iteration"] == 3
    assert lines[2]["selected_action"] == "ml_prediction"
    assert lines[2]["tool_input"] == {
        "feature_count": 3,
        "provided_keys": ["Age", "MonthlyIncome", "OverTime"],
    }
    assert lines[2]["tool_output"]["data"]["attrition"] == "Yes"
    assert rec_ml["iteration"] == 3
