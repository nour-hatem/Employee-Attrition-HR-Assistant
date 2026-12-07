"""Tests for natural-language employee feature extraction and baseline imputation."""
from unittest.mock import patch

from langchain_core.messages import AIMessage

from src.agent.graph import build_graph
from src.agent.state import create_initial_state
from src.app.chat_service import extract_limitations
from src.ml.feature_extraction import (
    DEFAULT_EMPLOYEE_BASELINE,
    apply_baseline_defaults,
    extract_features_from_text,
)
from src.ml.predict import predict_attrition


def test_extract_features_from_natural_language():
    text = (
        "Check attrition risk for a 26-year-old single female laboratory technician "
        "in Research & Development who earns $2,450/month, works overtime, travels frequently, "
        "has work-life balance 1, lives 24 miles from home, and has 1 year at the company."
    )
    extracted = extract_features_from_text(text)

    assert extracted["Age"] == 26
    assert extracted["MaritalStatus"] == "Single"
    assert extracted["Gender"] == "Female"
    assert extracted["JobRole"] == "Laboratory Technician"
    assert extracted["Department"] == "Research & Development"
    assert extracted["MonthlyIncome"] == 2450
    assert extracted["OverTime"] == "Yes"
    assert extracted["BusinessTravel"] == "Travel_Frequently"
    assert extracted["WorkLifeBalance"] == 1
    assert extracted["DistanceFromHome"] == 24
    assert extracted["YearsAtCompany"] == 1


def test_extract_features_key_value_pairs():
    text = "Age: 45, Department=Sales, OverTime: No, MonthlyIncome: 12000, JobSatisfaction=4"
    extracted = extract_features_from_text(text)

    assert extracted == {
        "Age": 45,
        "Department": "Sales",
        "OverTime": "No",
        "MonthlyIncome": 12000,
        "JobSatisfaction": 4,
    }


def test_extract_features_returns_empty_for_generic_prompts():
    for prompt in [
        "Check risk",
        "Will this employee leave?",
        "What is the PTO policy?",
        "Provided features",
        "hi",
    ]:
        assert extract_features_from_text(prompt) == {}


def test_apply_baseline_defaults_infers_coherent_department():
    complete, imputed = apply_baseline_defaults({"JobRole": "Sales Representative", "OverTime": "Yes"})
    assert complete["Department"] == "Sales"
    assert complete["OverTime"] == "Yes"
    assert "JobRole" not in imputed
    assert "OverTime" not in imputed
    assert len(complete) == len(DEFAULT_EMPLOYEE_BASELINE)
    assert len(imputed) == len(DEFAULT_EMPLOYEE_BASELINE) - 2


def test_predict_attrition_allow_defaults_behavior():
    # Empty dict still fails even when allow_defaults=True
    empty_res = predict_attrition({}, allow_defaults=True)
    assert empty_res["success"] is False
    assert empty_res["error"]["code"] == "missing_features"

    # Partial dict fails by default when allow_defaults=False
    strict_res = predict_attrition({"Age": 41}, allow_defaults=False)
    assert strict_res["success"] is False
    assert strict_res["error"]["code"] == "missing_features"

    # Partial dict succeeds when allow_defaults=True
    imputed_res = predict_attrition(
        {"Age": 26, "OverTime": "Yes", "MonthlyIncome": 2450},
        include_explanation=True,
        allow_defaults=True,
    )
    assert imputed_res["success"] is True
    assert imputed_res["data"]["attrition"] in {"Yes", "No"}
    assert imputed_res["data"]["imputed_count"] == 27
    assert len(imputed_res["data"]["imputed_fields"]) == 27
    assert imputed_res["data"]["provided_fields"] == ["Age", "MonthlyIncome", "OverTime"]
    assert len(imputed_res["data"]["top_factors"]) == 5


def test_end_to_end_graph_extracts_natural_language_features():
    step = {"n": 0}

    def scripted(state):
        step["n"] += 1
        if step["n"] == 1:
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "ml_prediction", "args": {}, "id": "c_nl_1"}],
                    )
                ]
            }
        return {"messages": [AIMessage(content="Done.")]}

    prompt = (
        "Is a 26-year-old single male sales representative earning $2,500/month "
        "who works overtime at risk of leaving?"
    )
    with patch("src.agent.nodes.get_llm", side_effect=ValueError("Missing GOOGLE_API_KEY")):
        result = build_graph(decision_fn=scripted).invoke(create_initial_state(prompt))

    assert result["tool_results"][0]["result"]["success"] is True
    assert result["employee_features"]["Age"] == 26
    assert result["employee_features"]["JobRole"] == "Sales Representative"
    assert result["employee_features"]["OverTime"] == "Yes"
    limitations = extract_limitations(result["tool_results"], result["iteration_count"])
    assert any("baseline defaults" in note.lower() for note in limitations)
