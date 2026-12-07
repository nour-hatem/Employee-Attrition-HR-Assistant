"""Tests for src/ml/predict.py and src/agent/tools.py."""
from pathlib import Path
from unittest.mock import patch

import pytest

from src.agent.tools import graph_search, ml_prediction, vector_search
from src.graph_db.connection import GraphConnectionError
from src.ml import predictor
from src.ml.predict import predict_attrition

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SYNTHETIC_EMPLOYEE = {
    "Age": 41,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 1102,
    "Department": "Sales",
    "DistanceFromHome": 1,
    "Education": 2,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 2,
    "Gender": "Female",
    "HourlyRate": 94,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Sales Executive",
    "JobSatisfaction": 4,
    "MaritalStatus": "Single",
    "MonthlyIncome": 5993,
    "MonthlyRate": 19479,
    "NumCompaniesWorked": 8,
    "OverTime": "Yes",
    "PercentSalaryHike": 11,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 1,
    "StockOptionLevel": 0,
    "TotalWorkingYears": 8,
    "TrainingTimesLastYear": 0,
    "WorkLifeBalance": 1,
    "YearsAtCompany": 6,
    "YearsInCurrentRole": 4,
    "YearsSinceLastPromotion": 0,
    "YearsWithCurrManager": 5,
}


def test_predict_attrition_matches_predictor_on_synthetic_payload():
    expected = predictor.predict_employee(SYNTHETIC_EMPLOYEE)
    result = predict_attrition(SYNTHETIC_EMPLOYEE)

    assert result == {"success": True, "data": expected, "error": None}


def test_predict_attrition_missing_features():
    result = predict_attrition({"Age": 41})

    assert result["success"] is False
    assert result["data"] is None
    assert result["error"]["code"] == "missing_features"
    missing = result["error"]["missing_fields"]
    assert "Age" not in missing
    assert "Department" in missing
    assert "MonthlyIncome" in missing
    assert "OverTime" in missing
    assert len(missing) == len(predictor.NUMERICAL) + len(predictor.CATEGORICAL) - 1


def test_predict_attrition_catches_internal_error():
    with patch.object(predictor, "predict_employee", side_effect=ValueError("bad value")):
        result = predict_attrition(SYNTHETIC_EMPLOYEE)

    assert result == {
        "success": False,
        "data": None,
        "error": {"code": "tool_error", "message": "Prediction failed."},
    }


def test_ml_prediction_adapter_handles_exception():
    with patch("src.agent.tools.predict_attrition", side_effect=RuntimeError("boom")):
        result = ml_prediction({})

    assert result == {
        "success": False,
        "data": None,
        "error": {"code": "tool_error", "message": "Prediction failed."},
    }


def test_vector_search_adapter_handles_exception():
    with patch("src.agent.tools.search_hr_policies", side_effect=RuntimeError("boom")):
        result = vector_search("leave policy")

    assert result == {
        "success": False,
        "data": None,
        "error": {"code": "tool_error", "message": "Policy search failed."},
    }


def test_graph_search_adapter_handles_exception():
    with patch("src.agent.tools.query_hr_graph", side_effect=RuntimeError("boom")):
        result = graph_search("roles_in_department", {"department": "sales"})

    assert result == {
        "success": False,
        "data": None,
        "error": {"code": "tool_error", "message": "Graph search failed."},
    }


def test_graph_search_adapter_handles_graph_unavailable():
    with patch(
        "src.agent.tools.query_hr_graph",
        side_effect=GraphConnectionError("neo4j down"),
    ):
        result = graph_search("roles_in_department", {"department": "sales"})

    assert result == {
        "success": False,
        "data": None,
        "error": {"code": "graph_unavailable", "message": "The graph is unavailable."},
    }


def test_vector_search_live_chroma():
    chroma_dir = PROJECT_ROOT / "chroma_db"
    if not chroma_dir.exists():
        pytest.skip("chroma_db directory is absent")

    result = vector_search("parental leave", k=2)
    if not result["success"] and result["error"]["code"] == "retrieval_failed":
        pytest.skip("ChromaDB collection is unavailable")

    assert result["success"] is True
    assert "documents" in result["data"]
    assert result["data"]["count"] <= 2


def test_graph_search_live_neo4j():
    if not (PROJECT_ROOT / ".env").exists():
        pytest.skip(".env file is absent")

    result = graph_search("roles_in_department", {"department": "sales"})
    if not result["success"] and result["error"]["code"] == "graph_unavailable":
        pytest.skip("Neo4j is unavailable")

    assert result["success"] is True
    assert "results" in result["data"]
