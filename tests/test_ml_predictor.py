"""Verification tests for the independent ML predictor and attrition API."""
import importlib.util
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from src.ml import predictor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ML_APP_PATH = PROJECT_ROOT / "src" / "ml" / "attrition-api" / "app.py"

SAMPLE_EMPLOYEE_HIGH_RISK = {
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

SAMPLE_EMPLOYEE_LOW_RISK = {
    **SAMPLE_EMPLOYEE_HIGH_RISK,
    "Age": 52,
    "OverTime": "No",
    "MonthlyIncome": 15000,
    "JobSatisfaction": 4,
    "WorkLifeBalance": 4,
    "YearsAtCompany": 15,
}


def _load_ml_api_module():
    spec = importlib.util.spec_from_file_location("attrition_api_app", ML_APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_predictor_imports_without_fastapi_or_pydantic():
    code = (
        "import sys; "
        "import src.ml.predictor as p; "
        "assert 'fastapi' not in sys.modules; "
        "assert 'pydantic' not in sys.modules; "
        "assert p.MODEL_PATH.exists()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_predictor_uses_canonical_model_bundle():
    expected_path = PROJECT_ROOT / "models" / "attrition_model" / "mlp_model.joblib"
    assert predictor.MODEL_PATH == expected_path
    assert len(predictor.FEATURES) == 51
    assert len(predictor.NUMERICAL) == 23
    assert len(predictor.CATEGORICAL) == 7


def test_predict_employee_returns_expected_structure_and_baseline():
    result = predictor.predict_employee(SAMPLE_EMPLOYEE_HIGH_RISK)

    assert set(result.keys()) == {"attrition", "probability"}
    assert result["attrition"] in {"Yes", "No"}
    assert isinstance(result["probability"], float)
    assert result == {"attrition": "Yes", "probability": 0.8753}


def test_predict_batch_matches_single_and_handles_empty():
    assert predictor.predict([]) == []

    batch = predictor.predict([SAMPLE_EMPLOYEE_HIGH_RISK, SAMPLE_EMPLOYEE_LOW_RISK])
    assert len(batch) == 2
    assert batch[0] == predictor.predict_employee(SAMPLE_EMPLOYEE_HIGH_RISK)
    assert batch[1] == predictor.predict_employee(SAMPLE_EMPLOYEE_LOW_RISK)
    assert batch == [
        {"attrition": "Yes", "probability": 0.8753},
        {"attrition": "No", "probability": 0.1462},
    ]


def test_ml_api_health_and_prediction_endpoints():
    ml_api = _load_ml_api_module()
    client = TestClient(ml_api.app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}

    single = client.post("/predict", json=SAMPLE_EMPLOYEE_HIGH_RISK)
    assert single.status_code == 200
    assert single.json() == {"attrition": "Yes", "probability": 0.8753}

    batch = client.post(
        "/predict/batch",
        json=[SAMPLE_EMPLOYEE_HIGH_RISK, SAMPLE_EMPLOYEE_LOW_RISK],
    )
    assert batch.status_code == 200
    assert batch.json() == [
        {"attrition": "Yes", "probability": 0.8753},
        {"attrition": "No", "probability": 0.1462},
    ]

    empty_batch = client.post("/predict/batch", json=[])
    assert empty_batch.status_code == 200
    assert empty_batch.json() == []


def test_ml_api_preserves_pydantic_validation():
    ml_api = _load_ml_api_module()
    client = TestClient(ml_api.app)

    invalid_age = {**SAMPLE_EMPLOYEE_HIGH_RISK, "Age": 15}
    assert client.post("/predict", json=invalid_age).status_code == 422

    extra_field = {**SAMPLE_EMPLOYEE_HIGH_RISK, "Unexpected": 1}
    assert client.post("/predict", json=extra_field).status_code == 422
