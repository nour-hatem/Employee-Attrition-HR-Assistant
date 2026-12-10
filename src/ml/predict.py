"""Lazy-loading, error-safe attrition prediction wrapper for the agent."""
from __future__ import annotations

from math import isfinite

_predictor = None

CORE_REQUIRED_FEATURES = (
    "Age",
    "Department",
    "JobRole",
    "MonthlyIncome",
    "OverTime",
    "BusinessTravel",
    "YearsAtCompany",
    "MaritalStatus",
    "WorkLifeBalance",
)

OPTIONAL_FEATURE_DEFAULTS = {
    "DailyRate": 802,
    "DistanceFromHome": 7,
    "Education": 3,
    "EducationField": "Life Sciences",
    "EnvironmentSatisfaction": 3,
    "Gender": "Male",
    "HourlyRate": 66,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobSatisfaction": 3,
    "MonthlyRate": 14235,
    "NumCompaniesWorked": 2,
    "PercentSalaryHike": 14,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 3,
    "StockOptionLevel": 1,
    "TotalWorkingYears": 10,
    "TrainingTimesLastYear": 3,
    "YearsInCurrentRole": 3,
    "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 3,
}


def _get_predictor():
    """Import and cache src.ml.predictor on first use."""
    global _predictor
    if _predictor is None:
        from src.ml import predictor

        _predictor = predictor
    return _predictor


def _resolve_optional_defaults(employee: dict, missing_optional: list[str]) -> dict:
    """Fill unstated optional fields with dataset medians/modes bounded by tenure and age."""
    defaulted = {
        field: OPTIONAL_FEATURE_DEFAULTS[field]
        for field in missing_optional
        if field in OPTIONAL_FEATURE_DEFAULTS
    }

    years_at_company = None
    if employee.get("YearsAtCompany") is not None:
        try:
            val = float(employee["YearsAtCompany"])
            if isfinite(val):
                years_at_company = max(0, int(val))
        except (TypeError, ValueError, OverflowError):
            pass

    age = None
    if employee.get("Age") is not None:
        try:
            val = float(employee["Age"])
            if isfinite(val):
                age = int(val)
        except (TypeError, ValueError, OverflowError):
            pass

    if years_at_company is not None:
        for field in ("YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"):
            if field in defaulted:
                defaulted[field] = min(defaulted[field], years_at_company)
        if "TotalWorkingYears" in defaulted:
            if age is not None:
                defaulted["TotalWorkingYears"] = max(
                    years_at_company,
                    min(defaulted["TotalWorkingYears"], max(0, age - 18)),
                )
            else:
                defaulted["TotalWorkingYears"] = max(years_at_company, defaulted["TotalWorkingYears"])
    return defaulted


def predict_attrition(employee: dict, *, apply_defaults: bool = False) -> dict:
    """Predict employee attrition with structured validation and error handling."""
    if not isinstance(employee, dict):
        return {
            "success": False,
            "data": None,
            "error": {"code": "tool_error", "message": "Prediction failed."},
        }

    try:
        predictor = _get_predictor()
        required = list(predictor.NUMERICAL) + list(predictor.CATEGORICAL)
        required_check = CORE_REQUIRED_FEATURES if apply_defaults else required
        missing = [
            field
            for field in required_check
            if field not in employee or employee[field] is None
        ]
        if missing:
            return {
                "success": False,
                "data": None,
                "error": {
                    "code": "missing_features",
                    "message": "Missing required employee features.",
                    "missing_fields": missing,
                },
            }

        invalid = []
        for field in predictor.NUMERICAL:
            if apply_defaults and (field not in employee or employee[field] is None):
                continue
            try:
                if isfinite(float(employee[field])):
                    continue
            except (TypeError, ValueError, OverflowError):
                pass
            invalid.append(field)
        if invalid:
            return {
                "success": False,
                "data": None,
                "error": {
                    "code": "invalid_features",
                    "invalid_fields": invalid,
                    "message": f"Cannot calculate attrition risk. Enter a finite number for: {', '.join(invalid)}.",
                },
            }

        if apply_defaults:
            missing_optional = [
                field for field in required if field not in employee or employee[field] is None
            ]
            defaulted = _resolve_optional_defaults(employee, missing_optional) if missing_optional else {}
            completed = {**employee, **defaulted}
        else:
            defaulted = {}
            completed = employee

        prediction = predictor.predict_employee(completed)
        data = {
            "attrition": prediction["attrition"],
            "probability": prediction["probability"],
        }
        if defaulted:
            data["defaulted_fields"] = defaulted
        return {
            "success": True,
            "data": data,
            "error": None,
        }
    except Exception:
        return {
            "success": False,
            "data": None,
            "error": {"code": "tool_error", "message": "Prediction failed."},
        }
