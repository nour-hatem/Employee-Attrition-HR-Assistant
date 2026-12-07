"""Lazy-loading, error-safe attrition prediction wrapper for the agent."""
from __future__ import annotations

from src.ml.feature_extraction import apply_baseline_defaults

_predictor = None


def _get_predictor():
    """Import and cache src.ml.predictor on first use."""
    global _predictor
    if _predictor is None:
        from src.ml import predictor

        _predictor = predictor
    return _predictor


def predict_attrition(
    employee: dict,
    include_explanation: bool = False,
    top_n: int = 5,
    allow_defaults: bool = False,
) -> dict:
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
        provided = {
            field: employee[field]
            for field in required
            if field in employee and employee[field] is not None
        }
        missing = [field for field in required if field not in provided]

        imputed_fields: list[str] = []
        target_employee = employee
        if missing:
            if not allow_defaults or not provided:
                return {
                    "success": False,
                    "data": None,
                    "error": {
                        "code": "missing_features",
                        "message": "Missing required employee features.",
                        "missing_fields": missing,
                    },
                }
            target_employee, imputed_fields = apply_baseline_defaults(provided)

        prediction = predictor.predict_employee(
            target_employee, include_explanation=include_explanation, top_n=top_n
        )
        data = dict(prediction)
        if imputed_fields:
            data["provided_fields"] = sorted(provided.keys())
            data["imputed_fields"] = imputed_fields
            data["imputed_count"] = len(imputed_fields)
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
