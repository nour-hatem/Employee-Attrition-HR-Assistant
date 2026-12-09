"""Lazy-loading, error-safe attrition prediction wrapper for the agent."""
from __future__ import annotations

from math import isfinite

_predictor = None


def _get_predictor():
    """Import and cache src.ml.predictor on first use."""
    global _predictor
    if _predictor is None:
        from src.ml import predictor

        _predictor = predictor
    return _predictor


def predict_attrition(employee: dict) -> dict:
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
        missing = [
            field
            for field in required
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

        prediction = predictor.predict_employee(employee)
        return {
            "success": True,
            "data": {
                "attrition": prediction["attrition"],
                "probability": prediction["probability"],
            },
            "error": None,
        }
    except Exception:
        return {
            "success": False,
            "data": None,
            "error": {"code": "tool_error", "message": "Prediction failed."},
        }
