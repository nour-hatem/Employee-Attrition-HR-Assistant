"""Attrition prediction interface.

Replace the placeholder implementation with a trained, persisted pipeline. Keep
this function's structured output stable so the agent can rely on it.
"""
from typing import Any


def predict_attrition(employee_features: dict[str, Any]) -> dict[str, Any]:
    """Return a structured estimate without inventing missing features."""
    if not isinstance(employee_features, dict) or not employee_features:
        return {
            "success": False,
            "data": None,
            "error": {"code": "missing_features", "message": "Employee features are required."},
        }
    return {
        "success": False,
        "data": None,
        "error": {"code": "not_configured", "message": "Train and load the configured model before inference."},
    }
