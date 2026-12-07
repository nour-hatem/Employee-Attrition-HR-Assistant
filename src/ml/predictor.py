"""Independent employee attrition predictor using the trained MLP bundle."""
import os
from pathlib import Path

import joblib
import pandas as pd

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "attrition_model"
    / "mlp_model.joblib"
)

# Only load model files you created yourself: joblib files can execute code.
MODEL_PATH = Path(os.getenv("MODEL_PATH") or DEFAULT_MODEL_PATH)

_bundle = joblib.load(MODEL_PATH)
model = _bundle["model"]
scaler = _bundle["scaler"]
encoder = _bundle["encoder"]
label_encoder = _bundle["label_encoder"]
FEATURES = _bundle["feature_names"]
NUMERICAL = _bundle["numerical_columns"]
CATEGORICAL = _bundle["categorical_columns"]


def _build_feature_matrix(employees: list[dict]) -> pd.DataFrame:
    """Apply notebook-aligned numerical scaling and categorical encoding."""
    raw = pd.DataFrame(employees)

    numeric = pd.DataFrame(scaler.transform(raw[NUMERICAL]), columns=NUMERICAL)
    categorical = pd.DataFrame(
        encoder.transform(raw[CATEGORICAL]),
        columns=encoder.get_feature_names_out(CATEGORICAL),
    )
    return pd.concat([numeric, categorical], axis=1)[FEATURES]


def _categorical_feature_columns(feature_columns: list[str]) -> dict[str, list[str]]:
    """Map each raw categorical feature name to its one-hot encoded column names."""
    col_set = set(feature_columns)
    mapping: dict[str, list[str]] = {}
    for col, categories in zip(CATEGORICAL, encoder.categories_):
        mapping[col] = [f"{col}_{cat}" for cat in categories if f"{col}_{cat}" in col_set]
    return mapping


def predict(employees: list[dict]) -> list[dict]:
    """Apply notebook-aligned preprocessing and predict attrition for a batch."""
    if not employees:
        return []

    X = _build_feature_matrix(employees)

    labels = label_encoder.inverse_transform(model.predict(X))
    probabilities = model.predict_proba(X)[:, 1]
    return [
        {"attrition": str(label), "probability": round(float(probability), 4)}
        for label, probability in zip(labels, probabilities)
    ]


def explain_employee(employee_features: dict, top_n: int = 5) -> list[dict]:
    """Estimate local feature contributions via single-feature baseline perturbation."""
    base_X = _build_feature_matrix([employee_features])
    base_prob = float(model.predict_proba(base_X)[:, 1][0])

    raw_features = list(NUMERICAL) + list(CATEGORICAL)
    cat_columns = _categorical_feature_columns(list(base_X.columns))

    perturbed_rows = [base_X.iloc[0].copy() for _ in raw_features]
    for row, feature in zip(perturbed_rows, raw_features):
        if feature in NUMERICAL:
            row[feature] = 0.0
        else:
            for encoded_col in cat_columns.get(feature, []):
                row[encoded_col] = 0.0

    perturbed_X = pd.DataFrame(perturbed_rows, columns=base_X.columns)
    perturbed_probs = model.predict_proba(perturbed_X)[:, 1]

    factors: list[dict] = []
    for feature, perturbed_prob in zip(raw_features, perturbed_probs):
        impact = round(float(base_prob - float(perturbed_prob)), 4)
        direction = (
            "increases_risk"
            if impact > 0
            else ("decreases_risk" if impact < 0 else "neutral")
        )
        factors.append(
            {
                "feature": str(feature),
                "value": employee_features[feature],
                "impact": impact,
                "direction": direction,
            }
        )

    factors.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return factors[: max(1, top_n)]


def predict_employee(
    employee_features: dict, include_explanation: bool = False, top_n: int = 5
) -> dict:
    """Predict attrition risk for a single employee feature dictionary."""
    result = predict([employee_features])[0]
    if include_explanation:
        result["top_factors"] = explain_employee(employee_features, top_n=top_n)
        result["explanation_method"] = "perturbation_sensitivity"
    return result
