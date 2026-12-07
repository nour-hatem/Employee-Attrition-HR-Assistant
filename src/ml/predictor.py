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


def predict(employees: list[dict]) -> list[dict]:
    """Apply notebook-aligned preprocessing and predict attrition for a batch."""
    if not employees:
        return []

    raw = pd.DataFrame(employees)

    numeric = pd.DataFrame(scaler.transform(raw[NUMERICAL]), columns=NUMERICAL)
    categorical = pd.DataFrame(
        encoder.transform(raw[CATEGORICAL]),
        columns=encoder.get_feature_names_out(CATEGORICAL),
    )
    X = pd.concat([numeric, categorical], axis=1)[FEATURES]

    labels = label_encoder.inverse_transform(model.predict(X))
    probabilities = model.predict_proba(X)[:, 1]
    return [
        {"attrition": str(label), "probability": round(float(probability), 4)}
        for label, probability in zip(labels, probabilities)
    ]


def predict_employee(employee_features: dict) -> dict:
    """Predict attrition risk for a single employee feature dictionary."""
    return predict([employee_features])[0]
