# ML Bridge Refactoring Report

> Historical implementation report. Its port `8001` startup example and test counts describe an earlier repository state. For current commands and verification, see [the component run guide](../run_components.md) and [the current test report](../test_report.md).

## Overview

ML inference logic has been extracted from `src/ml/attrition-api/app.py` into an independent package module at `src/ml/predictor.py`. The FastAPI service now acts as an HTTP and schema-validation adapter over `src/ml/predictor.py`, allowing Python callers to run predictions without starting an HTTP server or importing FastAPI/Pydantic.

## Motivation

Before this change, `src/ml/attrition-api/app.py` handled `joblib` model loading, `pandas` preprocessing, scikit-learn inference, Pydantic validation, and FastAPI routing in one file. That layout prevented the planned LangChain/LangGraph tool layer from calling the MLP classifier directly without duplicating preprocessing code or making local HTTP calls.

Additionally, `src/ml/attrition-api` contains a hyphen, so it cannot be imported as a Python module path (`src.ml.attrition-api.app`). Moving inference into `src/ml/predictor.py` establishes a standard import path (`src.ml.predictor`) for both the API and direct Python callers.

## Changes Implemented

### Package Initialization (`src/ml/__init__.py`)

Created `src/ml/__init__.py` to register `src.ml` as an importable Python package. The file contains only a package docstring so importing `src.ml` does not trigger eager model loading.

### Independent Predictor (`src/ml/predictor.py`)

Created `src/ml/predictor.py` using only `os`, `pathlib`, `joblib`, and `pandas` (no `fastapi` or `pydantic` imports):

- Loads the saved bundle containing `model`, `scaler`, `encoder`, `label_encoder`, `feature_names` (`FEATURES`), `numerical_columns` (`NUMERICAL`), and `categorical_columns` (`CATEGORICAL`).
- Resolves `DEFAULT_MODEL_PATH` relative to the file location (`Path(__file__).resolve().parents[2] / "models" / "attrition_model" / "mlp_model.joblib"`), and preserves the `MODEL_PATH` environment variable override (`Path(os.getenv("MODEL_PATH") or DEFAULT_MODEL_PATH)`).
- Exposes `predict(employees: list[dict]) -> list[dict]`, which returns `[]` for empty input, applies `scaler.transform` to `NUMERICAL`, `encoder.transform` to `CATEGORICAL`, reorders columns to `FEATURES`, runs `model.predict` and `model.predict_proba`, and returns `{"attrition": "Yes"|"No", "probability": float}` dictionaries with probabilities rounded to 4 decimal places.
- Exposes `predict_employee(employee_features: dict) -> dict`, which delegates directly to `predict([employee_features])[0]` without duplicating preprocessing or inference code.

### FastAPI Adapter (`src/ml/attrition-api/app.py`)

Refactored `src/ml/attrition-api/app.py` to remove `joblib`, `pandas`, model loading, and inline preprocessing. It now imports `predict` (aliased as `predict_attrition_batch`) and `predict_employee` from `src.ml.predictor` while keeping:

- The `Employee` Pydantic model (30 constrained fields with `extra="forbid"`) and `Prediction` response model.
- `GET /health` returning `{"status": "ok"}`.
- `POST /predict` calling `predict_employee(employee.model_dump())` and returning `Prediction`.
- `POST /predict/batch` returning `[]` on empty input or calling `predict_attrition_batch` on dumped employee records and returning `list[Prediction]`.

### Startup Documentation (`README.md`)

Updated the ML API startup commands in `README.md` (and the docstring in `src/ml/attrition-api/app.py`) to run Uvicorn from the repository root with `--app-dir`:

```bash
python3 -m uvicorn app:app --app-dir src/ml/attrition-api --host 127.0.0.1 --port 8001 --reload
```

Running `python3 -m uvicorn` from the root keeps the repository root on `sys.path` so `app.py` resolves `src.ml.predictor` without modifying `sys.path` in code, while `--app-dir` lets Uvicorn load `app:app` from the hyphenated directory. The standalone client command in `README.md` was updated accordingly to `python3 src/ml/attrition-api/client.py`.

## Updated Project Structure

```text
.
├── models/
│   └── attrition_model/
│       └── mlp_model.joblib          # Canonical model bundle (unchanged)
├── src/
│   └── ml/
│       ├── __init__.py               # Added: ML package marker
│       ├── predictor.py              # Added: standalone inference module
│       └── attrition-api/
│           ├── app.py                # Modified: FastAPI adapter over src.ml.predictor
│           ├── client.py             # Unchanged
│           └── mlp_model.joblib      # Unchanged copy of model bundle
├── tests/
│   └── test_ml_predictor.py          # Added: predictor and ML API verification tests
└── README.md                         # Modified: ML API startup and client commands
```

## Prediction Flow

1. **HTTP API (`src/ml/attrition-api/app.py`)**: FastAPI validates incoming JSON payloads against `Employee`. `/predict` dumps one `Employee` to a `dict` and calls `predict_employee()`; `/predict/batch` dumps each item and calls `predict()`. Returned dictionaries are validated through `Prediction` before serialization.
2. **Direct Python callers (future agent integration)**: Modules such as the planned LangChain/LangGraph ML tool can import `predict` or `predict_employee` from `src.ml.predictor` and pass plain dictionaries directly, avoiding HTTP overhead and FastAPI/Pydantic dependencies.

## Testing and Verification

Added `tests/test_ml_predictor.py` covering six test cases:

1. `test_predictor_imports_without_fastapi_or_pydantic`: Subprocess import check verifying `fastapi` and `pydantic` are absent from `sys.modules` after importing `src.ml.predictor`.
2. `test_predictor_uses_canonical_model_bundle`: Verifies `MODEL_PATH` defaults to `models/attrition_model/mlp_model.joblib` with `51` features (`23` numerical, `7` categorical).
3. `test_predict_employee_returns_expected_structure_and_baseline`: Verifies key set, types, and baseline output (`{"attrition": "Yes", "probability": 0.8753}`).
4. `test_predict_batch_matches_single_and_handles_empty`: Verifies `predict([]) == []`, batch length, parity with `predict_employee()`, and baseline values (`0.8753` and `0.1462`).
5. `test_ml_api_health_and_prediction_endpoints`: Tests `/health`, `/predict`, `/predict/batch`, and empty `/predict/batch` via `TestClient`.
6. `test_ml_api_preserves_pydantic_validation`: Confirms HTTP `422` on out-of-range `Age` and unexpected extra fields.

Executed command:

```bash
python -m pytest -v tests/test_ml_predictor.py
```

Result: **6 passed in 5.21 seconds**.

## Impact and Scope

- **API compatibility**: Endpoint paths, request schemas, response payloads, and numerical outputs remain unchanged.
- **Startup requirement**: The ML API should now be started from the project root using `--app-dir src/ml/attrition-api` rather than from inside `src/ml/attrition-api`, unless `PYTHONPATH` includes the repository root.
- **Untouched components**: Both `mlp_model.joblib` artifacts, the training notebook, the IBM HR dataset, `requirements.txt`, ChromaDB, Neo4j, and `src/agent/` were not modified. `src/agent/tools.py` and `tests/test_scaffold.py` still reference the unimplemented `src.ml.predict` module, which remains outside the scope of this refactor.
