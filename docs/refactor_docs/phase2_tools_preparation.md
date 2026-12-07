# Phase 2 Tools Preparation

## 1. Summary

This change adds a lazy-loading ML prediction wrapper (`src/ml/predict.py`) and three plain Python tool functions (`ml_prediction`, `vector_search`, `graph_search`) in `src/agent/tools.py` that return a uniform `{"success", "data", "error"}` dictionary. Unit and live-service tests were added in `tests/test_agent_tools.py`. No existing implementation, graph, test, or doc file was modified (`src/agent/tools.py` was populated from its existing 6-line stub).

## 2. Files Created

| Path | Purpose |
| --- | --- |
| `src/ml/predict.py` | Lazy-loading `predict_attrition(employee)` wrapper with missing-field checks and `{success, data, error}` output. |
| `src/agent/tools.py` | Agent tool wrappers `ml_prediction`, `vector_search`, and `graph_search` (populated from 6-line stub). |
| `tests/test_agent_tools.py` | Unit tests for `predict_attrition` and adapter error handling, plus conditional live Chroma/Neo4j tests. |
| `docs/phase2_tools_preparation.md` | Engineering note documenting the added wrappers, return shapes, tests, and known limits. |

## 3. Tool Functions

| Function | Calls | Error Codes |
| --- | --- | --- |
| `ml_prediction(employee: dict) -> dict` | `src.ml.predict.predict_attrition(employee)` | `missing_features`, `tool_error` |
| `vector_search(query: str, k: int = 3, filters: dict \| None = None) -> dict` | `src.vector_db.retriever.search_hr_policies(query=query, filters=filters, k=k)` | `empty_query`, `invalid_k`, `retrieval_failed`, `tool_error` |
| `graph_search(question_type: str, parameters: dict \| None = None) -> dict` | `src.graph_db.queries.query_hr_graph(question_type=question_type, parameters=parameters)` | `invalid_question_type`, `invalid_parameters`, `graph_unavailable`, `query_failed`, `tool_error` |

## 4. `predict.py` vs `predictor.py` and Existing Return Shapes

- **Lazy loading**: `src/ml/predictor.py` calls `joblib.load(MODEL_PATH)` at module import time; `src/ml/predict.py` imports `src.ml.predictor` inside `_get_predictor()` on first call and caches it.
- **Validation and error envelope**: `predictor.predict_employee(employee)` returns `{"attrition", "probability"}` directly and raises `KeyError`/`ValueError` on missing or invalid inputs. `predict_attrition(employee)` checks all 30 raw fields (`NUMERICAL + CATEGORICAL`) first, returns `missing_features` with `missing_fields` (field names only, no values), and catches any other exception as `tool_error`.
- **Awkward shapes in existing code**:
  - `src/ml/attrition-api/app.py` returns Pydantic `Prediction` / `List[Prediction]` without an envelope and lets runtime exceptions become HTTP 500.
  - `search_hr_policies` takes `(query, filters=None, k=4)` whereas `vector_search` uses `(query, k=3, filters=None)`, and its `retrieval_failed` error puts `str(error)` in `message`.
  - `query_hr_graph` returns `{"success", "data", "error"}` directly, adding `"note"` inside `data` when `results` is empty, and returns `"The HR knowledge graph is unavailable."` for connectivity errors (`graph_search` returns `"The graph is unavailable."` if a connectivity exception escapes `query_hr_graph`).

## 5. Tests

- **File**: `tests/test_agent_tools.py`
- **Coverage**:
  - `predict_attrition` matches `predictor.predict_employee` on a complete synthetic payload.
  - Partial input returns `missing_features` with `missing_fields`.
  - Internal prediction errors and mocked exceptions in `ml_prediction`, `vector_search`, and `graph_search` return `success=False` without raising.
  - Mocked `GraphConnectionError` in `graph_search` returns `graph_unavailable`.
  - Live-service tests: `test_vector_search_live_chroma` (skips if `chroma_db` is absent or collection fails) and `test_graph_search_live_neo4j` (skips if `.env` is absent or Neo4j returns `graph_unavailable`).
- **Command**: `python -m pytest -q` (and `python -m pytest tests/test_agent_tools.py -q`)
- **Pytest summary**: `69 passed in 11.12s` (full suite); `9 passed in 3.91s` (`tests/test_agent_tools.py`, including live Chroma and Neo4j tests on this machine).

## 6. Known Limits

- Chroma chunk metadata does not include `policy_id`, so vector search results cannot be joined directly to Neo4j `HRPolicy` nodes by `policy_id`.
- `EmployeeNumber` is dropped during model training, so `predict_attrition` and `ml_prediction` do not support employee-number lookup and require the 30 raw feature fields.
