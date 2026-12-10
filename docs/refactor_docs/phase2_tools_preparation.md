# Phase 2 Tools Preparation

> Historical implementation note. The workflow, tests, and source paths have evolved since this preparation stage. Use the root [README](../../README.md), [current architecture](../architecture.md), and [current test report](../test_report.md) for the audited implementation.

## 1. Summary

This branch adds a lazy-loading ML prediction wrapper (`src/ml/predict.py`), three error-safe adapters (`run_ml_prediction`, `run_vector_search`, `run_graph_search`), and four LangChain `@tool` registrations (`ml_prediction`, `vector_search`, `graph_search`, `ask_user`) in `src/agent/tools.py`. All tools return `{"success", "data", "error"}`. No existing implementation, graph, node, state, or other doc file was modified.

## 2. Files Changed

| Path | Change |
| --- | --- |
| `src/ml/predict.py` | Created: lazy-loading `predict_attrition(employee)` wrapper with missing-field checks and `{success, data, error}` output. |
| `src/agent/tools.py` | Modified: adapters renamed to `run_*` and four LangChain `@tool` functions plus registry helpers added. |
| `tests/test_agent_tools.py` | Modified: adapter call sites renamed to `run_*` and 6 tool-registration unit tests added. |
| `docs/refactor_docs/phase2_tools_preparation.md` | Created: engineering note covering wrappers, tool registration, tests, limits, and next step. |

## 3. Adapters (`run_*`)

| Function | Calls | Error Codes |
| --- | --- | --- |
| `run_ml_prediction(employee: dict) -> dict` | `src.ml.predict.predict_attrition(employee)` | `missing_features`, `tool_error` |
| `run_vector_search(query: str, k: int = 3, filters: dict \| None = None) -> dict` | `src.vector_db.retriever.search_hr_policies(query=query, filters=filters, k=k)` | `empty_query`, `invalid_k`, `retrieval_failed`, `tool_error` |
| `run_graph_search(question_type: str, parameters: dict \| None = None) -> dict` | `src.graph_db.queries.query_hr_graph(question_type=question_type, parameters=parameters)` | `invalid_question_type`, `invalid_parameters`, `graph_unavailable`, `query_failed`, `tool_error` |

## 4. Tool Registration

| Tool | Arguments | When Used |
| --- | --- | --- |
| `ml_prediction` | none | Predict attrition risk (label and probability) for the employee in application state. |
| `vector_search` | `query: str, k: int = 3` | Search sample Basecamp/37signals HR handbook passages for policy wording or guidance. |
| `graph_search` | `question_type: str, parameters: dict` | Query roles, departments, benefits, training, and HR policies in the knowledge graph. |
| `ask_user` | `question: str, missing_fields: list[str] = []` | Request missing required inputs (mainly employee features) from the user. |

- `ml_prediction` takes no arguments because employee features come from application state; direct invocation returns `tool_error` (`"Employee features come from the application state."`), and the Action node will call `run_ml_prediction`.
- `ask_user` executes no backend action and only returns `{"success": True, "data": {"question": question, "missing_fields": missing_fields}, "error": None}`; pausing happens later in `pause_for_user`.
- `run_ml_prediction`, `run_vector_search`, and `run_graph_search` retain the exact behavior of the earlier adapters.
- `tools` and `tools_by_name` in `src/agent/tools.py` hold the four registered `@tool` functions.
- `query_hr_graph` remains imported in `src/agent/tools.py` because `tests/graph/test_queries_integration.py` imports it from there.

## 5. `predict.py` vs `predictor.py` and Existing Return Shapes

- **Lazy loading**: `src/ml/predictor.py` calls `joblib.load(MODEL_PATH)` at import time; `src/ml/predict.py` imports `src.ml.predictor` inside `_get_predictor()` on first call and caches it.
- **Validation and error envelope**: `predictor.predict_employee(employee)` returns `{"attrition", "probability"}` directly and raises `KeyError`/`ValueError` on bad input. `predict_attrition(employee)` checks all 30 raw fields (`NUMERICAL + CATEGORICAL`), returns `missing_features` with `missing_fields` (names only), and catches other exceptions as `tool_error`.
- **Awkward shapes in existing code**:
  - `src/ml/attrition-api/app.py` returns Pydantic `Prediction` / `List[Prediction]` without an envelope and lets runtime exceptions become HTTP 500.
  - `search_hr_policies` takes `(query, filters=None, k=4)` whereas `run_vector_search` uses `(query, k=3, filters=None)`, and `retrieval_failed` puts `str(error)` in `message`.
  - `query_hr_graph` returns `{"success", "data", "error"}` directly, adding `"note"` when `results` is empty, and returns `"The HR knowledge graph is unavailable."` on connectivity errors (`run_graph_search` returns `"The graph is unavailable."` if a connectivity exception escapes).

## 6. Tests

- **File**: `tests/test_agent_tools.py` (15 tests).
- **Coverage**: `predict_attrition` parity with `predictor.predict_employee`, `missing_features` validation, internal/mocked exception handling for `run_*` adapters, conditional live Chroma (`test_vector_search_live_chroma`) and Neo4j (`test_graph_search_live_neo4j`) checks, and tool-registration tests (names/descriptions in `tools` and `tools_by_name`, schemas, all 8 `list_question_types()` keys in `graph_search`, `ask_user`, direct `ml_prediction`).
- **Command**: `python -m pytest -q` (and `python -m pytest tests/test_agent_tools.py -q`).
- **Pytest summary**: `75 passed in 11.91s` (full suite); `15 passed in 4.07s` (`tests/test_agent_tools.py`). Ollama and interrupt smoke tests were not run.

## 7. Known Limits and Next Step

- Chroma chunk metadata lacks `policy_id`, so vector results cannot join directly to Neo4j `HRPolicy` nodes by `policy_id`.
- `EmployeeNumber` is dropped in training, so `predict_attrition` and `run_ml_prediction` require the 30 raw feature fields.
- **Next step**: Pin dependencies, run the Ollama and interrupt smoke tests, then implement `State`.
