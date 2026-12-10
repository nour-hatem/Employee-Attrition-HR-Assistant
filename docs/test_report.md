# GymTech Test Report — Current Audit

**Run date:** 2026-12-10  
**Scope:** Safe pytest collection and non-integration test run, plus read-only local checks. Live Neo4j integration tests were not run because their fixtures reset and reseed graph data. No database was modified.

## Environment

- Python: 3.14.10
- pytest: 9.1.1
- scikit-learn: 1.9.0
- ChromaDB: 1.5.9
- Local Chroma index: available at the ignored `chroma_db/hr_documents` path
- Neo4j: unavailable at `bolt://localhost:7687`
- Gemini: the configured smoke test was included in the non-integration run; no credential value is recorded here

## Executed pytest commands and results

| Command | Result |
|---|---|
| `python -m pytest --collect-only -q` | 113 tests collected; per-file counts sum to 113 |
| `python -m pytest -q -m 'not integration'` | 96 passed, 2 skipped, 15 deselected, 7 warnings; exit code 0 |

The 15 deselected tests are marked graph integration tests. Two live graph test paths also skipped because Neo4j was unavailable. The command therefore validates unit and mocked behavior, not a complete live-service deployment.

### Per-file collected test counts

| Test module | Count |
|---|---:|
| `tests/agent/test_action_node.py` | 7 |
| `tests/agent/test_agent_behavior.py` | 3 |
| `tests/agent/test_decision_node.py` | 4 |
| `tests/agent/test_generation_node.py` | 5 |
| `tests/agent/test_graph_workflow.py` | 6 |
| `tests/agent/test_logging.py` | 4 |
| `tests/agent/test_tools.py` | 15 |
| `tests/agent/test_required_scenarios.py` | 1 |
| `tests/app/test_api.py` | 2 |
| `tests/app/test_app_cli.py` | 5 |
| `tests/graph/test_cli.py` | 7 |
| `tests/graph/test_queries_integration.py` | 14 |
| `tests/graph/test_queries_unit.py` | 24 |
| `tests/llm/test_smoke.py` | 1 |
| `tests/ml/test_feature_extraction.py` | 2 |
| `tests/ml/test_ml_predictor.py` | 6 |
| `tests/rag/test_rag.py` | 4 |
| `tests/test_scaffold.py` | 3 |
| **Total** | **113** |

Warnings included five scikit-learn persisted-model version warnings, one Google GenAI deprecation warning, and one Chroma async-client deprecation warning.

## Additional runtime checks

These are separate checks, not pytest counts:

- Loaded the saved MLP bundle and called the local predictor through the existing ML tests; prediction output was structured as an attrition label and probability.
- Started the standalone ML API on `127.0.0.1:8000` and ran `src/ml/attrition-api/client.py`. The request returned HTTP 200 with `{'attrition': 'Yes', 'probability': 0.8753}` for the client's example payload. The service was stopped afterward.
- Queried the existing local Chroma collection read-only. It contained 186 records with 384-dimensional embeddings; a sample semantic query returned passages and source metadata.
- Attempted a read-only Neo4j connection. It failed because no server was listening at the configured local Bolt address. No seed/reset command was run.
- Inspected existing `logs/agent_iterations.jsonl`; its records are historical workspace output, not a fresh agent run performed for this audit.

## Test coverage classification

- **Unit tests:** agent nodes/routing/tools, graph query validation, ML feature extraction and prediction wrappers, and RAG helper behavior.
- **Mock-based tests:** most LLM, tool, API, and graph query tests use scripted models, fakes, or mocks. They do not prove live provider/database integration.
- **Integration tests:** graph integration modules are marked and were excluded. Their fixtures reset and seed Neo4j, so they were not run under the no-database-mutation audit constraint.
- **End-to-end tests:** there is no verified automated test that exercises a live Gemini request through the app and both stores. CLI tests use scripted behavior; `/chat` is not covered by the small API test module.
- **Live-service checks:** the standalone ML HTTP client and local Chroma retrieval were checked; Neo4j was unavailable. The Gemini smoke test is not equivalent to full Agent integration.

## Limitations

The non-integration run is not proof that every feature works with live services. It does not establish the current Neo4j database contents, full agent grounding, API chat behavior under provider failures, or cross-store retrieval. The saved model was trained with scikit-learn 1.6.1 while the audited root runtime had 1.9.0; predictions worked but emitted compatibility warnings. Historical result files in the repository are not treated as current test results.
