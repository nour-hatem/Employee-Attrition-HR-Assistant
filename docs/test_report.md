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
| `python -m pytest -q -m 'not integration' -rs` | 96 passed, 2 skipped, 15 deselected, 7 warnings; exit code 0, with skip reasons printed |
| `python -m pytest -q tests/llm/test_llm_smoke.py -rs` | 1 passed, 0 skipped; Gemini tool-call smoke test completed |

The 15 deselected tests are marked graph integration tests. `-rs` identified the two skips as `tests/agent/test_agent_action.py::test_graph_search_live_valid` and `tests/agent/test_agent_tools.py::test_graph_search_live_neo4j`; both skipped because Neo4j was unavailable. The command therefore validates unit and mocked behavior, not a complete live-service deployment.

### Per-file collected test counts

| Test module | Count |
|---|---:|
| `tests/agent/test_agent_action.py` | 7 |
| `tests/agent/test_agent_behavior.py` | 3 |
| `tests/agent/test_agent_decision.py` | 4 |
| `tests/agent/test_agent_generation.py` | 5 |
| `tests/agent/test_agent_graph.py` | 6 |
| `tests/agent/test_agent_logging.py` | 4 |
| `tests/agent/test_agent_tools.py` | 15 |
| `tests/agent/test_required_scenarios.py` | 1 |
| `tests/app/test_api.py` | 2 |
| `tests/app/test_app_cli.py` | 5 |
| `tests/graph/test_cli.py` | 7 |
| `tests/graph/test_queries_integration.py` | 14 |
| `tests/graph/test_queries_unit.py` | 24 |
| `tests/llm/test_llm_smoke.py` | 1 |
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
- Ran a live agent question about paid time off using Gemini and the local Chroma collection, with the iteration log directed to a temporary directory. The actual tool sequence was `vector_search` (success, two retrieved records) followed by `graph_search` (failure because Neo4j was unavailable); the generation node still returned an answer with a Sources section and the fixed notes. This validates the real decision/action/second-decision/generation path and graceful graph-tool failure, but not successful cross-store grounding or factual accuracy of the generated answer. The temporary log was removed; the tracked log was not changed.
- Attempted a read-only Neo4j connection. It failed because no server was listening at the configured local Bolt address. No seed/reset command was run.
- Inspected the tracked `logs/agent_iterations.jsonl`; its existing records are historical workspace output and the tracked file was left unchanged. The fresh live agent run described above wrote to a temporary log that was removed afterward.

## Test coverage classification

- **Unit tests:** agent nodes/routing/tools, graph query validation, ML feature extraction and prediction wrappers, and RAG helper behavior.
- **Mock-based tests:** most LLM, tool, API, and graph query tests use scripted models, fakes, or mocks. They do not prove live provider/database integration.
- **Integration tests:** graph integration modules are marked and were excluded. Their fixtures reset and seed Neo4j, so they were not run under the no-database-mutation audit constraint.
- **End-to-end tests:** there is no verified automated test that exercises a live Gemini request through the app and both stores. CLI tests use scripted behavior; `/chat` is not covered by the small API test module.
- **Live-service checks:** the standalone ML HTTP client, local Chroma retrieval, Gemini tool-call smoke test, and one real Gemini-to-Chroma agent turn were checked. That agent then attempted Neo4j, which was unavailable. The run does not verify a successful live cross-store answer.

## Limitations

The non-integration run is not proof that every feature works with live services. It does not establish the current Neo4j database contents, factual accuracy of live agent answers, API chat behavior under provider failures, or successful cross-store retrieval. The saved model was trained with scikit-learn 1.6.1 while the audited root runtime had 1.9.0; predictions worked but emitted compatibility warnings. The standalone live agent run emitted a Google GenAI automatic-function-calling deprecation warning. Historical result files in the repository are not treated as current test results.
