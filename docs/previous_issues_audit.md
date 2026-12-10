# Verification of Previously Reported Issues

**Audit date:** 2026-12-10  
**Scope:** Rechecked against current source, tracked data, the ignored workspace Chroma index, current test collection, and safe runtime probes. Neo4j could not be reached; no seeding, reset, or database mutation was performed.

## Results

| # | Previous issue | Current status |
|---:|---|---|
| 1 | ChromaDB policy ID metadata absent/nonfunctional | **Partially fixed** |
| 2 | ML-derived training programs lack `SUPPORTS` relationships | **Still present** for all three generated dataset programs |
| 3 | Shared `Manager` node contaminates department training results | **Still present** |
| 4 | `HR` and `R&D` aliases missing | **Partially fixed**; common aliases remain absent |
| 5 | Policy-to-strategy links assigned round-robin | **Still present** |
| 6 | Career policies 025–028 lack `GOVERNED_BY` | **Still present** in generated seed data |
| 7 | Department benefit query returns unrelated department benefits | **No longer applicable as originally described**; benefits are modeled company-wide, while query matches the requested department |
| 8 | ML API launcher/client port mismatch | **Fixed and runtime-verified in source defaults**; run documentation still had a conflicting port and is corrected in this audit |
| 9 | scikit-learn artifact/runtime version mismatch | **Partially fixed**; load/prediction work, but warning and unpinned root dependency remain |
| 10 | API session data stored only in memory | **Still present** |
| 11 | API authentication/rate limiting absent | **Still present** |
| 12 | Iteration log absent | **Fixed and runtime-verified**; the tracked log now exists, with a separate data-retention risk |
| 13 | Test count/report discrepancy | **No current arithmetic discrepancy**; 113 tests are collected and per-file counts sum to 113. Historical report is stale. |

## Evidence by issue

### 1. ChromaDB policy ID metadata

- **Current implementation:** `src/vector_db/ingestion.py::ingest_documents` constructs metadata from source path, file type, category, title, sample flag, optional `data/hr_documents/sources.json` fields, section/page, and chunk index. It does not load `docs/rag-policy-sections.json` or assign `policy_id`, `policy_title`, or policy topics.
- **Persisted data:** read-only inspection of the local, Git-ignored `chroma_db/hr_documents` collection found 186 records. 122 records had `policy_id`; they covered 35 of 36 IDs. `RAG-37S-031` was absent. For every tagged row, policy ID, source path, section, and title matched the registry. Stored chunk counts by source matched current input chunking; embeddings were 384-dimensional.
- **Runtime:** a direct QA vector query succeeded and returned three passages carrying `RAG-37S-034` and source/section metadata.
- **Test evidence:** RAG tests verify chunking, sample/source metadata, and search on a temporary collection; they do not test policy-ID registry mapping.
- **Status:** **Partially fixed.** Existing local records support the mapping for most policies, but the checked-in code cannot reproduce the metadata. Re-ingestion would delete/upsert documents without those IDs, and a clean clone has no `chroma_db/` directory. Re-ingestion was intentionally not run because it would mutate the local index.
- **Remaining risk:** the current graph bridge depends on ignored local state. ID 031 has no indexed record in the inspected collection.

### 2. Missing `SUPPORTS` links for ML-derived training programs

- **Current implementation:** `src/graph_db/seed.py::_build_seed_data` generates one synthetic `TrainingProgram` for each of Human Resources, Research & Development, and Sales. It creates `RECOMMENDS` relationships from dataset roles but does not create `SUPPORTS` relationships for these three programs. `data/graph/relationships.json` has `SUPPORTS` edges for only the five handbook programs.
- **Evidence:** pure, read-only seed construction returned three ML dataset training programs with zero `SUPPORTS` edges each. Those graphs are generated in memory; Neo4j was unavailable, so persisted graph edges could not be inspected.
- **Tests:** existing graph integration tests assert that three dataset synthetic programs are created, but do not require them to link to retention strategies.
- **Status:** **Still present** as a structural absence. Whether each needs a strategy edge is a domain decision; adding arbitrary connections would not be justified.
- **Remaining risk:** `retention_resources_for_department` may omit retention strategies connected only through those programs.

### 3. Shared `Manager` cross-department training contamination

- **Current implementation:** the dataset vocabulary has one `Manager` role with `HAS_ROLE` edges to all three ML departments. The seed builder creates three separate synthetic department programs and a `RECOMMENDS` edge from the shared role to each. `QUESTION_REGISTRY.training_for_department` traverses `Department-[:HAS_ROLE]->JobRole-[:RECOMMENDS]->TrainingProgram` without a department/program ownership condition.
- **Evidence:** evaluating the generated fixture edges using that exact traversal returned all three ML dataset programs for Sales, Human Resources, and Research & Development. Handbook-only Designers and QA each returned their respective program in the same simulation.
- **Tests:** current graph integration coverage verifies there is one Manager node and it connects to three departments; it does not assert department-specific training results. Integration tests were not run because they reset/reseed Neo4j.
- **Status:** **Still present.** Generated seed/query behavior is enough to establish the wrong traversal result; live query confirmation remains unavailable.
- **Remaining risk:** users can receive training recommendations belonging to the other two departments.

### 4. Missing entity aliases

- **Current implementation:** `data/graph/aliases.json` adds `Design`, `Operations`, `Programming`, `Developers`, and `Support` aliases among others. It has no `HR` alias for Human Resources and no `R&D` alias for Research & Development. The dataset alias maps are empty.
- **Normalization:** `src/graph_db/queries.py::_normalize_parameter` lowercases and collapses input whitespace. Department and role template predicates compare canonical names and aliases case-insensitively. Unknown names produce a successful empty graph result.
- **Tests:** integration tests cover case/whitespace matching and aliases like `Design`, `Customer Support`, and `Developers`; they do not cover `HR` or `R&D`. Live graph tests were unavailable.
- **Status:** **Partially fixed.** Existing aliases and normalization work in code, but the named aliases remain missing.
- **Remaining risk:** common abbreviations return empty results without distinguishing unknown alias from an entity with no records.

### 5. Round-robin policy-to-strategy links

- **Current implementation:** `src/graph_db/seed.py::_build_seed_data` iterates policies tagged `retention_related`, selects `strategy_ids[strategy_index % len(strategy_ids)]`, and increments the index. This remains cyclic assignment, not semantic/source-based mapping. The generated edge is marked `basis="inferred"`.
- **Evidence:** the generated 31 policy `SUPPORTS` edges alternate between the two synthetic strategies in registry order. No source relationship labels justify these assignments.
- **Tests:** graph integration tests verify the `inferred` basis is returned, not semantic correctness. Live Neo4j unavailable.
- **Status:** **Still present.**
- **Remaining risk:** policy-to-strategy answers can imply associations not supported by the handbook. The LLM is told to call them inferred, but the underlying mapping remains arbitrary.

### 6. `GOVERNED_BY` relationships for `RAG-37S-025`–`028`

- **Current implementation:** those four policies are sourced from `making-a-career.md`. `GOVERNED_BY_SOURCE` in `src/graph_db/seed.py` maps only the department-specific `titles-for-*.md` files, so no department edge is generated for policies 025–028.
- **Evidence:** the generated seed had no `GOVERNED_BY` edges for these IDs. Its eight edges point to the department title-policy IDs 029–036. Current query `policies_for_department` returns `GOVERNED_BY` results plus global benefit policies, not general career-guide rows.
- **Tests:** current integration test explicitly expects department-specific career IDs only (029–036) and global benefit IDs; it does not test general career guide policies on each department. Live DB unavailable.
- **Status:** **Still present** relative to the previously reported expected behavior. The rows may be intended as company-wide policies, but the query has no company-wide career-policy path.
- **Remaining risk:** questions about career policies for Sales or R&D can omit the general first-year, mastery/titles, pay/promotion, and performance-review material.

### 7. Department-specific benefit retrieval

- **Current implementation:** `benefits_for_department` first matches the requested Department and then returns only Benefits reached from that node. Seed generation intentionally creates `OFFERS` edges from every department to every registry benefit because all 24 benefits are treated as company-wide. `policies_for_department` adds all globally defined benefit policies for a matched department.
- **Tests:** graph integration tests assert every department shares the benefit set and that a requested dataset department receives benefit policies. They were not executed in this audit, because the graph service is down and the suite mutates/seeds the database. Pure seed data constructs the all-department links.
- **Status:** **No longer applicable as originally described.** The current data model has no department-specific benefits to leak across; it deliberately models these benefits as global. Live query correctness remains **UNVERIFIED**.
- **Remaining risk:** if benefits later become department-specific, the current seed rule must change; do not describe current results as department-exclusive benefits.

### 8. ML API port mismatch

- **Current implementation:** `src/ml/attrition-api/app.py` documents Uvicorn without an explicit port (default 8000). `src/ml/attrition-api/client.py` posts to `http://127.0.0.1:8000/predict`. These current defaults match.
- **Runtime:** started `python -m uvicorn app:app --app-dir src/ml/attrition-api --host 127.0.0.1 --port 8000`, then ran `python src/ml/attrition-api/client.py`; the HTTP request returned 200 and `{'attrition': 'Yes', 'probability': 0.8753}`.
- **Tests:** `tests/ml/test_ml_predictor.py` exercises endpoints with `TestClient` but not the network client. The local server/client probe covered the latter.
- **Status:** **Fixed and verified in source defaults/runtime.**
- **Documentation regression found:** README and `docs/run_components.md` previously instructed port 8001 while the client remained fixed at 8000. This audit corrects the guide to port 8000 and notes the collision with the main app's default port.

### 9. Scikit-learn model compatibility

- **Current implementation:** `models/attrition_model/mlp_parameters.json` records scikit-learn 1.6.1. `src/ml/attrition-api/requirements.txt` pins 1.6.1, but root `requirements.txt` leaves `scikit-learn` unpinned.
- **Runtime:** audit Python was 3.14.10 with scikit-learn 1.9.0. `joblib.load`, prediction tests, and standalone API/client call succeeded, but deserialization emitted warnings for `MLPClassifier`, `StandardScaler`, `OneHotEncoder`, `LabelEncoder`, and `LabelBinarizer` from 1.6.1.
- **Status:** **Partially fixed.** There is a compatible optional ML API requirements file, but the normal project environment can load the artifact under another version and warns.
- **Remaining risk:** model persistence is version-sensitive; reproducible inference should use the artifact's recorded scikit-learn version or an explicitly validated migration.

### 10. API session persistence

- **Current implementation:** `src/app/chat.py` keeps `Conversation` objects in a module-level Python dictionary, expires them after 3,600 seconds, and uses a lock per conversation. No SQL/Redis/file-backed session store exists.
- **Tests:** app tests cover health/search; no durable persistence test exists. Session behavior is visible in source.
- **Status:** **Still present.**
- **Remaining risk:** restarts lose sessions; multiple workers do not share state.

### 11. API security

- **Current implementation:** inspected FastAPI app/router has no authentication, authorization, or rate-limit middleware. `POST /chat` uses an unguessable conversation token as an identifier but that is not user authentication. The app accepts user text and optional feature dictionaries.
- **Tests:** no auth/rate-limit tests or security middleware are present.
- **Status:** **Still present.**
- **Remaining risk:** do not expose this demo API to untrusted networks without an external or application-side security layer.

### 12. Agent iteration log

- **Current implementation:** `src/agent/nodes.py::action_node` creates `logs/` and appends JSONL records containing `iteration`, `action`, `tool_input`, and `tool_output`.
- **Runtime evidence:** tracked `logs/agent_iterations.jsonl` exists, is 253,496 bytes, and contains 136 valid JSON records with those four keys. Actions logged include ML, vector, graph, and ask-user calls; iteration values reach 5. The log has 48 apparent sequences starting at iteration 1, including multi-action sequences. These records are existing history, not a test re-run in this audit.
- **Tests:** four logging tests verify schema, sequential iterations, failed tool logging, and omission of employee feature keys from the ML action input/output.
- **Status:** **Fixed and verified** for the missing-file issue.
- **New risk:** the log is committed/tracked and is not redacted. It stores arbitrary tool inputs such as vector query text and ask-user prompts and complete tool outputs including retrieved passages. Employee features are not sent as `ml_prediction` arguments, but user-derived text may contain personal information.

### 13. Test count/report discrepancy

- **Current collection:** `python -m pytest --collect-only -q` reported 113 tests. Per-file counts below sum to 113.
- **Current execution:** `python -m pytest -q -m 'not integration'` reported 96 passed, 2 skipped, 15 deselected, and 7 warnings.
- **Historical files:** `logs/test_results.txt` records an older 109-test Windows run; `docs/test_logs/graph_tests.md` records an older graph-only run. Neither matches current collection and neither should be reused as current evidence.
- **Status:** **No current arithmetic discrepancy.** The old discrepancy report is superseded; the historical test record is stale.
- **Remaining risk:** a full live Neo4j integration run is still needed in a controlled database environment. It must not be run against this user's current graph without approval because fixture setup uses `reset=True`.

## Current per-file collection counts

| Test file | Collected |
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
