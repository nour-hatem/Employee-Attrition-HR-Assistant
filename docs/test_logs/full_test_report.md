# Full Test & Agent Iteration Report

Date: 2026-12-07 UTC  
Environment: Windows 11, Python 3.11.9 (`.venv`), Neo4j 5 Community (`docker compose`), ChromaDB (`./chroma_db`), Google Gemini (`gemini-3.5-flash-lite`)

---

## 1. Automated Test Suite (`pytest -v`)

Command executed from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Result:

```text
121 passed, 5 warnings in 37.37s
```

*(The 5 warnings are scikit-learn `InconsistentVersionWarning` notices for loading the saved `1.6.1` MLP bundle under `1.9.1`.)*

### Coverage by Test Module

| Test File | Scope | Outcome |
|---|---|---|
| `tests/graph/test_cli.py` | Neo4j CLI commands, argument validation, live query | 7 passed |
| `tests/graph/test_queries_integration.py` | Idempotent seeding, rollback, aliases, all 8 Cypher queries | 14 passed |
| `tests/graph/test_queries_unit.py` | Registry validation, parameter errors, Neo4j error mapping | 19 passed |
| `tests/test_agent_action.py` | Real tool execution in `action_node`, error sanitization | 7 passed |
| `tests/test_agent_behavior.py` | `ask_user` pause/resume, 5-iteration cap, error recovery | 3 passed |
| `tests/test_agent_decision.py` | `decision_node` prompt binding and safe LLM failure handling | 3 passed |
| `tests/test_agent_generation.py` | `generation_node` synthesis, 429/secret-safe fallback | 4 passed |
| `tests/test_agent_graph.py` | LangGraph compilation, state reducers, routing thresholds | 6 passed |
| `tests/test_agent_tools.py` | `predict_attrition`, adapters, LangChain `@tool` schemas, live Chroma/Neo4j | 16 passed |
| `tests/test_api.py` | FastAPI `/health`, `/search`, `/chat` multi-turn session API | 4 passed |
| `tests/test_app_cli.py` | Interactive CLI direct answer, `ask_user` resume, EOF & invalid JSON | 4 passed |
| `tests/test_chat_service.py` | `extract_sources`, `extract_limitations`, `run_agent_turn`, Streamlit helpers | 5 passed |
| `tests/test_feature_extraction.py` | Natural-language feature parsing, baseline imputation, graph flow | 6 passed |
| `tests/test_llm_smoke.py` | Live Gemini tool-calling smoke test | 1 passed |
| `tests/test_logger.py` | JSONL iteration trace logging (`iteration`, `selected_action`, `tool_input`, `tool_output`) | 1 passed |
| `tests/test_ml_predictor.py` | Canonical bundle loading, `/predict`, `/predict/batch`, `/predict/explain` | 8 passed |
| `tests/test_rag.py` | Chunking, Markdown section parsing, ChromaDB ingestion, `policy_id` metadata | 6 passed |
| `tests/test_scaffold.py` | Iteration limit, empty ML safety, overlap chunking | 3 passed |

*(Additional historical Neo4j integration logs are recorded in `docs/test_logs/graph_tests.md` and `logs/graph_tests.log`.)*

---

## 2. Live End-to-End Multi-Tool Agent Trace

Live execution through `build_graph().invoke(create_initial_state(...))` exercises all three tools (`ml_prediction`, `vector_search`, `graph_search`) and writes per-iteration JSON lines to `logs/agent_iterations.log`.

**Prompt:**
> Assess the attrition risk for a 26-year-old single female laboratory technician in Research & Development earning $2,450/month who works overtime, travels frequently, has work-life balance 1, and has 1 year at the company. Also check the handbook policy on sabbatical leave and look up training programs for Research & Development.

**Recorded Console & Iteration Logs:**

```text
INFO src.agent.nodes event=decision_completed iteration_count=0 node=decision_node
INFO src.agent.nodes event=action_executed awaiting_user=False iteration_count=1 node=action_node success=True tool=ml_prediction
INFO src.agent.iterations iteration=1 selected_action=ml_prediction tool_input={"feature_count": 9, "provided_keys": ["Age", "BusinessTravel", "Department", "Gender", "JobRole", "MaritalStatus", "OverTime", "WorkLifeBalance", "YearsAtCompany"]} success=True
INFO src.agent.nodes event=decision_completed iteration_count=1 node=decision_node
INFO src.agent.nodes event=action_executed awaiting_user=False iteration_count=2 node=action_node success=True tool=vector_search
INFO src.agent.iterations iteration=2 selected_action=vector_search tool_input={"query": "sabbatical leave policy"} success=True
INFO src.agent.nodes event=decision_completed iteration_count=2 node=decision_node
INFO src.agent.nodes event=action_executed awaiting_user=False iteration_count=3 node=action_node success=True tool=graph_search
INFO src.agent.iterations iteration=3 selected_action=graph_search tool_input={"parameters": {"department": "Research & Development"}, "question_type": "training_for_department"} success=True
INFO src.agent.nodes event=decision_completed iteration_count=3 node=decision_node
INFO src.agent.nodes event=generation_completed fallback=False iteration_count=3 node=generation_node
```

**Persisted JSONL Entries (`logs/agent_iterations.log`):**

```json
{"timestamp": "2026-12-07T21:17:14.941675+00:00", "iteration": 1, "selected_action": "ml_prediction", "tool_input": {"feature_count": 9, "provided_keys": ["Age", "BusinessTravel", "Department", "Gender", "JobRole", "MaritalStatus", "OverTime", "WorkLifeBalance", "YearsAtCompany"]}, "tool_output": {"success": true, "error": null, "data": {"attrition": "Yes", "probability": 0.9694, "top_factors": [{"feature": "JobRole", "value": "Laboratory Technician", "impact": 0.1155, "direction": "increases_risk"}, {"feature": "OverTime", "value": "Yes", "impact": 0.0667, "direction": "increases_risk"}, {"feature": "BusinessTravel", "value": "Travel_Frequently", "impact": 0.0523, "direction": "increases_risk"}, {"feature": "MaritalStatus", "value": "Single", "impact": 0.047, "direction": "increases_risk"}, {"feature": "WorkLifeBalance", "value": 1, "impact": 0.0419, "direction": "increases_risk"}], "explanation_method": "perturbation_sensitivity", "provided_fields": ["Age", "BusinessTravel", "Department", "Gender", "JobRole", "MaritalStatus", "OverTime", "WorkLifeBalance", "YearsAtCompany"], "imputed_fields": ["DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction", "HourlyRate", "JobInvolvement", "JobLevel", "JobSatisfaction", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager", "EducationField"], "imputed_count": 21}}}
{"timestamp": "2026-12-07T21:17:16.718536+00:00", "iteration": 2, "selected_action": "vector_search", "tool_input": {"query": "sabbatical leave policy"}, "tool_output": {"success": true, "error": null, "data": {"count": 3, "documents": [{"source": "sample/basecamp-handbook/benefits-and-perks.md", "page": null, "policy_id": "RAG-37S-011", "distance": 0.3145267963409424, "text": "Document: benefits and perks Section: Sabbatical Policy ID: RAG-37S-011 In addition to annual PTO and holidays, every *three* years employees may take a 6-week paid sabbatical. Give your team a hea..."}, {"source": "sample/basecamp-handbook/benefits-and-perks.md", "page": null, "policy_id": "RAG-37S-010", "distance": 0.49524766206741333, "text": "Document: benefits and perks Section: Paid Time Off Policy ID: RAG-37S-010 37signals offers 20 days of vacation and personal days plus [11 local holidays](https://3.basecamp.com/2914079/buckets/281..."}, {"source": "sample/basecamp-handbook/stateFMLA.md", "page": null, "policy_id": null, "distance": 0.5164225101470947, "text": "Document: stateFMLA Section: State Medical and Family Leave Provisions Below are states that have Paid Medical and Family Leave provisions and in which 37signals has employees. If you work in one o..."}]}}}
{"timestamp": "2026-12-07T21:17:21.187711+00:00", "iteration": 3, "selected_action": "graph_search", "tool_input": {"parameters": {"department": "Research & Development"}, "question_type": "training_for_department"}, "tool_output": {"success": true, "error": null, "data": {"count": 3, "results": [{"entity": "Synthetic ML Dataset Training — Human Resources", "relationship": "RECOMMENDS", "properties": {"synthetic": true, "level": "sample", "program_id": "synthetic-training:ml-dataset:human-resources", "name": "Synthetic ML Dataset Training — Human Resources"}}, {"entity": "Synthetic ML Dataset Training — Research & Development", "relationship": "RECOMMENDS", "properties": {"synthetic": true, "level": "sample", "program_id": "synthetic-training:ml-dataset:research-development", "name": "Synthetic ML Dataset Training — Research & Development"}}, {"entity": "Synthetic ML Dataset Training — Sales", "relationship": "RECOMMENDS", "properties": {"synthetic": true, "level": "sample", "program_id": "synthetic-training:ml-dataset:sales", "name": "Synthetic ML Dataset Training — Sales"}}]}}}
```

**Grounded Output Summary:**
- Reported `Attrition Prediction: Yes` (`96.94%`) with top 5 perturbation factors (`JobRole`, `OverTime`, `BusinessTravel`, `MaritalStatus`, `WorkLifeBalance`).
- Summarized the 6-week paid sabbatical rule from `sample/basecamp-handbook/benefits-and-perks.md` (`RAG-37S-011`).
- Listed the recommended training programs for Research & Development from Neo4j.
- Included **Sources** (`RAG-37S-011`, `RAG-37S-010`, `stateFMLA.md`, Graph records) and **Limitations** (risk signal disclaimer, 21 imputed baseline features disclosure, sample handbook notice, synthetic training fixtures notice).
