# GymTech Cover Sheet Compliance Audit

**Audit date:** 2026-12-10  
**Repository:** current `main` at commit `c6cf820` (source implementation is unchanged from `ae34ac8`; this audit refresh re-ran test collection, the safe test subset, local Chroma inspection, and Neo4j availability checks)
**Official source:** `NLU_Project_Evaluation_Cover_Sheet.pdf` and `NLU Projects - 2026.pdf`, supplied with the course materials but not checked into this repository. The Cover Sheet assigns 20 marks across eight criteria. The course instructions also require a presentation about a fine-tuned LLM and state that the selected base model must be the same model used for fine-tuning and evaluation.

The reports distinguish source implementation, tests, runtime checks, and evidence that could not be obtained. The official Cover Sheet is not checked into the repository. No database reset or seed was run during this audit.

## Status summary for the eight graded criteria

| Cover Sheet evaluation item | Marks | Status | Evidence-based assessment |
|---|---:|---|---|
| Project Idea & Problem Understanding | 2 | **PARTIAL** | GymTech’s HR attrition and policy-support problem is described in README/notebook. The NLU brief requires a task addressed using a fine-tuned LLM; the current Gemini integration is an external tool-calling model and is not fine-tuned here. No selected idea number is recorded, and HR attrition assistant is not among the eight ideas listed in the located NLU project PDF. |
| Dataset Description & Preprocessing | 2 | **PARTIAL** | The local CSV, 1,470 × 35 shape, basic cleaning, encoding, split, scaling, and SMOTE are visible in the notebook. The external dataset source is described generally as IBM but has no citation; the notebook path/dependencies are not clean-run reproducible; preprocessing and CV leakage risks remain. |
| Base Model Explanation | 2 | **PARTIAL** | The classifier is a saved MLP with defined architecture and hyperparameters. The course asks for the pretrained LLM starting point, architecture, and capabilities. Gemini is configured at runtime, but its base-model role is not explained as the model being fine-tuned; it is not modified by this project. |
| Fine-Tuning with LoRA | 3 | **FAIL** | No LoRA/PEFT/Transformers training implementation, adapter, run output, or LoRA explanation is present. The project objective in the course brief explicitly requires LLM fine-tuning. |
| Evaluation Methods | 2 | **PARTIAL** | The notebook evaluates baseline and tuned MLP classifiers with accuracy, precision, recall, F1, ROC AUC, average precision, and plots. It does not evaluate the same base LLM before and after LoRA fine-tuning. Evaluation design also has leakage risks. |
| Results & Comparative Analysis | 4 | **PARTIAL** | Quantitative baseline/tuned MLP metrics and plots exist in notebook outputs. They are not the required base-versus-LoRA LLM comparison, and the notebook outputs were not regenerated during this audit. |
| Structured Output Demonstration | 2 | **PASS** | The standalone ML FastAPI defines a typed JSON prediction response (`attrition`, `probability`) and batch response; tests validate exact endpoint structures and a live local server/client call returned the expected shape. Agent tools also use structured result envelopes. A presentation slide is not in this repository. |
| Public GitHub Repository Submission | 3 | **PASS** | `origin` is configured to the GymTech GitHub repository, and an anonymous `git ls-remote` succeeded. The public Git remote is reachable without credentials. |
| **Total** | **20** |  |  |

### Current Cover Sheet status totals

Counts below are the eight graded criteria above (not the supplementary implementation checklist): **2 PASS, 5 PARTIAL, 1 FAIL, 0 UNVERIFIED, 0 NOT APPLICABLE**.

## Atomic course requirement checklist

| Requirement | Status | Evidence and remaining work |
|---|---|---|
| State a clear project idea and task | **PARTIAL** | `README.md` and notebook describe HR support and attrition prediction. The task is not implemented as a fine-tuned LLM task. |
| Explain the problem being addressed | **PASS** | Notebook project overview and root README describe employee attrition and HR support. |
| Identify the selected project idea number | **UNVERIFIED** | No idea number is recorded in repository files or the blank Cover Sheet. The located list contains eight ideas; GymTech’s HR attrition assistant is not one of them. Instructor approval or a completed project-selection record is needed to confirm eligibility. |
| Identify dataset source | **PARTIAL** | `data/ml/WA_Fn-UseC_-HR-Employee-Attrition.csv` and notebook call it an IBM employee dataset. No stable external citation/download provenance is documented in the notebook. |
| Report dataset size and structure | **PASS** | Notebook output shows 1,470 rows and 35 columns, with the attrition target and employee feature columns. |
| Document preprocessing | **PARTIAL** | Notebook drops four constant/identifier columns, one-hot encodes categorical fields, scales numeric data, splits 70/30, and applies SMOTE. Encoder is fitted before the split; SMOTE happens before 5-fold CV in the tuning search. |
| Identify pretrained base LLM by name | **PARTIAL** | `src/agent/llm.py` uses `ChatGoogleGenerativeAI`, with runtime model from `LLM_MODEL` (default `gemini-3.6-flash`; `.env.example` sets `gemini-3.5-flash-lite`). No selected LLM is documented as the model being fine-tuned. |
| Explain base LLM architecture and capabilities | **FAIL** | No project-authored base LLM architecture/capabilities description or base-model report is present. |
| Explain LoRA | **FAIL** | No LoRA explanation is present in the project materials. |
| Apply LoRA to the selected model | **FAIL** | No adapter training or LoRA artifacts exist; dependencies do not include `peft`, `transformers`, or a LoRA training framework. |
| Fine-tune and evaluate the same selected base model | **FAIL** | Current model training is a conventional scikit-learn MLP. Gemini is only called for tool selection/answer generation. |
| State evaluation methods | **PARTIAL** | Notebook uses a holdout set, 5-fold randomized hyperparameter search, classification metrics, ROC, and precision-recall. Not a before/after LLM evaluation. |
| Provide quantitative results and comparison | **PARTIAL** | Saved notebook outputs compare two MLP configurations; no base/LoRA LLM results. |
| Provide visual plots | **PARTIAL** | Notebook includes confusion-matrix, ROC, PR, and exploratory plots for the MLP exercise. No LoRA comparison plots. |
| Demonstrate structured task output | **PASS** | `src/ml/attrition-api/app.py` returns typed prediction JSON; `tests/ml/test_ml_predictor.py` and live local client execution verify it. |
| Include structured output examples in presentation | **UNVERIFIED** | API schema examples/tests exist, but no presentation file was found in the repository. The course presentation may exist outside the repository. |
| Submit public GitHub repository | **PASS** | Anonymous remote lookup succeeded for the configured GitHub origin. |

The course handout also requires the presentation to cover the project idea, dataset, base model, LoRA, evaluation, results/plots, and structured output. No `.ppt`, `.pptx`, or project presentation PDF is in this repository; the presentation deliverable remains **UNVERIFIED**.

## Current GymTech implementation checklist

These rows audit the working application requested in the audit brief. They do not replace the course Cover Sheet scores.

### Machine learning

| Requirement | Status | Evidence |
|---|---|---|
| Dataset file present and readable | **PASS** | CSV is in `data/ml/`; notebook output reports 1,470 rows × 35 columns and no nulls. |
| Training workflow present | **PARTIAL** | Notebook contains baseline/tuned MLP training and model export cells. No standalone training script; it reads a bare CSV filename rather than `data/ml/...`, and its imports (`imblearn`, SciPy, seaborn, matplotlib) are not all declared in root requirements. |
| Train/inference preprocessing aligned | **PARTIAL** | `models/attrition_model/mlp_model.joblib` contains model, scaler, encoder, label encoder and feature order; `src/ml/predictor.py` applies them. Runtime predictions work. Notebook fits the one-hot encoder before train/test split, which leaks test vocabulary. |
| Saved model loaded and used | **PASS** | Direct model loading, `tests/ml/test_ml_predictor.py`, agent tool tests, and local API/client execution succeeded. |
| Expected features and output shape | **PASS** | 23 numeric and 7 categorical features; output is `attrition` plus probability. |
| Missing and invalid values | **PARTIAL** | Missing fields and invalid numeric fields get structured errors. Invalid category values reach an encoder configured with `handle_unknown="error"` and collapse to generic `tool_error` in `src/ml/predict.py`; they are not identified as field-specific validation errors by the agent wrapper. The standalone API has stricter Pydantic constraints. |
| Independent predictor and Agent integration | **PASS** | Predictor wrapper tests execute independently; scripted-agent tests execute the actual ML tool through the action node. A current live Gemini-plus-ML full conversation was not run as a separate scenario. |
| Artifact/runtime version compatibility | **PARTIAL** | Artifact metadata says scikit-learn 1.6.1; audit runtime was 1.9.0. Loading/inference/API-client request succeeded but emitted five `InconsistentVersionWarning`s. Root requirements do not pin this version. |
| Reproducible evaluation | **PARTIAL** | Notebook stores metrics/plots, but environment and path issues plus preprocessing/CV leakage mean results are not a clean reproducible evaluation. |

### ChromaDB and RAG

| Requirement | Status | Evidence |
|---|---|---|
| Current ingestion code loads, chunks, embeds, persists | **PASS** | `src/vector_db/ingestion.py`; chunk size 800/overlap 120; ONNX `all-MiniLM-L6-v2`; Chroma collection configured for HNSW cosine. |
| Persisted collection exists and is searchable | **PASS** | Read-only inspection found `hr_documents`, 186 chunks, 384-dimensional vectors; a direct semantic search returned three passages with sources and distances. Live RAG tests passed. |
| Persisted documents match current input chunking | **PASS** | Per-source stored chunk counts matched re-computed counts from the 17 current supported input files. |
| Policy metadata is generated reproducibly | **FAIL** | Current ingestion source never reads the policy registry or attaches `policy_id`. Existing local database contains 122 tagged records/35 IDs, with ID 031 absent, but is ignored by Git. Re-index was not run because it would overwrite local data. |
| Vector retrieval tool integration | **PASS** | Direct Chroma retrieval and tool wrapper test passed. Scripted-agent tool execution is covered. |
| Full RAG-to-Neo4j lookup | **UNVERIFIED** | Existing tagged passages can supply an ID, but Neo4j is unavailable; no full current live cross-store query was verified. |

### Neo4j graph

| Requirement | Status | Evidence |
|---|---|---|
| Schema and constraints defined | **PASS** | `src/graph_db/schema.py` declares six labels, seven endpoint definitions/six types, relationship property `basis`, and uniqueness constraints. |
| Seed validation and seed data generation | **PASS** | Read-only `_build_seed_data()` succeeded and generated 8 departments, 33 roles, 8 training programs, 36 policies, 24 benefits, and 2 strategies. Unit tests for validation pass. |
| Graph logical correctness | **PARTIAL** | Generated data has incorrect cross-department training results through shared `Manager`, absent global career-policy department links, round-robin inferred policy-strategy links, and no strategy edges for the three generated ML training programs. |
| Query templates and parameter validation | **PASS** | Eight fixed parameterized templates and unit validation/error tests exist; no arbitrary Cypher generation. |
| Live graph query execution and persisted graph contents | **UNVERIFIED** | `get_driver()` returned `GraphConnectionError` for `bolt://localhost:7687`; no Neo4j container appeared in `docker compose ps`. Database seeding/reset was deliberately not attempted. |
| Department benefit behavior | **PASS** in seed model; **UNVERIFIED** live | Query is constrained by the matched department; all 24 seeded benefits are intentionally company-wide and linked to each department. Live DB query unavailable. |

### LangGraph, APIs, and quality

| Requirement | Status | Evidence |
|---|---|---|
| Workflow graph and conditional routing | **PASS** | `src/agent/graph.py`, `routing.py`, and unit tests cover no-tool, tool, loop, and max-action routes. |
| First-call-per-iteration behavior | **PASS** | `action_node` executes first call and records extra calls as skipped; graph tests verify it. |
| Iteration limit | **PARTIAL** | Constant of five is tested. `MAX_AGENT_ITERATIONS` environment config does not control it. |
| Human-in-the-loop pause/resume | **PASS** scripted/CLI; **PARTIAL** overall | State and CLI resume tests pass. Browser session code handles resume in process memory, but no `/chat` endpoint integration test exercises this path. |
| Error paths and model failure | **PASS** in unit/mocked tests | Invalid tools, wrapper failures, LLM exceptions, missing/invalid employee data, and empty graph results have tests. Neo4j outage was observed. |
| Grounded final answer quality | **PARTIAL** | Prompt restricts generation to tool-result JSON, tests cover formatting/notes, and agent logs show multi-action sequences. No live multi-source agent response was re-run in this audit; there is no factuality checker. |
| Agent logs | **PARTIAL** | Existing tracked `logs/agent_iterations.jsonl` has 136 structurally consistent records and iteration values up to 5. It stores tool inputs/outputs without redaction, including user-derived search/clarification text and retrieved document chunks. |
| Chat API session persistence | **PARTIAL** | `src/app/chat.py` stores per-process conversations in memory and expires them after an hour; no durable store. |
| API authentication/rate limits | **FAIL** for exposed deployment | No auth, authorization, or rate-limit middleware is implemented. Suitable only for trusted/local demo unless fronted by controls. |
| Current tests and integration confidence | **PARTIAL** | 113 collected; non-integration run passed 96 and skipped 2, while 15 DB-marked integration tests were intentionally deselected. No full live Gemini+Neo4j+Chroma end-to-end run. |

## Runtime evidence and unavailable checks

- `python -m pytest --collect-only -q`: 113 tests collected.
- `python -m pytest -q -m 'not integration'`: 96 passed, 2 skipped, 15 deselected, 7 warnings.
- Standalone ML API on `127.0.0.1:8000` plus `python src/ml/attrition-api/client.py`: HTTP 200; `{'attrition': 'Yes', 'probability': 0.8753}`. Five scikit-learn version warnings were emitted when loading the artifact.
- Local Chroma collection query: success, three passages with source/section/policy metadata for the QA title query.
- Neo4j read-only connectivity probe: unavailable. The 15 `integration`-marked tests were not run because their fixtures include graph seeding and `reset=True` behavior.
- Gemini tool-call smoke test ran in the configured environment as part of the non-integration suite. No real multi-tool conversational scenario against both graph and vector services was possible with Neo4j down.

## Submission assessment

The application demonstrates a useful combination of an HR attrition classifier, local document retrieval, graph query templates, and an LLM tool workflow. The course objective and grading rubric explicitly require a selected base LLM fine-tuned with LoRA and a before/after comparison on that same model. That work is absent. The project also has unresolved data correctness/reproducibility issues above. The project is **not ready for submission against the located Cover Sheet** until course expectations are addressed and missing evidence is produced.
