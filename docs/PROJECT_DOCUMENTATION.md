# Employee Attrition HR Assistant — Complete Technical Documentation

> [!IMPORTANT]
> **Decision Support Only:** This system combines statistical attrition risk estimation, retrieval-augmented generation (RAG) over sample HR documentation, and a Neo4j knowledge graph. Model outputs are statistical risk signals for supportive human review—never causal proof and never the sole basis for hiring, promotion, compensation, discipline, or termination decisions.

---

## Table of Contents

1. [Project Overview & System Architecture](#1-project-overview--system-architecture)
2. [LangGraph Agent Graph — Nodes, Edges, State & Routing](#2-langgraph-agent-graph--nodes-edges-state--routing)
3. [Neo4j HR Knowledge Graph — Schema, Nodes, Edges & Queries](#3-neo4j-hr-knowledge-graph--schema-nodes-edges--queries)
4. [Cross-Store `policy_id` Bridge (ChromaDB ↔ Registry ↔ Neo4j)](#4-cross-store-policy_id-bridge-chromadb--registry--neo4j)
5. [Machine Learning Pipeline — Prediction, NL Extraction & Explanations](#5-machine-learning-pipeline--prediction-nl-extraction--explanations)
6. [RAG Document Ingestion & Retrieval Pipeline](#6-rag-document-ingestion--retrieval-pipeline)
7. [Application Interfaces & HTTP API Reference](#7-application-interfaces--http-api-reference)
8. [Configuration, Observability & PII-Conscious Logging](#8-configuration-observability--pii-conscious-logging)
9. [Operations, Repository Map & Testing](#9-operations-repository-map--testing)
10. [Data Boundaries, Limitations & Responsible AI Governance](#10-data-boundaries-limitations--responsible-ai-governance)

---

## 1. Project Overview & System Architecture

HR teams need to evaluate employee attrition risk alongside organizational context—such as handbook policies, benefits, career progression rules, training programs, and retention strategies. In practice, this evidence lives across three disconnected silos:

1. **Tabular Employee Profiles (ML):** Quantitative and categorical HR attributes used to estimate attrition probability and sensitivity drivers.
2. **Unstructured HR Documents (RAG):** Narrative handbooks, leave policies, and benefit descriptions stored in Markdown, text, and PDF files.
3. **Organizational Relationship Data (Knowledge Graph):** Structured links between departments, job roles, benefits, training programs, policies, and retention strategies.

The **Employee Attrition HR Assistant** unifies all three layers behind a single **LangGraph** state-machine agent (`src/agent/graph.py`), served consistently across a **Streamlit Web UI**, an **interactive CLI**, and a **FastAPI `/chat` API**, alongside a **standalone ML FastAPI** service and a **Neo4j Graph CLI**.

### End-to-End System Architecture

```mermaid
flowchart TB
    subgraph UI["User & Client Interfaces"]
        ST["Streamlit Web UI\n(src/app/streamlit_app.py :8501)"]
        CLI["Interactive Terminal CLI\n(src/app/cli.py)"]
        API["Unified FastAPI Server\n(src/app/api.py :8000)\n/health, /search, /chat"]
        MLAPI["Standalone ML FastAPI\n(src/ml/attrition-api/app.py :8001)\n/health, /predict, /predict/explain, /predict/batch"]
        GCLI["Manual Graph CLI\n(src/graph_db/cli.py)"]
    end

    subgraph ORCH["Conversation & LangGraph Orchestration"]
        CS["Shared Chat Service\n(src/app/chat_service.py)\nrun_agent_turn, extract_sources,\nextract_limitations, build_fallback_answer"]
        LG["Compiled LangGraph StateGraph\n(src/agent/graph.py)\ndecision_node -> action_node -> generation_node"]
        LLM["Google Gemini LLM\n(src/agent/llm.py)\nChatGoogleGenerativeAI"]
        LOG["PII-Conscious Logger\n(src/utils/logger.py)\nlogs/agent_iterations.log"]
    end

    subgraph DATA["Intelligence & Data Backends"]
        ML["ML Predictor & NL Extractor\n(src/ml/predict.py, predictor.py,\nfeature_extraction.py)\nmodels/attrition_model/mlp_model.joblib"]
        RAG["ChromaDB Vector Store\n(src/vector_db/ingestion.py, retriever.py)\nONNX all-MiniLM-L6-v2 (./chroma_db)"]
        NEO["Neo4j 5 Knowledge Graph\n(src/graph_db/queries.py, seed.py, schema.py)\nbolt://localhost:7687"]
        REG["Policy Registry\n(docs/rag-policy-sections.json)\n36 immutable RAG-37S-### IDs"]
    end

    ST --> CS
    CLI --> CS
    API --> CS
    API -->|"POST /search"| RAG
    MLAPI --> ML
    GCLI --> NEO

    CS --> LG
    LG <--> LLM
    LG -->|"action_node trace"| LOG
    LG -->|"ml_prediction"| ML
    LG -->|"vector_search"| RAG
    LG -->|"graph_search"| NEO

    REG -.->|"policy_id tags on chunks"| RAG
    REG -.->|"HRPolicy & Benefit nodes"| NEO
```

### Key Architectural Guarantees

- **Strict Turn Cap:** The agent enforces `MAX_ITERATIONS = MAX_AGENT_ITERATIONS` (default `5` in `src/utils/config.py`) so it cannot loop indefinitely.
- **Single Action Per Step:** Even if the LLM emits parallel tool calls in one message, `action_node` executes only the first tool call (`tool_calls[0]`) and marks the rest `skipped`, preserving deterministic iteration counting and trace logging.
- **Zero-PII Graph Boundary:** Neo4j holds **no `Employee` node** and never receives employee features, identifiers, or ML risk scores.
- **Zero-Argument ML Privacy Boundary:** The `ml_prediction` tool accepts no LLM arguments; employee features live exclusively in `AgentState["employee_features"]` or are extracted from user messages by deterministic regex rules in `src/ml/feature_extraction.py`.
- **Graceful Degradation:** When `GOOGLE_API_KEY` is missing or rate-limited (`429 RESOURCE_EXHAUSTED`), `generation_node` automatically falls back to `build_fallback_answer()`, producing a structured summary from `tool_results`, `sources`, and `limitations`.

---

## 2. LangGraph Agent Graph — Nodes, Edges, State & Routing

The agent workflow is defined in `src/agent/graph.py` (`build_graph`), using state from `src/agent/state.py`, node implementations from `src/agent/nodes.py`, conditional edge routers from `src/agent/routing.py`, and tools from `src/agent/tools.py`.

### LangGraph `StateGraph` Topology

```mermaid
flowchart TD
    START(["START"]) --> DEC["decision_node\n(src/agent/nodes.py)\nLLM + bound tools: ml_prediction,\nvector_search, graph_search, ask_user"]

    DEC --> RAD{"route_after_decision\n(src/agent/routing.py)\nlast_message.tool_calls?"}

    RAD -->|"Has tool_calls"| ACT["action_node\n(src/agent/nodes.py)\n1. Execute tool_calls[0] only\n2. Skip extra calls\n3. Extract NL features for ML\n4. iteration_count += 1\n5. Write JSONL trace"]
    RAD -->|"No tool_calls\n(or decision LLM fallback)"| GEN["generation_node\n(src/agent/nodes.py)\nSynthesize answer from\ntool_results + sources + limitations"]

    subgraph TOOLS["Allow-Listed Tool Dispatch"]
        T1["ml_prediction\n(reads AgentState + NL text)"]
        T2["vector_search\n(ChromaDB RAG query)"]
        T3["graph_search\n(Neo4j Cypher registry)"]
        T4["ask_user\n(sets awaiting_user = True)"]
    end

    ACT -.-> T1
    ACT -.-> T2
    ACT -.-> T3
    ACT -.-> T4

    ACT --> RAA{"route_after_action\n(src/agent/routing.py)\nPriority-ordered checks"}

    RAA -->|"1. iteration_count >= MAX_ITERATIONS (5)"| GEN
    RAA -->|"2. awaiting_user == True"| END_PAUSE(["END\n(Human-in-the-Loop Pause)"])
    RAA -->|"3. Otherwise\n(more evidence needed)"| DEC

    GEN -->|"Gemini response or\nbuild_fallback_answer()"| END_DONE(["END\n(final_answer populated)"])
```

### `AgentState` Schema (`src/agent/state.py`)

`AgentState` is a `TypedDict` shared across every node and edge in the compiled graph:

| Field | Type & Reducer | Initial Value (`create_initial_state`) | Purpose |
|---|---|---|---|
| `messages` | `Annotated[list[AnyMessage], add_messages]` | `[HumanMessage(content=question)]` | Full LangChain message history (`HumanMessage`, `AIMessage`, `ToolMessage`). `add_messages` appends new messages returned by nodes. |
| `tool_results` | `Annotated[list[dict], operator.add]` | `[]` | Ordered list of `{"tool": str, "args": dict, "result": dict}` records accumulated during the current question. |
| `iteration_count` | `int` (overwrite) | `0` | Number of `action_node` executions in the current question; capped by `MAX_ITERATIONS` (default `5`). |
| `employee_features` | `dict` (overwrite) | `dict(employee_features or {})` | Active employee attribute dictionary (0–30 IBM HR fields). Persists across turns in a session and updates via NL extraction. |
| `final_answer` | `str` (overwrite) | `""` | Grounded Markdown response produced by `generation_node` (empty when paused on `ask_user`). |
| `awaiting_user` | `bool` (overwrite) | `False` | Set to `True` when `action_node` executes `ask_user`, signaling `route_after_action` to exit early to `END` for user input. |

### Multi-Turn State Lifecycle (`run_agent_turn` in `src/app/chat_service.py`)

Every UI and API caller invokes the graph through `run_agent_turn(question, employee_features=None, state=None, graph=None)`, which handles three distinct turn modes:

1. **Initial Turn (`state is None`):** Calls `create_initial_state(question, employee_features)` with `iteration_count=0`, `tool_results=[]`, `awaiting_user=False`.
2. **Human-in-the-Loop Resume (`state["awaiting_user"] == True`):** Appends the user's reply as a `HumanMessage`, merges any newly supplied `employee_features`, sets `awaiting_user=False`, and **preserves** `iteration_count` and `tool_results` so the agent continues seamlessly within the same 5-iteration budget.
3. **Subsequent New Question (`state["awaiting_user"] == False`):** Appends the new `HumanMessage` and merges `employee_features`, while **resetting** `iteration_count=0`, `tool_results=[]`, and `final_answer=""` for the new question.

### Node-by-Node Mechanics (`src/agent/nodes.py`, `routing.py`, `llm.py`)

#### 1. `decision_node(state)`
- **LLM Binding:** Calls `get_llm().bind_tools(tools)` where `get_llm()` (`src/agent/llm.py`) constructs `ChatGoogleGenerativeAI(model=model, timeout=60, max_retries=2)` using `LLM_PROVIDER` (must be `"google"`), `LLM_MODEL` (default `"gemini-3.6-flash"`), and `GOOGLE_API_KEY` / `GEMINI_API_KEY`.
- **Prompt Rules (`DECISION_PROMPT`):**
  - Always invoke `ml_prediction` **first** for attrition-risk questions (because `employee_features` may already exist in state or in the user's natural-language prompt). Only call `ask_user` if `ml_prediction` fails with `missing_features`.
  - When `vector_search` returns a chunk with a `policy_id` (e.g., `RAG-37S-011`), chain `graph_search(question_type="policy_details", parameters={"policy_id": ...})` to inspect linked benefits and retention strategies.
  - Never call `ask_user` for greetings or general capability questions—stop immediately without calling any tool.
  - Never repeat a failed tool call with identical arguments; stop as soon as evidence is sufficient.
- **Fault Tolerance:** If `get_llm()` or `.invoke()` raises an exception (e.g., missing API key or network/quota error), `decision_node` logs `event=decision_unavailable fallback=True` and returns `AIMessage(content="The decision model is unavailable.")` with no `tool_calls`. `route_after_decision` then routes directly to `generation_node`.

#### 2. `route_after_decision(state)`
Inspects `messages[-1].tool_calls`:
- Returns `"action_node"` if `tool_calls` is truthy.
- Returns `"generation_node"` otherwise.

#### 3. `action_node(state)`
Executes tools safely with strict guards:
- **Single-Action-Per-Iteration Guard:** Only `tool_calls[0]` is executed. Any additional calls (`tool_calls[1:]`) are immediately answered with `ToolMessage` containing `error_response("skipped", "Only one action per iteration.")`.
- **Allow-List & Argument Validation:**
  - Unknown tool name → `{"success": False, "data": None, "error": {"code": "unknown_tool", "message": "Unknown tool."}}`.
  - Pydantic `ValidationError` on `tool.invoke(args)` → `invalid_arguments`.
  - Unhandled exception → `tool_error`.
- **ML Feature Extraction & Imputation Trigger:** When `tool_name == "ml_prediction"`:
  1. `_extract_turn_features(messages)` collects all `HumanMessage` texts in the active turn (stopping at the last non-tool `AIMessage`) and parses attributes via `extract_features_from_text()`.
  2. Merges `{**state["employee_features"], **extracted}` into `updated_features` and persists it back to `AgentState["employee_features"]`.
  3. Calls `run_ml_prediction(updated_features, include_explanation=True, allow_defaults=bool(updated_features))`. If at least 1 feature exists (`allow_defaults=True`), missing fields are imputed from IBM HR baselines; if 0 features exist, `predict_attrition` returns `code="missing_features"`.
- **Iteration Counter, Pause Flag & Observability:**
  - Increments `iteration_count` (`next_iteration = state["iteration_count"] + 1`).
  - Sets `awaiting_user = (tool_name == "ask_user")`.
  - Emits non-PII `log_agent_event()` and appends a structured JSONL trace via `log_iteration_trace()`.

#### 4. `route_after_action(state)`
Evaluates stop conditions in strict priority order:
1. `state.get("iteration_count", 0) >= MAX_ITERATIONS` (`5`) → `"generation_node"` (forces final synthesis even if `ask_user` was called on iteration 5).
2. `state.get("awaiting_user")` → `END` (pauses execution so the UI/CLI/API can collect user input).
3. Default → `"decision_node"` (continues reasoning with the new `ToolMessage` in state).

#### 5. `generation_node(state)`
Synthesizes the final user-facing response:
- Extracts the latest `HumanMessage` question, deduplicated `sources` (`extract_sources`), and `limitations` (`extract_limitations`).
- Sends `{"question", "tool_results", "sources", "limitations"}` as JSON with `GENERATION_PROMPT` to `get_llm()`.
- **Enforced Grounding & Data Boundary Rules:** Never invent policies or causal claims; present ML output as a statistical signal for human review; cite RAG chunks (`source`, `section`, `page`, `policy_id`) and Graph `HRPolicy` records (`policy_id`, `title`, `source_file`, `section_heading`); disclose sample handbook data, synthetic training/retention fixtures, `basis='inferred'` edges, and company-wide benefits.
- **Deterministic Fallback & Limitation Guard:** If Gemini raises a `429` / `resource_exhausted` / `quota` error or is otherwise unavailable, `generation_node` calls `build_fallback_answer(...)` with an explicit `llm_error_note`. Even when Gemini succeeds, if `limitations` is non-empty and `"limitation"` is absent from the generated text, `generation_node` appends a `### Limitations` section automatically.

### Agent Tools Reference (`src/agent/tools.py`)

All tools return a uniform envelope:
```json
{
  "success": true,
  "data": { ... },
  "error": null
}
```
or on failure:
```json
{
  "success": false,
  "data": null,
  "error": { "code": "...", "message": "..." }
}
```

| Tool Name | Arguments | Underlying Implementation | Purpose & Constraints |
|---|---|---|---|
| `ml_prediction` | *(none)* | `run_ml_prediction()` → `src.ml.predict.predict_attrition()` | Predicts attrition label, probability, and top 5 perturbation factors from `AgentState["employee_features"]` + NL extraction. Never takes arguments from the LLM. |
| `vector_search` | `query: str`, `k: int = 3` | `run_vector_search()` → `src.vector_db.retriever.search_hr_policies()` | Semantic search over ChromaDB `hr_documents`. Returns chunk text, `source`, `page`, `policy_id`, `metadata`, and cosine `distance`. |
| `graph_search` | `question_type: str`, `parameters: dict` | `run_graph_search()` → `src.graph_db.queries.query_hr_graph()` | Executes one of 8 parameterized Cypher queries against Neo4j. |
| `ask_user` | `question: str`, `missing_fields: list[str] \| None = None` | Returns payload `{question, missing_fields}` | Pauses the graph (`awaiting_user=True`) to request missing employee attributes or clarification. |

### Verified Execution Sequences

#### Live Multi-Tool Sequence (3 Iterations)

Observed in `docs/test_logs/full_test_report.md` for the query: *"Assess the attrition risk for a 26-year-old single female laboratory technician in Research & Development earning $2,450/month who works overtime, travels frequently, has work-life balance 1, and has 1 year at the company. Also check the handbook policy on sabbatical leave and look up training programs for Research & Development."*

```mermaid
sequenceDiagram
    actor User
    participant App as App / chat_service
    participant Dec as decision_node (Gemini)
    participant Act as action_node
    participant ML as ML Predictor
    participant RAG as ChromaDB
    participant Neo as Neo4j Graph
    participant Gen as generation_node

    User->>App: Submit multi-part prompt
    App->>Dec: START -> initial AgentState (iteration_count=0)

    Dec-->>Act: tool_call: ml_prediction()
    Act->>ML: Extract 9 NL features + impute 21 defaults
    ML-->>Act: Attrition=Yes, p=0.9694, top_factors[5]
    Note over Act: iteration_count = 1, log JSONL trace

    Act->>Dec: route_after_action -> decision_node
    Dec-->>Act: tool_call: vector_search("sabbatical leave policy")
    Act->>RAG: Query top-3 chunks
    RAG-->>Act: RAG-37S-011 (Sabbatical), RAG-37S-010 (PTO), stateFMLA.md
    Note over Act: iteration_count = 2, log JSONL trace

    Act->>Dec: route_after_action -> decision_node
    Dec-->>Act: tool_call: graph_search("training_for_department", {"department": "Research & Development"})
    Act->>Neo: Parameterized Cypher query
    Neo-->>Act: Synthetic ML Dataset Training nodes
    Note over Act: iteration_count = 3, log JSONL trace

    Act->>Dec: route_after_action -> decision_node
    Dec-->>Gen: No tool_calls (evidence sufficient)
    Gen-->>App: Grounded answer + Sources + Limitations
    App-->>User: Display answer, metrics, citations & caveats
```

#### Human-in-the-Loop `ask_user` Pause & Resume Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit / CLI / API
    participant Graph as LangGraph Workflow
    participant ML as ml_prediction

    User->>UI: "Is this employee likely to leave?" (empty employee_features)
    UI->>Graph: run_agent_turn(state=None)
    Graph->>ML: decision_node -> action_node -> ml_prediction()
    ML-->>Graph: error: code="missing_features", missing_fields[30]
    Graph->>Graph: decision_node calls ask_user(question, missing_fields)
    Note over Graph: action_node sets awaiting_user=True, iteration_count=2
    Graph-->>UI: route_after_action -> END (awaiting_user=True, final_answer="")
    UI-->>User: Prompt user for missing details (JSON / Key=Value / NL text)

    User->>UI: "Age 34, Sales Executive, OverTime Yes, MonthlyIncome 4200"
    UI->>Graph: run_agent_turn(state=previous_state)
    Note over Graph: Preserves iteration_count=2 & tool_results; clears awaiting_user
    Graph->>ML: decision_node -> action_node -> ml_prediction()
    ML-->>Graph: 4 extracted + 26 imputed -> prediction + top_factors
    Graph->>Graph: decision_node stops -> generation_node synthesizes answer
    Graph-->>UI: final_answer + Sources + Limitations (awaiting_user=False)
    UI-->>User: Display prediction & caveats
```

---

## 3. Neo4j HR Knowledge Graph — Schema, Nodes, Edges & Queries

The Neo4j 5 Community knowledge graph (`src/graph_db/`) stores structured HR reference knowledge: departments, job roles, company-wide benefits, training programs, handbook policies, and retention strategies.

### Neo4j Property Graph Schema & Seeded Cardinality

```mermaid
flowchart LR
    DEPT["Department (8 nodes)\nKey: name\nProps: aliases, source"]
    ROLE["JobRole (33 nodes)\nKey: name\nProps: aliases, synthetic, source"]
    BEN["Benefit (24 nodes)\nKey: benefit_id\nProps: name"]
    TRN["TrainingProgram (8 nodes)\nKey: program_id\nProps: name, level, synthetic"]
    POL["HRPolicy (36 nodes)\nKey: policy_id\nProps: title, source_file,\nsection_heading, topics, synthetic"]
    STR["RetentionStrategy (2 nodes)\nKey: strategy_id\nProps: name, description, synthetic"]

    DEPT -->|"HAS_ROLE (35 edges)"| ROLE
    DEPT -->|"OFFERS (192 edges)"| BEN
    DEPT -->|"GOVERNED_BY (8 edges)"| POL
    ROLE -->|"RECOMMENDS (35 edges)"| TRN
    BEN -->|"DEFINED_IN (24 edges)"| POL
    POL -->|"SUPPORTS (31 edges)\n{basis: 'inferred'}"| STR
    TRN -->|"SUPPORTS (5 edges)"| STR
```

> [!NOTE]
> Total seeded counts (verified in `docs/test_logs/graph_tests.md` and `data/graph/`): **111 nodes** across 6 labels and **330 relationships** across 6 relationship types (`SUPPORTS` appears in two schema patterns: `HRPolicy -> RetentionStrategy` with 31 inferred edges, and `TrainingProgram -> RetentionStrategy` with 5 fixture edges, totaling 36 `SUPPORTS` edges).

### Dual Vocabulary & Provenance Boundary Map

The graph deliberately separates **handbook organizational titles** from **IBM ML dataset vocabularies**, while keeping both connected to company-wide benefits and policies:

```mermaid
flowchart TB
    subgraph HB["Handbook Vocabulary (source: 'handbook')"]
        HBD["5 Departments:\nDesigners, Ops, Programmers,\nQA, Customer Support"]
        HBR["24 JobRoles (synthetic: false):\nL1-L5 & M1-M3 leveled titles"]
        HBT["5 TrainingPrograms (synthetic: true):\nSynthetic <Dept> Development Workshop"]
        HBD -->|"HAS_ROLE (24)"| HBR
        HBR -->|"RECOMMENDS (24)"| HBT
    end

    subgraph ML["ML Dataset Vocabulary (source: 'ml_dataset')"]
        MLD["3 Departments:\nHuman Resources,\nResearch & Development, Sales"]
        MLR["9 JobRoles (synthetic: false):\nIncludes shared 'Manager' node\nlinked to all 3 departments"]
        MLT["3 TrainingPrograms (synthetic: true):\nSynthetic ML Dataset Training - <Dept>"]
        MLD -->|"HAS_ROLE (11 pairs)"| MLR
        MLR -->|"RECOMMENDS (11)"| MLT
    end

    subgraph SHARED["Shared Policies, Benefits & Retention Layer"]
        BEN2["24 Benefits\n(company-wide; linked to all 8 depts)"]
        POL2["36 HRPolicies (synthetic: false)\nRAG-37S-001 .. RAG-37S-036"]
        STR2["2 RetentionStrategies (synthetic: true)\nCareer Growth Support, Manager Support"]

        BEN2 -->|"DEFINED_IN (24)"| POL2
        POL2 -->|"SUPPORTS (31, basis='inferred')"| STR2
    end

    HBD -->|"OFFERS (120)"| BEN2
    MLD -->|"OFFERS (72)"| BEN2
    HBD -->|"GOVERNED_BY (8 title policies)"| POL2
    HBT -->|"SUPPORTS (5)"| STR2

    PRIV["Privacy Boundary:\nNO Employee nodes, NO employee IDs,\nNO ML predictions stored in Neo4j"]
```

### Node Labels, Properties & Uniqueness Constraints (`src/graph_db/schema.py`)

`apply_schema(driver)` creates six uniqueness constraints (`CREATE CONSTRAINT <label>_<prop>_unique IF NOT EXISTS ...`):

| Node Label | Unique Key | Stored Properties & Types | Seeded Count | Provenance (`synthetic` / `source`) |
|---|---|---|---|---|
| `Department` | `name` | `name` (`str`), `aliases` (`list[str]`), `source` (`"handbook"` \| `"ml_dataset"`) | 8 (5 handbook + 3 ML) | Real handbook / CSV vocabularies |
| `JobRole` | `name` | `name` (`str`), `aliases` (`list[str]`), `synthetic` (`bool`), `source` (`"handbook"` \| `"ml_dataset"`) | 33 (24 handbook + 9 ML) | `synthetic: false` |
| `Benefit` | `benefit_id` | `benefit_id` (`str`, `"benefit:RAG-37S-###"`), `name` (`str`) | 24 | Derived from `benefits` registry rows |
| `TrainingProgram` | `program_id` | `program_id` (`str`), `name` (`str`), `level` (`str`, `"sample"`), `synthetic` (`bool`) | 8 (5 handbook + 3 ML) | `synthetic: true` (sample fixtures) |
| `HRPolicy` | `policy_id` | `policy_id` (`str`), `title` (`str`), `source_file` (`str`), `section_heading` (`str`), `topics` (`list[str]`), `synthetic` (`bool`) | 36 (`RAG-37S-001`..`036`) | `synthetic: false` (from registry) |
| `RetentionStrategy` | `strategy_id` | `strategy_id` (`str`), `name` (`str`), `description` (`str`), `synthetic` (`bool`) | 2 | `synthetic: true` (sample fixtures) |

### Relationship Types & Edge Semantics

| Pattern | Count | Edge Properties | Domain Semantics |
|---|---|---|---|
| `(Department)-[:HAS_ROLE]->(JobRole)` | 35 | *(none)* | 24 handbook dept-role links + 11 ML dataset pairs (`Manager` belongs to all 3 ML departments). |
| `(Department)-[:OFFERS]->(Benefit)` | 192 | *(none)* | Every department (8) offers every benefit (24), reflecting company-wide benefits. |
| `(Department)-[:GOVERNED_BY]->(HRPolicy)` | 8 | *(none)* | Links the 5 handbook departments to their `titles-for-*.md` career policies (`RAG-37S-029`..`036`). ML departments have no `GOVERNED_BY` edges. |
| `(JobRole)-[:RECOMMENDS]->(TrainingProgram)` | 35 | *(none)* | Every job role recommends its department's synthetic sample training program. |
| `(Benefit)-[:DEFINED_IN]->(HRPolicy)` | 24 | *(none)* | Links each `Benefit` node to its defining `HRPolicy` section (`RAG-37S-001`..`024`). |
| `(HRPolicy)-[:SUPPORTS]->(RetentionStrategy)` | 31 | `basis: "inferred"` | Connects the 31 `retention_related` policies round-robin across the 2 synthetic strategies; must be presented as inferred, not handbook fact. |
| `(TrainingProgram)-[:SUPPORTS]->(RetentionStrategy)` | 5 | *(none)* | Connects the 5 handbook synthetic workshops to the 2 synthetic retention strategies. |

### Seeding & Validation Engine (`src/graph_db/seed.py`)

Running `python -m src.graph_db.seed` (or `--reset` to delete only application-labeled nodes before reseeding) executes a strict pre-write pipeline:

1. **Registry Validation (`load_registry`):** Loads `docs/rag-policy-sections.json` and enforces that `RAG-37S-001` through `RAG-37S-036` appear exactly once with non-empty text fields and unique topic strings.
2. **ML Snapshot Validation (`_load_ml_dataset_vocabulary`):** Validates `data/graph/ml_dataset_vocabulary.json` (`schema_version == 1`, unique departments/roles, and pair coverage).
3. **Node & Alias Merging:** Combines `data/graph/departments.json`, `job_roles.json`, `training_programs.json`, `retention_strategies.json`, and `aliases.json` (plus `dataset_aliases_pending_ml_owner`, currently empty `{}`).
4. **Full Graph Validation (`_validate_seed`):** Rejects missing/extra properties, wrong types, invalid `source` values, duplicate identities, normalized alias collisions (`" ".join(name.split()).lower()`), dangling relationship endpoints, or `HRPolicy->SUPPORTS` edges lacking `basis='inferred'` with `SeedValidationError` (exit code `2`).
5. **Idempotent Write:** Applies schema constraints and runs `UNWIND` + `MERGE` batches inside a single Neo4j write transaction (`_seed_transaction`).

### Registered Cypher Query Catalog (`src/graph_db/queries.py`)

`query_hr_graph(question_type, parameters)` only executes pre-approved, parameterized Cypher queries from `QUESTION_REGISTRY`:

| Question Type | Required Param | Cypher Traversal & Returned Records |
|---|---|---|
| `training_for_department` | `department` | `(Department)-[:HAS_ROLE]->(:JobRole)-[:RECOMMENDS]->(TrainingProgram)` → `RECOMMENDS` |
| `training_for_role` | `job_role` | `(JobRole)-[:RECOMMENDS]->(TrainingProgram)` → `RECOMMENDS` |
| `benefits_for_department` | `department` | `(Department)-[:OFFERS]->(Benefit)` → `OFFERS` |
| `roles_in_department` | `department` | `(Department)-[:HAS_ROLE]->(JobRole)` → `HAS_ROLE` |
| `policies_for_strategy` | `strategy` | `(HRPolicy)-[r:SUPPORTS]->(RetentionStrategy)` (matches `name` or `strategy_id`) → `SUPPORTS` + `relationship_properties: {basis}` |
| `retention_resources_for_department` | `department` | `UNION ALL` across `OFFERS` (`Benefit`), `RECOMMENDS` (`TrainingProgram`), and `SUPPORTS` (`RetentionStrategy`) |
| `policies_for_department` | `department` | `UNION` of `(Department)-[:GOVERNED_BY]->(HRPolicy)` and company-wide `(:Benefit)-[:DEFINED_IN]->(HRPolicy)` |
| `policy_details` | `policy_id` | `UNION ALL` of `HRPolicy` (`POLICY_DETAILS`), linked `Benefit` (`DEFINED_IN`), and linked `RetentionStrategy` (`SUPPORTS` + `relationship_properties`) |

#### Normalization, Validation & Error Contract
- **Case & Alias Matching:** `department`, `job_role`, and `strategy` inputs are trimmed, whitespace-collapsed, and lowercased (`_normalize_parameter`), matching canonical names or `aliases` (`"Design"` → `"Designers"`, `"Operations"` → `"Ops"`, `"Developers"` → `"Programmers"`, `"Support"` → `"Customer Support"`, `"Developer"` → `"Programmer (L2)"`).
- **Input Guards:** `parameters` must be a `dict` containing **only** the registered `required_params`; string values must be non-empty and `<= 200` chars; `policy_id` must match `^RAG-37S-\d{3}$`.
- **Error Codes:** `invalid_question_type`, `invalid_parameters`, `graph_unavailable` (connectivity/driver errors), and `query_failed`. Valid queries with zero matches return `{"success": true, "data": {"results": [], "note": "No matching graph records were found."}, "error": null}`.

---

## 4. Cross-Store `policy_id` Bridge (ChromaDB ↔ Registry ↔ Neo4j)

The authoritative policy registry (`docs/rag-policy-sections.json`) acts as the immutable join table between unstructured ChromaDB document chunks and structured Neo4j entities. It defines 36 sections (`RAG-37S-001` through `RAG-37S-036`): **24** `benefits` sections (`001`–`024`), **12** `career_development` sections (`025`–`036`), and **31** inferred `retention_related` sections.

```mermaid
flowchart LR
    REG["docs/rag-policy-sections.json\n36 sections (RAG-37S-001 .. RAG-37S-036)\nsource_file + section_heading + topics"]

    subgraph INGEST["Ingestion Time"]
        ING["src/vector_db/ingestion.py\nMatches (source_file, normalized_heading)\nInjects policy_id, policy_title, policy_topics"]
        SEED["src/graph_db/seed.py\nCreates 36 HRPolicy + 24 Benefit nodes\nCreates DEFINED_IN, GOVERNED_BY, SUPPORTS"]
    end

    subgraph RUNTIME["Runtime Cross-Store Resolution"]
        VS["1. vector_search('sabbatical leave')\nReturns chunk with policy_id: RAG-37S-011"]
        GS["2. graph_search('policy_details',\n{'policy_id': 'RAG-37S-011'})"]
        OUT["3. Resolved Context:\nHRPolicy (source_file, section_heading)\n+ Benefit ('Sabbatical')\n+ RetentionStrategy (basis='inferred')"]
    end

    REG --> ING --> VS
    REG --> SEED --> GS
    VS -->|"extract policy_id"| GS --> OUT
```

This bridge ensures that any retrieved handbook passage can be deterministically verified against the graph for its defining benefit, governing department (for career policies), and linked retention strategies without relying on brittle text matching at query time.

---

## 5. Machine Learning Pipeline — Prediction, NL Extraction & Explanations

The ML subsystem (`src/ml/`) predicts employee attrition (`Yes` / `No`) and probability using a scikit-learn `MLPClassifier` trained in `src/ml/employee_attrition_prediction_mlp.ipynb` on the IBM HR Analytics dataset (`data/ml/WA_Fn-UseC_-HR-Employee-Attrition.csv`: 1,470 rows, 35 columns, 237 `Yes` = ~16.1%, 1,233 `No`).

### ML Training, NL Extraction & Inference Flow

```mermaid
flowchart LR
    subgraph TRAIN["Offline Training (employee_attrition_prediction_mlp.ipynb)"]
        CSV["IBM HR CSV\n1,470 rows x 35 cols\nDrop 4 constant/ID cols -> 30 features"]
        PREP["Preprocessing\n23 Numerical -> StandardScaler\n7 Categorical -> OneHotEncoder\n= 51 encoded features"]
        SMOTE["70/30 Train/Test Split (random_state=0)\n+ SMOTE on training set"]
        TUNED["Tuned MLPClassifier\nhidden=(5,), relu, adam, alpha=0.5\nadaptive LR, early_stopping=True\nRandomizedSearchCV (5-fold, 50 iter, F1)"]
        ART["Saved Artifacts\nmodels/attrition_model/mlp_model.joblib\nmodels/attrition_model/mlp_parameters.json"]
        CSV --> PREP --> SMOTE --> TUNED --> ART
    end

    subgraph RUNTIME["Runtime Inference (src/ml/)"]
        INP["User NL Text and/or\nAgentState employee_features"]
        FE["extract_features_from_text()\n(src/ml/feature_extraction.py)\nKey:Value + Regex NL parsers"]
        IMP["apply_baseline_defaults()\nImpute missing from 30 IBM medians/modes\n+ Dept <-> JobRole coherence"]
        PRED["predict_employee() & explain_employee()\n(src/ml/predictor.py)\nProbability + Top 5 perturbation factors"]
        INP --> FE --> IMP --> PRED
    end

    ART -.->|"loaded once by predictor.py"| PRED
```

### Model Performance (Test Set)

| Metric | Baseline MLP | Tuned MLP (Deployed) | Notes |
|---|---:|---:|---|
| Accuracy | 84.81% | 82.54% | Slight accuracy trade-off for minority-class recall |
| Precision (`Attrition=Yes`) | 52.38% | 46.53% | — |
| Recall (`Attrition=Yes`) | 47.14% | 67.14% | +20.0 pp gain reduces missed attrition risks |
| F1 (`Attrition=Yes`) | 49.62% | 54.97% | Optimization target in `RandomizedSearchCV` |
| ROC-AUC | 0.8071 | 0.8337 | — |
| Average Precision (PR) | 0.52 | 0.62 | — |

### Local Perturbation Sensitivity (`explain_employee`)

In `src/ml/predictor.py`, `explain_employee(employee_features, top_n=5)` computes local sensitivity without external explanation libraries:

1. Encodes the target employee into the 51-column matrix `base_X` and computes `base_prob`.
2. Creates 30 perturbed copies—one per raw feature (23 numerical + 7 categorical)—setting that feature's scaled value (or all of its one-hot columns) to `0.0` (the standardized training mean / baseline).
3. Computes `impact = round(base_prob - perturbed_prob, 4)` in a single vectorized batch call.
4. Labels direction as `"increases_risk"` (`impact > 0`), `"decreases_risk"` (`impact < 0`), or `"neutral"` (`0`), and returns the top `5` features sorted by `abs(impact)`.

### Natural-Language Extraction & Baseline Imputation (`src/ml/feature_extraction.py`)

When users describe an employee conversationally instead of uploading a 30-field JSON object:

1. **Explicit Key-Value Parsing (`_extract_explicit_key_values`):** Matches `Key: Value` or `Key=Value` for any of the 30 canonical fields, clamping numerical values to `_NUMERICAL_BOUNDS` and normalizing categorical synonyms (e.g., `"r&d"` → `"Research & Development"`, `"lab tech"` → `"Laboratory Technician"`).
2. **Natural-Language Regex Extraction (`extract_features_from_text`):** Extracts age, gender, marital status, overtime (checking negations like `"no overtime"` before positives), business travel, education field (checked before `JobRole`/`Department` to prevent `"human resources degree"` collisions), job roles (specific multi-word titles checked before generic `"manager"`), department, monthly income (`$2,450/month`), ratings (`1–4` / `1–5`), commute distance, tenure, promotions, and salary hikes.
3. **Baseline Imputation (`apply_baseline_defaults`):** When `predict_attrition(..., allow_defaults=True)` receives partial features (`len(provided) >= 1`), missing fields are filled from `DEFAULT_EMPLOYEE_BASELINE` (IBM HR medians/modes), keeping `Department` and `JobRole` mutually coherent via `_DEPARTMENT_DEFAULT_ROLE` and `_ROLE_DEFAULT_DEPARTMENT`. The response explicitly reports `provided_fields`, `imputed_fields`, and `imputed_count`.

---

## 6. RAG Document Ingestion & Retrieval Pipeline

The vector retrieval layer (`src/vector_db/`) indexes HR documents into a persistent local ChromaDB collection (`hr_documents` under `./chroma_db`) using cosine similarity (`hnsw:space: cosine`) and Chroma's local ONNX `all-MiniLM-L6-v2` embeddings (`./chroma_db/model_cache`).

### Ingestion & Retrieval Pipeline

```mermaid
flowchart LR
    DOCS["HR Corpus (data/hr_documents/)\n.md, .markdown, .txt, .pdf\n+ sources.json manifest"]
    READ["read_file()\n(src/vector_db/ingestion.py)\nPyMuPDF pages or Markdown headings"]
    CHUNK["chunk_text()\n(src/vector_db/chunking.py)\n800 chars, 120 char overlap"]
    META["Enrich Context & Metadata\nDocument + Section + Policy ID header\n+ sources.json + is_sample flag"]
    EMB["get_embedding_model()\n(src/vector_db/embeddings.py)\nONNXMiniLM_L6_V2 (all-MiniLM-L6-v2)"]
    CHROMA[("ChromaDB PersistentClient\nCollection: hr_documents\nCosine HNSW index")]
    RET["search_hr_policies(query, filters, k)\n(src/vector_db/retriever.py)\nReturns text, source, page,\npolicy_id, metadata, distance"]

    DOCS --> READ --> CHUNK --> META --> EMB --> CHROMA --> RET
```

### Chunk Metadata Schema & Error Handling

Each indexed chunk stores:

- `source` (relative POSIX path, e.g., `sample/basecamp-handbook/benefits-and-perks.md`)
- `doc_type` (`md`, `markdown`, `txt`, or `pdf`)
- `category` (parent directory name or `"general"`)
- `document_title`, `chunk_index`, and `is_sample` (`True` if any path segment is `sample`, `samples`, or `demo`)
- `section` (Markdown heading) and `page_number` (PDF page, 1-indexed)
- `policy_id`, `policy_title`, `policy_topics` (attached whenever `(source_file, normalized_heading)` matches `docs/rag-policy-sections.json`)
- Manifest fields from `data/hr_documents/sources.json`: `corpus`, `accessed_on`, `license_status`, and computed `source_url`

Ingestion is idempotent per file (`collection.delete(where={"source": source})` before `collection.upsert(...)`). `search_hr_policies()` returns structured errors for `empty_query`, `invalid_k` (`k < 1`), and `retrieval_failed`.

---

## 7. Application Interfaces & HTTP API Reference

All conversational interfaces share `src/app/chat_service.py` (`run_agent_turn`, `extract_sources`, `extract_limitations`, `extract_ask_user_prompt`, `build_fallback_answer`) so citations, caveats, and `ask_user` follow-ups remain identical across surfaces.

### Surface Comparison

| Interface | Entry Point | Port / Mode | Primary Capabilities |
|---|---|---|---|
| **Streamlit Web UI** | `src/app/streamlit_app.py` | HTTP `:8501` | Synthetic employee presets (Empty, High-Risk, Low-Risk), quick feature controls, JSON uploader/editor, per-turn latency/tool/step metrics, ML probability & top-5 sensitivity table, expandable Sources & Limitations, `ask_user` resume form, and per-turn **Human Review** status (`Pending Review`, `Reviewed`, `Needs Correction / Flagged`) + notes. |
| **Interactive CLI** | `src/app/cli.py` | Terminal REPL | Optional `--employee-json <path>`, multi-turn conversation loop, `ask_user` follow-up prompt accepting JSON, comma-separated `Key=Value` pairs, plain English text, or `cancel`. |
| **Unified Agent + RAG API** | `src/app/api.py` | HTTP `:8000` | `GET /health`, `POST /search`, `POST /chat` with in-memory session cache (`_MAX_SESSIONS = 200`). |
| **Standalone ML API** | `src/ml/attrition-api/app.py` | HTTP `:8001` | `GET /health`, `POST /predict`, `POST /predict/explain`, `POST /predict/batch` using a strict 30-field Pydantic `Employee` schema (`extra="forbid"`). |
| **Manual Graph CLI** | `src/graph_db/cli.py` | Terminal CLI | `--list` to inspect `QUESTION_REGISTRY`; `<question_type> --param key=value` for formatted JSON Cypher output. |

### Unified Agent + RAG API (`src/app/api.py`, Port `8000`)

- `GET /health` → `{"status": "ok"}`
- `POST /search` — Body: `{"query": str, "k": 4 (1..20), "filters": dict | null}` → Returns ChromaDB matches or HTTP `400`/`503`.
- `POST /chat` — Body: `{"question": str, "employee_features": dict | null, "session_id": str | null}`
  - Returns `ChatResponse`: `session_id`, `answer`, `awaiting_user`, `follow_up`, `sources`, `limitations`, `tool_results`, `iteration_count`.

### Standalone ML API (`src/ml/attrition-api/app.py`, Port `8001`)

- `GET /health` → `{"status": "ok"}`
- `POST /predict` — Requires all 30 validated `Employee` fields → Returns `{"attrition": "Yes" | "No", "probability": float}`.
- `POST /predict/explain` — Same input → Returns `attrition`, `probability`, `top_factors` (top 5 `FeatureFactor` items), `explanation_method: "perturbation_sensitivity"`, and `disclaimer`.
- `POST /predict/batch` — Accepts `List[Employee]` → Returns `List[Prediction]`.

---

## 8. Configuration, Observability & PII-Conscious Logging

### Environment Configuration (`.env` / `src/utils/config.py`)

| Variable | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | Agent LLM provider (`"google"` only) | `google` |
| `LLM_MODEL` | Gemini model identifier | `gemini-3.6-flash` |
| `GOOGLE_API_KEY` | Google Gemini API key (or `GEMINI_API_KEY` in `llm.py`) | `""` |
| `LLM_BASE_URL` | Optional provider base URL | `""` |
| `NEO4J_URI` | Neo4j Bolt connection URI | `bolt://localhost:7687` |
| `NEO4J_USERNAME` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password (min 8 chars for Docker image) | `""` |
| `NEO4J_DATABASE` | Target Neo4j database | `neo4j` |
| `CHROMA_PERSIST_DIRECTORY` | ChromaDB persistence directory | `./chroma_db` |
| `CHROMA_COLLECTION_NAME` | ChromaDB collection name | `hr_documents` |
| `CHROMA_MODEL_CACHE_DIRECTORY` | ONNX MiniLM model cache path | `./chroma_db/model_cache` |
| `MAX_AGENT_ITERATIONS` | Max `action_node` iterations per turn | `5` |
| `LOG_LEVEL` | Python logging level | `INFO` |
| `MODEL_PATH` | Optional override for `mlp_model.joblib` (`src/ml/predictor.py`) | `models/attrition_model/mlp_model.joblib` |

### Two-Layer PII-Conscious Logging (`src/utils/logger.py`)

1. **Structured Console Events (`log_agent_event`):** Filters kwargs strictly against `_ALLOWED_EVENT_FIELDS = {"awaiting_user", "error_code", "fallback", "iteration_count", "node", "provider", "success", "tool"}`—preventing user prompts or raw employee data from reaching application logs.
2. **JSONL Iteration Trace (`log_iteration_trace` → `logs/agent_iterations.log`):** Records `timestamp`, `iteration`, `selected_action`, `tool_input`, and `tool_output` for every `action_node` execution:
   - For `ml_prediction`, raw employee attribute values are **stripped**; only `{"feature_count": int, "provided_keys": [...]}` is persisted.
   - RAG document snippets are truncated to `200` characters, and graph result previews are capped at `5` rows.

---

## 9. Operations, Repository Map & Testing

### Repository Map

```text
.
├── data/
│   ├── graph/                     # departments.json, job_roles.json, aliases.json,
│   │                              # training_programs.json, retention_strategies.json,
│   │                              # relationships.json, ml_dataset_vocabulary.json
│   ├── hr_documents/              # Sample Basecamp handbook corpus + sources.json
│   └── ml/                        # WA_Fn-UseC_-HR-Employee-Attrition.csv
├── docs/
│   ├── PROJECT_DOCUMENTATION.md   # This complete technical documentation
│   ├── architecture.md            # High-level architecture overview
│   ├── graph_contract.md          # Cross-owner graph/ML/agent integration contract
│   ├── graph_db.md                # Neo4j setup, schema & query guide
│   ├── rag.md                     # RAG quick guide
│   ├── rag-policy-sections.json   # Authoritative 36-section policy registry
│   └── test_logs/                 # Pytest & live trace reports (full_test_report.md, graph_tests.md)
├── logs/                          # Runtime logs (agent_iterations.log, graph_tests.log)
├── models/attrition_model/        # mlp_model.joblib & mlp_parameters.json
├── src/
│   ├── agent/                     # state.py, graph.py, nodes.py, routing.py, tools.py, llm.py
│   ├── app/                       # chat_service.py, api.py, cli.py, streamlit_app.py
│   ├── graph_db/                  # connection.py, schema.py, seed.py, queries.py, cli.py
│   ├── ml/                        # notebook, predictor.py, predict.py, feature_extraction.py, attrition-api/
│   ├── utils/                     # config.py, logger.py
│   └── vector_db/                 # chunking.py, embeddings.py, ingestion.py, retriever.py
├── tests/                         # 18 test files across unit, integration, API, CLI, and smoke tests
├── docker-compose.yml             # Neo4j 5 Community service
├── pytest.ini                     # Pytest configuration (testpaths = tests)
├── requirements.txt               # Python dependencies
└── run.ps1                        # Windows one-command launcher
```

### Quick Launch & Setup Commands

```powershell
# Windows one-command launcher (starts Neo4j if Docker is running, indexes ChromaDB if missing)
.\run.ps1                 # Launch Streamlit UI (port 8501)
.\run.ps1 -Mode cli       # Launch interactive terminal CLI
.\run.ps1 -Mode api       # Launch unified FastAPI server (port 8000)
.\run.ps1 -Mode ml-api    # Launch standalone ML FastAPI server (port 8001)
.\run.ps1 -Reindex -Seed  # Re-index ChromaDB and re-seed Neo4j before launch
```

Manual setup & data commands:

```bash
docker compose up -d
python -m src.graph_db.seed
python -m src.vector_db.ingestion --input-dir data/hr_documents
python -m src.graph_db.cli --list
python -m src.graph_db.cli policy_details --param policy_id=RAG-37S-001
```

### Automated Test Suite

Configured in `pytest.ini` (`testpaths = tests`) and verified in `docs/test_logs/full_test_report.md` (**121 passed** across 18 test modules when Neo4j, ChromaDB, and `GOOGLE_API_KEY` are configured; external integration checks skip cleanly when unavailable):

| Module Group | Test Files | Coverage Scope |
|---|---|---|
| **Graph DB** | `tests/graph/test_cli.py`, `test_queries_unit.py`, `test_queries_integration.py` | Registry validation, parameter/error handling, idempotent seeding, aliases, all 8 Cypher queries, CLI |
| **LangGraph Agent** | `tests/test_agent_graph.py`, `test_agent_decision.py`, `test_agent_action.py`, `test_agent_generation.py`, `test_agent_behavior.py`, `test_agent_tools.py`, `test_llm_smoke.py` | Graph compilation, state reducers, routing, single-action guard, `ask_user` pause/resume, 5-iteration cap, 429 fallback, live Gemini smoke test |
| **ML Pipeline** | `tests/test_ml_predictor.py`, `test_feature_extraction.py` | Canonical bundle loading, `/predict` & `/predict/explain` & `/predict/batch`, NL feature extraction, baseline imputation |
| **RAG Pipeline** | `tests/test_rag.py` | Chunking, Markdown sectioning, ChromaDB ingestion, `policy_id` metadata attachment |
| **App, API & Utils** | `tests/test_api.py`, `test_app_cli.py`, `test_chat_service.py`, `test_logger.py`, `tests/test_scaffold.py` | `/health`, `/search`, `/chat` multi-turn sessions, CLI follow-up/EOF/JSON errors, source/limitation extraction, JSONL trace logging |

Run tests with:

```bash
python -m pytest -v
python -m pytest --cov=src --cov-report=term-missing
```

---

## 10. Data Boundaries, Limitations & Responsible AI Governance

| Data Asset | Source | Real vs. Synthetic | Grounding & Disclosure Rule |
|---|---|---|---|
| IBM HR Attrition CSV | `data/ml/WA_Fn-UseC_-HR-Employee-Attrition.csv` | Public benchmark dataset (not real employer workforce) | Disclose statistical risk signal only; never claim causality. |
| Partial NL Features | Runtime imputation (`feature_extraction.py`) | Dataset medians/modes | Disclose `imputed_count` of 30 features filled with IBM HR defaults. |
| HR Handbook Corpus | `data/hr_documents/sample/basecamp-handbook/` | Sample 37signals/Basecamp data | Present strictly as sample handbook passages, not employer policy. |
| Policy Registry & `HRPolicy` / `Benefit` | `docs/rag-policy-sections.json` | Derived from sample handbook (`synthetic: false`) | Cite `policy_id`, `title`, `source_file`, and `section_heading`; benefits are company-wide. |
| `TrainingProgram` & `RetentionStrategy` | `data/graph/*.json` & `seed.py` | **Synthetic** (`synthetic: true`) | Always label training programs and retention strategies as synthetic sample fixtures. |
| `HRPolicy-[:SUPPORTS]->RetentionStrategy` | `seed.py` (`retention_related` tag) | **Inferred** (`basis: "inferred"`) | Present as modeled/inferred associations, never as explicit handbook rules. |
| Organizational Vocabularies | Handbook vs. `ml_dataset_vocabulary.json` | Separate vocabularies (`source`) | Never cross-map handbook and ML dataset departments without an approved alias map. |

### Responsible Use Principles

1. **Human-in-the-Loop Governance:** Use attrition scores solely to prioritize supportive check-ins and human review—supported natively by the Streamlit **Human Review** panel.
2. **No Automated Employment Decisions:** Never use model predictions or sensitivity factors to rank, penalize, demote, or terminate employees.
3. **Strict Evidence Grounding:** Always cite returned RAG `policy_id`/sources and Graph `HRPolicy` fields, and explicitly state unresolved errors or empty matches rather than guessing.
4. **Artifact Security:** Only load trusted `.joblib` model files, as `joblib` deserialization can execute arbitrary code.
