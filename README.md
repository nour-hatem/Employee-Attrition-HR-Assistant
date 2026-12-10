# GymTech — AI-Powered HR Assistant

GymTech is a human-centered HR decision-support prototype that combines employee attrition prediction, semantic search over HR documents, and structured HR knowledge queries. A Gemini chat model selects actions through a LangGraph workflow; application-side tools run the local model, query ChromaDB, or execute registered Cypher templates against Neo4j.

The project is intended for developers and technical evaluators exploring an AI assistant workflow. Its attrition output is a statistical signal for human review, not an employment decision. The included handbook is Basecamp/37signals sample material, and graph training and retention fixtures are synthetic.

## Contents

- [Capabilities and boundaries](#capabilities-and-boundaries)
- [Architecture](#architecture)
- [Document retrieval with ChromaDB](#document-retrieval-with-chromadb)
- [Neo4j knowledge graph](#neo4j-knowledge-graph)
- [ChromaDB and Neo4j comparison](#chromadb-and-neo4j-comparison)
- [Attrition prediction](#attrition-prediction)
- [LLM configuration](#llm-configuration)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Installation and setup](#installation-and-setup)
- [Environment variables](#environment-variables)
- [Application request flow](#application-request-flow)
- [Human-in-the-loop behavior](#human-in-the-loop-behavior)
- [Testing](#testing)
- [Limitations and future improvements](#limitations-and-future-improvements)
- [Current audit reports](#current-audit-reports)
- [Related documentation](#related-documentation)

> **Current audit status:** the assistant components have useful tested paths, but the official NLU course brief requires LoRA fine-tuning of the selected base LLM. This repository contains no LoRA implementation or run. The Cover Sheet compliance audit therefore concludes **not ready for final submission**. See [the evidence-based audit summary](docs/current_audit_summary.md).

## Capabilities and boundaries

- Conversational HR support through a command-line interface and a FastAPI browser chat.
- Attrition prediction using a serialized scikit-learn MLP model and employee feature records.
- Retrieval-augmented answers over Markdown, text, and PDF documents indexed in ChromaDB.
- Structured HR lookups over departments, job roles, benefits, policies, training programs, and retention strategies in Neo4j.
- Tool selection and multi-step execution orchestrated by LangGraph. The workflow can ask the user to provide missing employee fields or clarify a lookup.
- Answers are prompted to cite retrieved document and graph records and disclose missing or sample data where applicable. Actual citation detail depends on the returned tool data.

The LLM chooses a tool and supplies its arguments. Backend Python code validates and executes that tool. The LLM does not connect directly to ChromaDB, Neo4j, or the model. GymTech does not autonomously change HR records or take employment actions.

## Architecture

The application has three separate data and compute paths:

1. **Agent workflow:** `src/agent/` maintains LangGraph state and runs decision, action, and answer-generation nodes.
2. **Document retrieval:** `src/vector_db/` ingests documents into a local ChromaDB collection and retrieves relevant passages.
3. **Structured knowledge and prediction:** `src/graph_db/` queries the Neo4j HR graph; `src/ml/` validates employee features and runs the local model.

### LangGraph workflow

```mermaid
flowchart TD
    S([START]) --> D[decision_node]
    D --> R{route_after_decision}
    R -->|Latest AI message has tool_calls| A[action_node]
    R -->|No tool_calls| G[generation_node]
    A --> AR{route_after_action}
    AR -->|Maximum iterations reached| G
    AR -->|awaiting_user is true| E([END — wait for user])
    AR -->|Otherwise| D
    G --> F([END — response ready])
```

`decision_node` calls the configured Gemini model with the registered tool definitions. `route_after_decision` checks whether the latest AI message contains tool calls. If it does, the workflow goes to `action_node`; otherwise it goes directly to `generation_node`.

`action_node` executes only the first tool call in that model response. If Gemini returned additional calls in the same response, the backend records them as skipped. The workflow can return to `decision_node` and execute another tool in a later iteration. Tool output is appended to state and supplied to later model steps. Tool activity is also appended to `logs/agent_iterations.jsonl`.

`route_after_action` checks the action count and `awaiting_user`. The limit is **5 actions**, defined by the constant in `src/agent/state.py`. At the limit, the graph proceeds to answer generation; if awaiting a user reply, it ends the current invocation; otherwise it loops to the decision node. Although `MAX_AGENT_ITERATIONS` appears in configuration code, the workflow currently uses the hard-coded state constant.

`generation_node` asks Gemini to formulate an answer from tool-result JSON. It is instructed to avoid inventing facts, explain failures and empty results, and cite source metadata. This grounding depends on what the tools return; it is not an independent verification layer.

The four registered tools are:

| Tool | Backend behavior |
|---|---|
| `ml_prediction` | Passes employee features from graph state to the local prediction wrapper. The tool itself takes no employee arguments from Gemini. |
| `vector_search` | Calls ChromaDB retrieval with a text query and optional top-K value (default 3 for the agent tool). |
| `graph_search` | Validates a registered question type and its parameters, then executes its predefined Cypher template. |
| `ask_user` | Returns a clarification prompt and optional missing field names; it performs no external action. |

## Document retrieval with ChromaDB

ChromaDB stores text chunks and metadata with embeddings for semantic retrieval. The implementation uses Chroma’s `DefaultEmbeddingFunction`, backed by the ONNX `all-MiniLM-L6-v2` embedding model. The vectors are 384-dimensional. Embedding is local after model files are downloaded and cached. The collection is created with HNSW cosine distance.

The ingestion defaults in `src/vector_db/ingestion.py` are 800 characters per chunk and 120 characters of overlap. Markdown is separated by headings; text and Markdown are read as text, while PDF pages are extracted with PyMuPDF. Each chunk receives source, file type, category, title, sample flag, chunk index, and, where present, section and page metadata. Documents, embeddings, and metadata are persisted in the configured ChromaDB directory. Re-ingestion replaces chunks for each source file.

Retrieval embeds the question with the same collection embedding function, performs vector similarity search, and returns passages with metadata and distances. The Python retriever defaults to `k=4`; the agent tool defaults to `k=3`, while the standalone `/search` API defaults to `k=4` and accepts values up to 20. Search compares vector directions, not raw text strings. Cosine similarity is higher for more directionally similar vectors; Chroma’s cosine distance is typically `1 - cosine_similarity`, so lower distance means a closer match.

```mermaid
flowchart TD
    A[HR Documents] --> B[Chunking]
    B --> C[Embedding Model — all-MiniLM-L6-v2]
    C --> D[Document Vectors]
    D --> E[(ChromaDB)]
    U[User Question] --> Q[Same Embedding Model]
    Q --> V[Query Vector]
    V --> S[Cosine Similarity Search]
    E --> S
    S --> K[Top-K Chunks]
    K --> RC[Retrieved Context]
    RC --> L[Gemini generation step]
    L --> F[Final Answer]
```

## Neo4j knowledge graph

Neo4j stores a structured representation of HR entities and relationships. LangGraph is the agent workflow orchestrator; Neo4j is the graph database. The graph has six node labels:

| Label | Properties |
|---|---|
| `Department` | `name`, `aliases`, `source` (`handbook` or `ml_dataset`) |
| `JobRole` | `name`, `aliases`, `synthetic`, `source` |
| `Benefit` | `benefit_id`, `name` |
| `TrainingProgram` | `program_id`, `name`, `level`, `synthetic` |
| `HRPolicy` | `policy_id`, `title`, `source_file`, `section_heading`, `topics`, `synthetic` |
| `RetentionStrategy` | `strategy_id`, `name`, `description`, `synthetic` |

The schema defines six relationship types across seven source/target definitions. `SUPPORTS` is used for both policy-to-strategy and training-to-strategy edges.

| Source — relationship → target | Relationship properties |
|---|---|
| `Department — HAS_ROLE → JobRole` | none |
| `Department — OFFERS → Benefit` | none |
| `Department — GOVERNED_BY → HRPolicy` | none |
| `JobRole — RECOMMENDS → TrainingProgram` | none |
| `HRPolicy — SUPPORTS → RetentionStrategy` | `basis` (seeded as `inferred`) |
| `TrainingProgram — SUPPORTS → RetentionStrategy` | none |
| `Benefit — DEFINED_IN → HRPolicy` | none |

Uniqueness constraints apply to `Department.name`, `JobRole.name`, `Benefit.benefit_id`, `TrainingProgram.program_id`, `HRPolicy.policy_id`, and `RetentionStrategy.strategy_id`.

The seed process validates its input before writing, derives policy and benefit nodes from [`docs/rag-policy-sections.json`](docs/rag-policy-sections.json), adds source-tagged department and role vocabulary from the checked-in dataset snapshot, applies constraints, and merges nodes and relationships idempotently. Use `python -m src.graph_db.seed`; optional `--reset` deletes nodes with this application’s six labels before reseeding. `data/graph/aliases.json` provides natural aliases. Department and role parameters are whitespace-normalized and matched case-insensitively against canonical names and aliases. Graph results have `entity`, `relationship`, and `properties`, with `relationship_properties` for edges that carry them.

`src/graph_db/queries.py` registers eight parameterized Cypher templates in `QUESTION_REGISTRY`:

| Query type | Required parameter | Behavior |
|---|---|---|
| `training_for_department` | `department` | Returns training programs reached through department roles. |
| `training_for_role` | `job_role` | Returns programs recommended for that role. |
| `benefits_for_department` | `department` | Returns benefits connected to a department; the seed models them as company-wide. |
| `roles_in_department` | `department` | Returns roles connected to a department. |
| `policies_for_strategy` | `strategy` | Returns policies connected by inferred `SUPPORTS` edges to a strategy. |
| `retention_resources_for_department` | `department` | Aggregates benefits, training programs, and connected strategies. |
| `policies_for_department` | `department` | Returns department governance policies and company-wide benefit policies. |
| `policy_details` | `policy_id` | Resolves a policy and its linked benefits and strategies. |

The LLM selects a query type and proposes parameters. The backend rejects unknown query types, extra keys, missing/invalid strings, parameters over 200 characters, and policy IDs outside `RAG-37S-###`; it then executes only the matching predefined template with bound parameters. The current implementation does not generate arbitrary Cypher from natural language.

## ChromaDB and Neo4j comparison

| Aspect | ChromaDB | Neo4j |
|---|---|---|
| Main purpose | Semantic retrieval | Relationship-based knowledge retrieval |
| Data representation | Text chunks, embeddings, metadata | Nodes and relationships |
| Query mechanism | Vector similarity search | Registered Cypher queries |
| Main use case | Find relevant HR document passages | Explore HR entities and relationships |
| Retrieved information | Matching text chunks and source metadata | Connected entities and graph records |

These stores do not contain identical data structures. A policy can appear as text chunks in ChromaDB and as an `HRPolicy` node with properties and relationships in Neo4j. A shared `policy_id` such as `RAG-37S-001` connects the two when present. In this workspace, the ignored local Chroma index has IDs on 122 of 186 records, representing 35 of the 36 registry IDs; those records' source, section, and title metadata match the registry. However, the checked-in ingestion code does not read the policy registry or add those fields. Re-running ingestion from the checked-in code will remove the IDs, and a fresh clone does not include the ignored `chroma_db/` directory. This bridge is therefore present in the local persisted data but is not reproducible from the current source.

```mermaid
flowchart TD
    DOC[HR Policy Documents]
    DOC --> CH[Document Chunking]
    CH --> CDB[(ChromaDB)]
    CDB --> CV[Text Chunks + Embeddings + Metadata]
    DOC --> KG[Knowledge Graph Modeling]
    KG --> NDB[(Neo4j)]
    NDB --> NV[HRPolicy Nodes + Relationships]
    CV -. Shared policy_id when supplied .-> NV
```

The shared ID identifies corresponding policy information; it does not make the stores contain the same content.

## Attrition prediction

The bundled model is a scikit-learn `MLPClassifier` with a 51-feature input, one hidden layer of 5 ReLU units, and a logistic output for the `No`/`Yes` classes. The serialized bundle includes the model, scaler, categorical encoder, label encoder, and ordered feature names. The model was trained from the IBM HR Analytics attrition data in `data/ml/`; the training workflow is documented in the notebook under `src/ml/`. It is a conventional classifier, not a pretrained LLM and not a LoRA fine-tuned model.

The 30 input fields comprise 23 numeric fields (including age, income, satisfaction ratings, tenure, and work history) and 7 categorical fields (`BusinessTravel`, `Department`, `EducationField`, `Gender`, `JobRole`, `MaritalStatus`, and `OverTime`). `src/ml/feature_extraction.py` accepts known JSON keys or extracts a supported subset of explicitly stated values from text. Missing or invalid numeric features produce structured errors. It does not infer absent values.

Prediction lifecycle:

1. Employee attributes enter application state from `--employee-json`, browser chat request features, or supported values extracted from a user message.
2. Gemini selects `ml_prediction` for an attrition-risk request. The backend supplies state-held features to `predict_attrition`; Gemini does not provide model inputs.
3. The wrapper checks for all required features and finite numeric values.
4. `predictor.py` scales numeric columns, one-hot encodes categorical columns, orders the combined 51-column matrix, and calls the saved model.
5. The tool returns `{ "success": true, "data": { "attrition": "Yes|No", "probability": 0.0 }, "error": null }`, with probability rounded to four decimals.

The bundled predictor returns a class and probability only. It does not return feature attributions or causal explanations. The optional standalone FastAPI service in `src/ml/attrition-api/app.py` exposes `/health`, `/predict`, and `/predict/batch`; the conversational agent invokes the local Python predictor directly and does not call that HTTP service.

The notebook contains a **baseline MLP versus hyperparameter-tuned MLP** comparison on a 70/30 split (441 test rows), not a base-LLM versus LoRA comparison. Its saved outputs report: accuracy 84.81% vs. 82.54%; attrition-class precision 52.38% vs. 46.53%; recall 47.14% vs. 67.14%; F1 49.62% vs. 54.97%; ROC AUC 0.8071 vs. 0.8337; and average precision 0.5150 vs. 0.6232. The notebook includes confusion-matrix, ROC, and precision-recall plots. These are notebook outputs, not a rerun in this audit environment. The notebook also fits its one-hot encoder before the train/test split and applies SMOTE before cross-validation, which can leak validation-fold information. Its dataset path and several training/plotting dependencies are not configured for a clean repository-root run.

## LLM configuration

`src/agent/llm.py` constructs `ChatGoogleGenerativeAI` and binds the tool list in the decision step. It reads `LLM_MODEL` and uses `gemini-3.6-flash` when that variable is unset; it reads credentials from `GOOGLE_API_KEY` or, as an alternative, `GEMINI_API_KEY`. It sets a 60-second timeout and two retries. `src/utils/config.py` loads `.env` and defines database, logging, and Chroma paths. `LLM_PROVIDER` is present in `.env.example` but is not used to select a provider. No functional `LLM_BASE_URL` configuration was found.

The checked-in `.env.example` sets `LLM_MODEL=gemini-3.5-flash-lite`, which overrides the code fallback when copied unchanged. Edit it to the model you intend to use. Never put a real key in source control.

## Technology stack

| Category | Technology | Purpose |
|---|---|---|
| Language | Python | Agent, APIs, data processing, and ML inference |
| LLM | Google Gemini through `ChatGoogleGenerativeAI` | Tool selection and response generation |
| Agent orchestration | LangGraph; LangChain tool/message interfaces | Stateful nodes, routing, tool contracts, and message handling |
| Vector database | ChromaDB | Persistent vector index and nearest-neighbor retrieval |
| Embeddings | `all-MiniLM-L6-v2` via Chroma ONNX | Local document and query embeddings |
| Graph database | Neo4j Community 5 | Structured HR entities and relationships |
| Machine learning | scikit-learn MLP, pandas, joblib | Feature preprocessing and attrition inference |
| API framework | FastAPI, Uvicorn, Pydantic | Browser chat/search API and standalone prediction API |
| User interface | Static HTML/CSS/JavaScript; optional Streamlit entry point | Browser chat interface and optional UI scaffold |
| Containers | Docker Compose | Local Neo4j service |
| Testing | pytest, pytest-cov | Unit, integration, and component tests |

## Repository structure

```text
.
├── data/
│   ├── graph/                 # Graph entities, aliases, relationship fixtures, dataset vocabulary
│   ├── hr_documents/          # Sample handbook and document ingestion input
│   └── ml/                    # Employee attrition CSV
├── docs/                      # Architecture, graph/RAG guides, policy registry, scenarios
├── examples/                  # Example employee feature records
├── logs/                      # Agent action log and checked-in test evidence
├── models/attrition_model/    # Serialized model bundle and model parameters
├── src/
│   ├── agent/                 # LangGraph state, nodes, routing, tools, Gemini setup
│   ├── app/                   # CLI, FastAPI routes, and static browser client
│   ├── graph_db/              # Neo4j connection, schema, seed process, query registry
│   ├── ml/                    # Feature parsing, predictor, training notebook, optional API
│   ├── utils/                 # Environment configuration and logging
│   └── vector_db/             # Chunking, embeddings, ingestion, retrieval
├── tests/                     # Agent, app, graph, LLM, ML, and RAG tests
├── docker-compose.yml         # Neo4j Community service
├── requirements.txt           # Main Python dependencies
└── pytest.ini                 # pytest defaults
```

Useful files include `src/agent/graph.py` (workflow assembly), `src/agent/nodes.py` (decision/action/generation behavior), `src/graph_db/schema.py` (graph labels and relationships), `src/graph_db/queries.py` (registered Cypher templates), `src/ml/predictor.py` (model preprocessing and inference), and `src/vector_db/ingestion.py` (document indexing).

## Installation and setup

### Prerequisites

- Python compatible with the pinned `langgraph` and `langchain-core` dependencies (use Python 3.11 or 3.12 for a practical setup).
- Docker Engine with the Docker Compose plugin for Neo4j.
- A Google Gemini API key for live agent decisions and answer generation.
- Network access on first embedding-model use so Chroma can download the ONNX model files.

### Install dependencies and configure

Clone the repository, then from its root:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and create a local environment file from the checked-in template:

```bash
python -m pip install -r requirements.txt
cp .env.example .env
```

On Windows, copy the template with `Copy-Item .env.example .env`. Edit `.env` and set `GOOGLE_API_KEY` (or set `GEMINI_API_KEY` in your shell). Change `NEO4J_PASSWORD` from the template value before starting Neo4j. The graph service requires a password; its Compose configuration uses `NEO4J_USERNAME` (default `neo4j`) and `NEO4J_PASSWORD`.

### Start and prepare data services

Start Neo4j, then seed the graph and build the local vector index:

```bash
docker compose up -d
docker compose ps
python -m src.graph_db.seed
python -m src.vector_db.ingestion --input-dir data/hr_documents
```

The graph connection defaults to `bolt://localhost:7687`, username `neo4j`, database `neo4j`. The browser console is available at port `7474`. The seed process loads the graph policy registry and checked-in JSON fixtures. Vector ingestion reads the sample handbook and any supported `.md`, `.markdown`, `.txt`, and `.pdf` files in the input tree. Both Neo4j and the indexed Chroma collection should be prepared before asking questions that use those sources. The model bundle is already present at `models/attrition_model/mlp_model.joblib`; no separate training step is required for inference.

### Run the application

Run the interactive CLI:

```bash
python -m src.app.cli
```

To start with the example employee feature record:

```bash
python -m src.app.cli --employee-json examples/employee.json
```

Run the browser application/API:

```bash
python -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000 --reload
```

Open <http://127.0.0.1:8000/> for the chat UI, or <http://127.0.0.1:8000/docs> for API documentation. The main API also exposes `POST /chat`, `POST /chat/reset`, `POST /search`, and `GET /health`.

The optional standalone ML API uses the same root environment and model bundle:

```bash
python -m uvicorn app:app --app-dir src/ml/attrition-api --host 127.0.0.1 --port 8000 --reload
```

It serves `/health`, `/predict`, and `/predict/batch`; it is independent of the agent tool path. The bundled client is hard-coded to port 8000. The main app also defaults to port 8000, so run only one of these services on that port at a time; move the main app to another port if both must run concurrently. The ML API has a separate dependency list in `src/ml/attrition-api/requirements.txt` if installing it outside the main environment.

### Run tests

```bash
python -m pytest -q
```

**Use a disposable Neo4j database for the full suite:** graph integration fixtures seed and reset application graph data. The graph integration tests need reachable Neo4j and may skip otherwise. The LLM smoke test may skip when Gemini credentials or service access are unavailable. See [Testing](#testing) for checked-in coverage areas and the latest run recorded in the current audit report.

## Environment variables

There is a checked-in `.env.example`; no real credentials are included in this README. Defaults below come from application configuration and Compose. A value set in `.env` can override the code default.

| Variable | Purpose | Default | Required? | Used by |
|---|---|---|---|---|
| `GOOGLE_API_KEY` | Gemini authentication | None | Yes for live agent use, unless `GEMINI_API_KEY` is set | `src/agent/llm.py` |
| `GEMINI_API_KEY` | Alternate Gemini key name | None | Alternative to `GOOGLE_API_KEY` | `src/agent/llm.py` |
| `LLM_MODEL` | Gemini model identifier | `gemini-3.6-flash` in code; `.env.example` sets `gemini-3.5-flash-lite` | No | `src/agent/llm.py` |
| `LLM_PROVIDER` | Template metadata; not used by current runtime | Not applied | No | `.env.example` only |
| `NEO4J_URI` | Bolt connection URI | `bolt://localhost:7687` | Needed for graph operations if non-default | `src/graph_db/connection.py` |
| `NEO4J_USERNAME` | Neo4j username | `neo4j` | Needed by Neo4j | Graph connection and Compose interpolation |
| `NEO4J_PASSWORD` | Neo4j password | Empty in Python config; Compose requires a value | Yes to start configured Compose service | Neo4j driver and Compose |
| `NEO4J_DATABASE` | Neo4j database name | `neo4j` | No | Graph sessions and seed process |
| `CHROMA_PERSIST_DIRECTORY` | Persistent Chroma collection location | `./chroma_db` | No | Ingestion and retrieval |
| `CHROMA_COLLECTION_NAME` | Chroma collection name | `hr_documents` | No | Ingestion and retrieval |
| `CHROMA_MODEL_CACHE_DIRECTORY` | Local ONNX embedding model cache | `./chroma_db/model_cache` | No | Chroma embedding setup |
| `LOG_LEVEL` | Logger configuration value | `INFO` | No | `src/utils/config.py`; current logger setup uses `INFO` directly |
| `MAX_AGENT_ITERATIONS` | Configuration value for an intended agent limit | `5` | No | Defined in `src/utils/config.py`; current workflow instead uses `MAX_ITERATIONS = 5` in `src/agent/state.py` |
| `MODEL_PATH` | Override serialized model bundle path | Repository `models/attrition_model/mlp_model.joblib` | No when bundled model is present | `src/ml/predictor.py` |

`LLM_BASE_URL` is not used by the current implementation. `run.ps1` is not present in the repository.

## Application request flow

For an illustrative question such as “Which retention policies apply to employees in the Sales department?”:

1. The CLI or browser chat sends the user message to the agent and initializes LangGraph state.
2. The decision step sends the message and prior state to Gemini with the available tool schemas.
3. Gemini may choose `graph_search` (for example, `policies_for_department` with `department="Sales"`), `vector_search` for handbook wording, or a sequence using both. Tool selection depends on the request and model response; every tool is not called automatically.
4. The action node executes the first proposed tool call using the corresponding Python backend. Graph parameters are validated and passed to a registered parameterized query; vector search embeds and searches the query in ChromaDB.
5. The agent may use results to select another tool on a later iteration, subject to the five-action limit.
6. If the model stops or reaches the limit, Gemini receives the collected results for response generation.
7. The CLI or browser UI displays the response and available evidence. Graph policy results contain policy IDs and source section metadata; retrieved document passages include source and metadata. Chroma document metadata does not currently carry `policy_id` by default, so automatic graph resolution from a passage is not guaranteed.

This flow is illustrative. The agent can choose a different tool path or return a response without a tool call.

## Human-in-the-loop behavior

The `ask_user` tool returns a question and optional `missing_fields`. For attrition inference, the agent first runs `ml_prediction`; a `missing_features` result can lead Gemini to request the missing employee fields. The graph returns from that tool with `awaiting_user=True`, and the conditional route ends the current graph invocation so the application can present the prompt. The graph does not remain active while waiting.

The CLI prints the prompt and accepts a JSON or supported text reply at `JSON>`, merges parsed fields into employee state, and invokes the graph again. Browser chat retains conversation state in process memory and accepts a follow-up message or supplied `features` in a subsequent `/chat` request. Conversations expire after one hour of inactivity. For a non-employee lookup, the agent may also ask for clarification when it cannot proceed with available information.

## Testing

Tests are organized under `tests/agent/`, `tests/app/`, `tests/graph/`, `tests/llm/`, `tests/ml/`, and `tests/rag/`. They cover workflow routing, tool result handling, clarification and continuation, application APIs/CLI, graph query validation and seeding, model preprocessing and API response validation, and document chunking/ingestion/retrieval. Some tests use scripted model responses; the Gemini smoke test depends on credentials and external service availability. Graph integration tests require Neo4j.

Current audit execution is documented in [`docs/test_report.md`](docs/test_report.md). In this workspace, `python -m pytest --collect-only -q` collected **113** tests. The non-destructive run `python -m pytest -q -m 'not integration'` reported **96 passed, 2 skipped, 15 deselected, and 7 warnings**. Neo4j is unavailable, and the marked integration suite includes tests that reset/reseed graph data, so it was not run. `logs/test_results.txt` and `docs/test_logs/graph_tests.md` are historical runs and do not describe the current collection.

## Limitations and future improvements

### Confirmed limitations

- The checked-in handbook corpus is Basecamp/37signals sample content and must not be represented as the reader’s employer policy. Training programs and retention strategies are marked synthetic.
- The local Chroma index is ignored by Git. While the inspected workspace index contained 122 policy-tagged chunks, the current ingestion pipeline does not create policy metadata and one ID (`RAG-37S-031`) was absent. A fresh index cannot currently provide the policy ID bridge.
- The current seed builder maps policy-to-retention-strategy `SUPPORTS` edges by cycling through the strategy list, not by semantic matching. Their `basis` is marked `inferred`.
- The three ML-vocabulary training programs have no `SUPPORTS` strategy edges. More importantly, all three departments share one `Manager` node, which recommends all three programs. Since `training_for_department` follows department → role → program, generated query paths for Sales, Research & Development, and Human Resources include all three programs.
- Seeded department `GOVERNED_BY` links include department title policies only. `RAG-37S-025` through `RAG-37S-028` from the general career guide are not linked to departments, so `policies_for_department` omits those career policies. Dataset departments also have no career-policy links.
- The alias map lacks common abbreviations such as `HR` and `R&D`. Matching is case-insensitive and parameters are whitespace-normalized, but unknown aliases return a successful empty result.
- The model does have notebook evaluation outputs (baseline and tuned MLP) but no base-LLM/LoRA evaluation. The checked-in notebook has preprocessing leakage risks and is not reproducible from a clean root environment without path/dependency adjustments.
- The model artifact was created with scikit-learn 1.6.1; this workspace runs scikit-learn 1.9.0. Loading and predictions worked, but emitted compatibility warnings. The root requirements do not pin scikit-learn.
- Chat conversation state is held in process memory for up to one hour. The API has no authentication, authorization, or rate limiting. Do not expose it to untrusted networks.
- Agent JSONL logs are appended to a Git-tracked file. They omit the employee feature dictionary for `ml_prediction`, but store tool inputs and outputs (including user-derived search/clarification text and retrieved chunks) without redaction.
- `MAX_AGENT_ITERATIONS` in the environment-backed config does not currently control the workflow; the limit is the constant in agent state.

The official NLU project brief requires fine-tuning the selected base model with LoRA and evaluating the same base model before and after fine-tuning. No LoRA code, adapter, training run, or comparison is present in this repository. The MLP results above do not satisfy that requirement. See the [Cover Sheet compliance checklist](docs/compliance_audit.md) and [previous issues verification](docs/previous_issues_audit.md).

### Potential improvements

- Replace inferred graph edges with reviewed, semantically grounded mappings and resolve the shared-role training query issue.
- Expand and validate entity aliases and graph query coverage.
- Make policy ID metadata generation part of the checked-in ingestion pipeline and verify a clean re-index.
- Evaluate retrieval quality and consider reranking with measured quality criteria.
- Rework the dataset training graph so department recommendations do not traverse a shared role into other departments; connect strategies only where supported by explicit or reviewed domain mappings.
- Revisit evaluation leakage and make model training reproducible from the documented environment.
- Consider controlled Text-to-Cypher only with strict validation and authorization if arbitrary query generation becomes a requirement; it is not implemented now.
- Expand integration tests and add operational monitoring and observability.

## Current audit reports

- [Current audit summary and prioritized findings](docs/current_audit_summary.md)
- [Official Cover Sheet compliance checklist](docs/compliance_audit.md)
- [Previous issues verification](docs/previous_issues_audit.md)
- [Current test report](docs/test_report.md)
- [Updated architecture diagrams](docs/architecture.md)

## Related documentation

- [Architecture notes](docs/architecture.md)
- [Graph schema, seeding, and query guide](docs/graph_db.md)
- [Graph integration contract](docs/graph_contract.md)
- [RAG quick guide](docs/rag.md)
- [Manual test cases based on supplied questions](docs/test_cases.md)
- [Expanded manual scenario checklist](scenarios.md)
- [CLI scenarios](docs/scenarios.md)
- [Component run guide](docs/run_components.md)
- [Policy section registry](docs/rag-policy-sections.json)
- [Model training notebook](src/ml/employee_attrition_prediction_mlp.ipynb)
- [License](LICENSE)

Project code is MIT licensed; third-party corpus terms may differ. Consult the source corpus and its terms before redistribution.
