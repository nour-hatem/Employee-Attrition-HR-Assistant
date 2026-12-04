# Employee Attrition HR Assistant

An HR analytics project that combines **employee attrition prediction**, **retrieval-augmented generation (RAG)** over HR documents, and a **Neo4j knowledge graph** of departments, roles, benefits, policies, training programs, and retention strategies.

The goal is to support HR users with grounded, evidence-backed answers such as:

- Which employees may be at risk of leaving?
- What benefits and career-development policies apply to a department?
- Which training programs are recommended for a role?
- What retention resources are available for a team?
- What does the HR handbook say about a specific policy?

> This project is **decision support**, not an automated employment decision. Model output must be reviewed by a human and must not be used as the sole basis for hiring, promotion, discipline, or termination.

---

## Table of contents

- [Project idea](#project-idea)
- [Architecture](#architecture)
- [Features](#features)
- [Project status](#project-status)
- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Data sources and data boundaries](#data-sources-and-data-boundaries)
- [Machine learning model](#machine-learning-model)
- [RAG pipeline](#rag-pipeline)
- [Knowledge graph](#knowledge-graph)
- [How to run](#how-to-run)
- [API reference](#api-reference)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Responsible use](#responsible-use)
- [Documentation](#documentation)
- [License](#license)

---

## Project idea

Employee attrition is expensive. Replacing an employee can involve recruitment, onboarding, training, lost productivity, and team disruption. HR teams often have the data needed to spot risk early, but the evidence is spread across:

1. **Structured employee data** used by machine-learning models.
2. **Unstructured HR documents** such as handbooks, benefit pages, and career policies.
3. **Relationship data** such as which roles belong to a department, which benefits are offered, and which policies support retention.

This project builds tested layers that are designed to work together:

- A trained **Multilayer Perceptron (MLP)** estimates an employee's attrition probability.
- A **RAG pipeline** retrieves relevant HR passages from ChromaDB with source metadata.
- A **Neo4j graph** answers structured questions about departments, roles, benefits, training, and policies.
- The planned **LangGraph agent** routes a user question to the right tool, combines evidence, and produces a grounded answer with sources and limitations.

The policy registry, graph, and document index are designed around a shared policy ID (`RAG-37S-###`). The intended flow is to use a retrieved passage's policy ID to resolve its graph policy, benefit, and related retention strategy. The current ingestion does **not** yet attach `policy_id` to ChromaDB chunk metadata, so this bridge is a planned integration point.

---

## Architecture

```mermaid
flowchart LR
    U[Employee / HR user] --> UI[CLI or Streamlit]
    UI --> A[LangGraph agent]
    A --> R{Conditional routing}
    R --> ML[ML classifier]
    R --> RAG[ChromaDB retrieval]
    R --> G[Neo4j graph]
    ML --> S[Shared state]
    RAG --> S
    G --> S
    S --> A
    A --> F[Grounded response + sources + limitations]
    F --> UI
```

The agent is designed to stop early when it has enough evidence and never exceed five iterations. Tool failures are returned as structured results so the assistant can explain what remains unresolved.

**Current implementation:** the ML API, RAG pipeline/API, and Neo4j graph are functional. The LangGraph agent and Streamlit UI are still scaffolds; see [Project status](#project-status).

---

## Features

### Attrition prediction

- Trained on the IBM HR Employee Attrition dataset.
- Uses preprocessing that matches the training notebook: numerical scaling, one-hot encoding, and SMOTE on the training set.
- Tuned MLP selected for better recall and F1 on the imbalanced attrition class.
- Exposed through a FastAPI service with single and batch prediction endpoints.

### HR document retrieval

- Loads Markdown, text, and PDF files.
- Splits documents into overlapping chunks (800 characters, 120-character overlap).
- Embeds chunks with ChromaDB's default `all-MiniLM-L6-v2` model.
- Stores source file, section heading, page number, category, and sample-data flags as metadata.
- Supports filtered search, including `{"is_sample": true}`.
- Exposed through a FastAPI search endpoint.

### HR knowledge graph

- Neo4j graph with departments, job roles, benefits, training programs, HR policies, and retention strategies.
- Validated seed data with idempotent writes and uniqueness constraints.
- Policy IDs are the intended cross-store key between the registry, graph, and ChromaDB; attaching them to chunks is still pending.
- Case-insensitive, whitespace-normalized matching with aliases.
- Eight registered, parameterized question types.
- A manual CLI that prints structured JSON.

### Testing and validation

- Unit and integration tests for RAG ingestion/search, the HTTP API, graph seeding, graph queries, and CLI behavior.
- Seed validation rejects malformed policy IDs, duplicate IDs, missing nodes, invalid types, alias collisions, and inconsistent relationships.
- Graph tests skip when Neo4j is unavailable.

---

## Project status

| Component | Status | Notes |
|---|---|---|
| ML training notebook | ✅ Complete | `src/ml/employee_attrition_prediction_mlp.ipynb` |
| Attrition ML API | ✅ Working | `src/ml/attrition-api/app.py` |
| Document ingestion | ✅ Working | `src/vector_db/ingestion.py` |
| RAG search | ✅ Working | `src/vector_db/retriever.py` |
| RAG HTTP API | ✅ Working | `src/app/api.py` |
| Neo4j schema and seeding | ✅ Working | `src/graph_db/schema.py`, `src/graph_db/seed.py` |
| Neo4j query layer and CLI | ✅ Working | `src/graph_db/queries.py`, `src/graph_db/cli.py` |
| LangGraph orchestration | 🚧 Scaffold | `src/agent/graph.py`, `src/agent/nodes.py` raise `NotImplementedError` |
| Streamlit UI | 🚧 Scaffold | `src/app/streamlit_app.py` displays a placeholder |
| Main CLI | 🚧 Scaffold | `src/app/cli.py` displays a placeholder |
| ML-to-agent bridge | 🚧 Missing | `src/ml/predict.py` is absent, so `src/agent/tools.py` cannot import yet |
| `policy_id` chunk metadata | 🚧 Pending | ChromaDB chunks do not yet carry the policy ID needed for the graph bridge |

The current runnable system is the data + ML + RAG + graph backend. The full conversational assistant requires the agent, UI, `src/ml/predict.py`, a configured LLM, and the `policy_id` chunk bridge to be implemented.

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| ML | scikit-learn, pandas, NumPy, joblib |
| ML API | FastAPI, Uvicorn, Pydantic |
| RAG | ChromaDB, ONNX MiniLM-L6-v2, PyMuPDF |
| Graph | Neo4j 5 Community, Cypher |
| Agent (planned) | LangGraph, LangChain |
| UI (planned) | Streamlit |
| Infrastructure | Docker Compose |
| Testing | pytest, pytest-cov |

---

## Repository structure

```text
.
├── data/
│   ├── graph/                     # Departments, roles, aliases, policies, relationships
│   ├── hr_documents/              # HR corpus (sample Basecamp handbook)
│   └── ml/                        # IBM HR attrition CSV
├── docs/
│   ├── architecture.md            # System architecture
│   ├── graph_contract.md          # Graph/tool integration contract
│   ├── graph_db.md                # Graph setup, schema, queries
│   ├── rag.md                     # RAG quick guide
│   └── rag-policy-sections.json   # Authoritative policy registry (36 sections)
├── models/
│   └── attrition_model/           # Trained MLP bundle and parameters
├── src/
│   ├── agent/                     # LangGraph state, nodes, routing, tools
│   ├── app/                       # RAG API, CLI, Streamlit scaffold
│   ├── graph_db/                  # Neo4j connection, schema, seed, queries, CLI
│   ├── ml/                        # Notebook and attrition API
│   ├── utils/                     # Config and logging
│   └── vector_db/                 # Chunking, embeddings, ingestion, retrieval
├── tests/                         # API, RAG, scaffold, and graph tests
├── docker-compose.yml             # Neo4j service
├── requirements.txt               # Project dependencies
├── pytest.ini                     # Test configuration
└── README.md
```

---

## Data sources and data boundaries

### 1. IBM HR Employee Attrition dataset

- File: `data/ml/WA_Fn-UseC_-HR-Employee-Attrition.csv`
- 1,470 rows and 35 columns.
- Target: `Attrition` (`Yes` / `No`).
- Class distribution: 237 `Yes` (about 16.1%) and 1,233 `No`.
- Departments: Human Resources, Research & Development, Sales.
- Nine job roles, including Sales Executive, Research Scientist, Laboratory Technician, Manager, and others.

The notebook drops `EmployeeCount`, `StandardHours`, `Over18`, and `EmployeeNumber`, leaving 30 predictive features and the target.

### 2. HR handbook sample

- Location: `data/hr_documents/sample/basecamp-handbook/`
- Corpus metadata: `data/hr_documents/sources.json`
- The Basecamp/37signals handbook is **sample data**. It describes that company, not the project team's employer.
- Reuse terms should be confirmed before redistribution. The source URL and access date are stored in the manifest.

### 3. Policy registry

- File: `docs/rag-policy-sections.json`
- 36 policy sections with stable IDs from `RAG-37S-001` through `RAG-37S-036`.
- The registry is the single source of truth for `HRPolicy` nodes and benefit names.
- Policy IDs are immutable and are the intended join key between ChromaDB chunks and graph policy nodes. The current ingestion does not yet add `policy_id` to chunk metadata.
- Topic counts: 24 benefit sections, 12 career-development sections, 31 retention-related sections.

### 4. Graph fixtures

- Handbook departments and job roles come from the handbook title files.
- Dataset departments, job roles, and department/role pairs come from `data/graph/ml_dataset_vocabulary.json`.
- Training programs and retention strategies are **synthetic samples**, not handbook policy.
- `SUPPORTS` relationships from policies to retention strategies are marked `basis: "inferred"`.
- The graph contains **no employee data** and has no `Employee` node. It never receives employee features, IDs, or model scores.

### Real vs. synthetic data

| Data | Source | Synthetic? |
|---|---|---|
| Employee attrition records | IBM HR dataset | No |
| Handbook departments and roles | Basecamp handbook sample | No |
| Dataset departments and roles | ML CSV snapshot | No |
| HR policies and benefits | Policy registry derived from handbook sections | No |
| Training programs | Graph fixtures | Yes |
| Retention strategies | Graph fixtures | Yes |
| Policy → strategy support links | Inferred graph sample | Yes / inferred |

---

## Machine learning model

### Objective

Predict whether an employee is likely to leave (`Attrition = Yes`) and return a probability.

### Preprocessing

1. Remove constant or identifier columns: `EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`.
2. One-hot encode categorical features (7 categorical columns before encoding).
3. Standard-scale numerical features (23 numerical columns).
4. Split into 70% training and 30% test data (`random_state=0`).
5. Apply SMOTE to the training set to address class imbalance.

The final feature matrix has **51 features**, matching the saved model's `[51, 5, 1]` layer sizes.

### Model

- Algorithm: `MLPClassifier`
- Hidden layer: `(5,)`
- Activation: `relu`
- Solver: `adam`
- Alpha: `0.5`
- Learning rate: `adaptive`
- Early stopping: enabled
- Tuning: `RandomizedSearchCV`, 5-fold cross-validation, 50 candidates, scoring on F1

### Test-set performance

| Metric | Baseline MLP | Tuned MLP |
|---|---:|---:|
| Accuracy | 84.81% | 82.54% |
| Precision (attrition class) | 52.38% | 46.53% |
| Recall (attrition class) | 47.14% | 67.14% |
| F1 (attrition class) | 49.62% | 54.97% |
| ROC-AUC | 0.8071 | 0.8337 |
| Average precision (PR curve) | 0.52 | 0.62 |

The tuned model is the final model. It trades some precision and overall accuracy for substantially better recall and F1 on the minority class, which is usually preferable for an early-warning use case where missing a leaving employee is costly.

### Saved artifacts

- `models/attrition_model/mlp_model.joblib` — trained model, scaler, encoder, label encoder, and feature metadata.
- `models/attrition_model/mlp_parameters.json` — human-readable hyperparameters, weights, biases, and preprocessing values.
- `src/ml/attrition-api/mlp_model.joblib` — model bundle used by the standalone ML API.

> `joblib` files can execute code. Only load model files you trust.

### Important limitation

The MLP predicts a probability of attrition; it does **not** establish causality. The model should be used to prioritize human review and supportive conversations, not to make employment decisions automatically.

---

## RAG pipeline

### Ingestion

```text
Markdown / text / PDF
        ↓
Read sections and page boundaries
        ↓
Split into 800-character chunks with 120-character overlap
        ↓
Embed with all-MiniLM-L6-v2
        ↓
Store in ChromaDB with source metadata
```

Each chunk stores:

- `source` — relative file path
- `doc_type` — `md`, `txt`, or `pdf`
- `section` — Markdown heading when available
- `page_number` — PDF page when available
- `category` — parent folder name
- `document_title`
- `is_sample` — whether the document is sample data
- `corpus`, `source_url`, `accessed_on`, `license_status` when listed in `sources.json`
- `chunk_index`

Not yet stored: `policy_id`. Adding it is the planned bridge between retrieved passages and `HRPolicy` nodes.

### Retrieval

`search_hr_policies(query, filters=None, k=4)` returns:

```json
{
  "success": true,
  "data": {
    "documents": [
      {
        "text": "...",
        "source": "sample/basecamp-handbook/benefits-and-perks.md",
        "page": null,
        "metadata": {},
        "distance": 0.53
      }
    ],
    "count": 1
  },
  "error": null
}
```

The assistant should answer from these passages, cite the source, and say when the documents do not contain the answer. Sample passages must be presented as examples, not as the project team's employer policy.

---

## Knowledge graph

### Schema

```mermaid
graph LR
  Department -->|HAS_ROLE| JobRole
  Department -->|OFFERS| Benefit
  Department -->|GOVERNED_BY| HRPolicy
  JobRole -->|RECOMMENDS| TrainingProgram
  HRPolicy -->|SUPPORTS: basis=inferred| RetentionStrategy
  TrainingProgram -->|SUPPORTS| RetentionStrategy
  Benefit -->|DEFINED_IN| HRPolicy
```

| Node | Stable identifier | Key properties |
|---|---|---|
| `Department` | `name` | `aliases`, `source` |
| `JobRole` | `name` | `aliases`, `synthetic`, `source` |
| `Benefit` | `benefit_id` | `name` |
| `TrainingProgram` | `program_id` | `name`, `level`, `synthetic` |
| `HRPolicy` | `policy_id` | `title`, `source_file`, `section_heading`, `topics`, `synthetic` |
| `RetentionStrategy` | `strategy_id` | `name`, `description`, `synthetic` |

Uniqueness constraints cover each stable identifier.

### Seeded graph size

| Item | Count |
|---|---:|
| Departments | 8 |
| Job roles | 33 |
| Benefits | 24 |
| Training programs | 8 |
| HR policies | 36 |
| Retention strategies | 2 |
| `HAS_ROLE` relationships | 35 |
| `OFFERS` relationships | 192 |
| `GOVERNED_BY` relationships | 8 |
| `RECOMMENDS` relationships | 35 |
| `SUPPORTS` relationships | 36 |
| `DEFINED_IN` relationships | 24 |

### Registered question types

| Question type | Required parameter | What it returns |
|---|---|---|
| `training_for_department` | `department` | Training programs recommended for roles in a department |
| `training_for_role` | `job_role` | Training programs recommended for a role |
| `benefits_for_department` | `department` | Company-wide benefits offered in a department |
| `roles_in_department` | `department` | Handbook or dataset job roles in a department |
| `policies_for_strategy` | `strategy` | Policies inferred to support a retention strategy |
| `retention_resources_for_department` | `department` | Benefits, training, and retention strategies for a department |
| `policies_for_department` | `department` | Department career policies and company-wide benefit policies |
| `policy_details` | `policy_id` | Policy details, linked benefit, and inferred strategy |

Results use a stable shape:

```json
{
  "success": true,
  "data": {
    "results": [
      {
        "entity": "Health Insurance",
        "relationship": "POLICY_DETAILS",
        "properties": {
          "policy_id": "RAG-37S-001",
          "title": "Health Insurance",
          "source_file": "sample/basecamp-handbook/benefits-and-perks.md",
          "section_heading": "Health Insurance"
        }
      }
    ]
  },
  "error": null
}
```

Empty matches are still successful and include a note. Errors use:

```json
{
  "success": false,
  "data": null,
  "error": {"code": "graph_unavailable", "message": "The HR knowledge graph is unavailable."}
}
```

Graph error codes: `invalid_question_type`, `invalid_parameters`, `graph_unavailable`, `query_failed`.

Data rules:

- Benefits are company-wide; do not describe them as unique to a department.
- Training programs and retention strategies are synthetic sample data.
- `SUPPORTS` links with `basis: "inferred"` are inferred associations, not handbook statements.
- Handbook departments and dataset departments are separate vocabularies; do not cross-map them without an approved alias mapping.

---

## How to run

### Prerequisites

- Python 3.10 or newer
- Docker and Docker Compose
- A terminal (Linux/macOS, or WSL on Windows)
- Enough memory for Neo4j, ChromaDB, and the embedding model (2 GB+ recommended)

### 0. Stop any previously running servers

If servers from an earlier session are still running, stop them first to avoid port conflicts:

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

kill $(cat logs/rag_api.pid) $(cat logs/ml_api.pid) 2>/dev/null || true
pkill -f "uvicorn src.app.api:app" 2>/dev/null || true
pkill -f "uvicorn app:app" 2>/dev/null || true
```

### 1. One-time setup

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

# Optional: create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Create the local environment file if it does not exist:

```bash
cp .env.example .env    # only if .env is missing
nano .env               # set NEO4J_PASSWORD to a password of 8+ characters
```

### 2. Start Neo4j

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

docker compose up -d
docker compose ps
```

Neo4j Browser: <http://127.0.0.1:7474>  
Bolt endpoint: `bolt://localhost:7687`

### 3. Seed the graph and index the documents

Run these once, or whenever the data changes:

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

# Load departments, roles, policies, benefits, and relationships into Neo4j
python3 -m src.graph_db.seed

# Build the ChromaDB index from data/hr_documents
python3 -m src.vector_db.ingestion --input-dir data/hr_documents
```

The first ingestion downloads the embedding model (about 80 MB) into `chroma_db/model_cache/`.

Optional: wipe the application graph before reseeding:

```bash
python3 -m src.graph_db.seed --reset
```

### 4. Start the RAG search API — Terminal 1

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

python3 -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000 --reload
```

- Swagger UI: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/health>

Test it:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"What benefits are available?","k":3}'
```

### 5. Start the attrition ML API — Terminal 2

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project/src/ml/attrition-api"

python3 -m uvicorn app:app --host 127.0.0.1 --port 8001 --reload
```

- Swagger UI: <http://127.0.0.1:8001/docs>
- Health check: <http://127.0.0.1:8001/health>

Open the Swagger UI and use **Try it out** on `/predict` to send an employee record. Example response:

```json
{"attrition": "Yes", "probability": 0.8753}
```

> If you only want the ML API and not the RAG API, you can run it on port `8000` so the included client works:
>
> ```bash
> python3 -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
> python3 client.py
> ```
>
> `client.py` needs `requests`. If it is missing, run `pip install requests`.

### 6. Run the tests — Terminal 3

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

python3 -m pytest -q --ignore=tests/test_scaffold.py
```

Neo4j must be running for the graph integration tests. If Neo4j is down, those tests are skipped.

> The full suite currently fails at collection because `src/ml/predict.py` is missing. Run the command above until the ML-to-agent bridge is implemented.

### 7. Try graph queries directly

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

python3 -m src.graph_db.cli --list

python3 -m src.graph_db.cli policy_details --param policy_id=RAG-37S-001

python3 -m src.graph_db.cli training_for_department --param department=Designers
```

### 8. Stop everything

Press `Ctrl+C` in each terminal running `uvicorn`.

Stop Neo4j:

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"
docker compose down
```

Delete the Neo4j data volume as well (destructive):

```bash
docker compose down -v
```

### Quick start after one-time setup

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"

docker compose up -d
python3 -m src.graph_db.seed
python3 -m src.vector_db.ingestion --input-dir data/hr_documents

# Terminal 1 — RAG API
python3 -m uvicorn src.app.api:app --port 8000 --reload

# Terminal 2 — ML API
cd src/ml/attrition-api
python3 -m uvicorn app:app --port 8001 --reload
```

---

## API reference

### RAG API — port 8000

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/search` | Search HR passages |

`POST /search` body:

```json
{
  "query": "What benefits are available?",
  "k": 3,
  "filters": {"is_sample": true}
}
```

- `query` is required and must be non-empty.
- `k` defaults to 4 and must be between 1 and 20.
- `filters` is optional and is passed to ChromaDB.

Responses include passage text, source, page, metadata, and distance.

### ML API — port 8001

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/predict` | Predict attrition for one employee |
| `POST` | `/predict/batch` | Predict attrition for a list of employees |

`POST /predict` body: one employee record with all required fields, such as `Age`, `BusinessTravel`, `Department`, `JobRole`, `MonthlyIncome`, `OverTime`, `JobSatisfaction`, `WorkLifeBalance`, and the other model features. See `src/ml/attrition-api/app.py` for the full Pydantic schema or use the Swagger UI.

Response:

```json
{
  "attrition": "Yes",
  "probability": 0.8753
}
```

---

## Configuration

Environment variables are loaded from `.env` by `src/utils/config.py`.

| Variable | Purpose | Default |
|---|---|---|
| `LLM_PROVIDER` | Planned agent LLM provider | `ollama` |
| `LLM_MODEL` | Planned agent model name | `replace-me` |
| `LLM_API_KEY` | Planned provider API key | empty |
| `LLM_BASE_URL` | Planned provider base URL | empty |
| `NEO4J_URI` | Neo4j Bolt URI | `bolt://localhost:7687` |
| `NEO4J_USERNAME` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | empty |
| `NEO4J_DATABASE` | Neo4j database | `neo4j` |
| `CHROMA_PERSIST_DIRECTORY` | ChromaDB storage directory | `./chroma_db` |
| `CHROMA_COLLECTION_NAME` | ChromaDB collection | `hr_documents` |
| `CHROMA_MODEL_CACHE_DIRECTORY` | Embedding model cache | `./chroma_db/model_cache` |
| `MAX_AGENT_ITERATIONS` | Planned agent iteration limit | `5` |
| `LOG_LEVEL` | Logging level | `INFO` |

Do not commit `.env`; it is ignored by Git. The planned agent will not work until `LLM_MODEL` and any provider credentials are configured.

---

## Testing

Run the available test suite:

```bash
cd "/home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project"
python3 -m pytest -q --ignore=tests/test_scaffold.py
```

Expected current result in this environment:

```text
50 passed, 1 xfailed
```

Test areas:

- `tests/test_rag.py` — chunking, Markdown section parsing, ingestion, search metadata.
- `tests/test_api.py` — RAG API health and search endpoint behavior.
- `tests/graph/test_queries_unit.py` — registry validation, parameter validation, error mapping.
- `tests/graph/test_queries_integration.py` — seeding, idempotency, aliases, all eight graph questions, rollback behavior.
- `tests/graph/test_cli.py` — CLI argument parsing and structured output.

Graph test outcomes are written to `logs/graph_tests.log` without query values or personal data.

Full coverage run:

```bash
python3 -m pytest --cov=src --cov-report=term-missing --ignore=tests/test_scaffold.py
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'src.ml.predict'`

Expected at the moment. The scaffold test and `src/agent/tools.py` import a module that has not been implemented. Use `--ignore=tests/test_scaffold.py` until it is added.

### `Could not connect to Neo4j`

Check that the container is running and the password matches `.env`:

```bash
docker compose ps
docker compose logs neo4j
```

Neo4j requires a password of at least eight characters.

### `Address already in use` on ports 8000 or 8001

Stop the existing process:

```bash
pkill -f "uvicorn src.app.api:app"
pkill -f "uvicorn app:app"
```

Or choose another port with `--port`.

### ChromaDB model download is slow

The first ingestion downloads the MiniLM model into `chroma_db/model_cache/`. Subsequent runs reuse the cached model.

### `InconsistentVersionWarning` from scikit-learn

The saved MLP bundle was trained with scikit-learn 1.6.1. A newer scikit-learn version can still load it but emits a warning. For exact reproduction, use a separate environment with the pins from `src/ml/attrition-api/requirements.txt`.

### Graph query returns no results

Graph matching is case-insensitive and whitespace-normalized, but it only accepts known canonical names and aliases. Check available names with:

```bash
python3 -m src.graph_db.cli --list
python3 -m src.graph_db.cli roles_in_department --param department=Designers
```

---

## Limitations and roadmap

### Current limitations

- The LangGraph agent is not implemented: `src/agent/graph.py` and `src/agent/nodes.py` raise `NotImplementedError`.
- The Streamlit UI and main CLI are placeholders.
- `src/ml/predict.py` is missing, so the agent tool wrapper cannot import the ML predictor.
- ChromaDB chunks do not yet include `policy_id`, so the RAG-to-graph bridge is not wired end to end.
- No LLM is configured (`LLM_MODEL=replace-me`).
- The ML model is trained on a public IBM dataset and does not represent a real employer's workforce.
- The handbook corpus is sample data and should not be presented as the project team's policy.
- Training programs and retention strategies are synthetic fixtures.
- The model predicts risk, not causes; it does not provide explanations for individual predictions.

### Suggested next steps

1. Implement `src/ml/predict.py` using the saved bundle in `models/attrition_model/`.
2. Implement the LangGraph nodes, routing, and tool execution.
3. Build the Streamlit UI with source citations, uncertainty, correction, and human-review controls.
4. Add evaluation for grounded answers and retrieval quality.
5. Add a proper model card and data card.
6. Expand the handbook corpus only with authorized documents.
7. Add CI for tests and linting.

---

## Responsible use

- Treat predictions as **signals for supportive review**, not as decisions.
- Do not use the system to rank, punish, or terminate employees.
- Do not store employee-identifying data in sample documents, logs, or test fixtures.
- Keep model files trusted; `joblib` deserialization can execute code.
- Present sample handbook passages as examples, not as the employer's policy.
- Label synthetic training programs, retention strategies, and inferred links clearly.
- Cite retrieved sources and graph policy IDs in any answer.
- Say when evidence is missing instead of inventing an answer.
- Provide a human-review and correction path in any user-facing deployment.

---

## Documentation

- [Architecture](docs/architecture.md)
- [Graph contract](docs/graph_contract.md)
- [Graph database guide](docs/graph_db.md)
- [RAG guide](docs/rag.md)
- [Policy registry](docs/rag-policy-sections.json)
- [HR document corpus notes](data/hr_documents/README.md)

---

## License

MIT License. See [LICENSE](LICENSE).
