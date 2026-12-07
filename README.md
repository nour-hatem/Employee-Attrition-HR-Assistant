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

This project connects three independent data layers through a LangGraph assistant:

- A trained **Multilayer Perceptron (MLP)** estimates an employee's attrition probability and local perturbation sensitivity drivers, supporting both complete feature profiles and partial natural-language employee descriptions (with dataset baseline imputation).
- A **RAG pipeline** retrieves relevant HR passages from ChromaDB with source metadata and `policy_id` tags (`RAG-37S-###`).
- A **Neo4j graph** answers structured questions about departments, roles, benefits, training, and policies.
- A **LangGraph agent** (`decision_node` → `action_node` → `generation_node`) dynamically selects tools, pauses for missing inputs via `ask_user`, logs every iteration to `logs/agent_iterations.log`, and synthesizes grounded answers with sources and limitations.

The policy registry, Neo4j graph, and ChromaDB index are linked by the shared `policy_id` key (`RAG-37S-###`) from `docs/rag-policy-sections.json`, allowing the agent to resolve a retrieved handbook passage directly to its graph policy, benefits, and retention strategies via `policy_details`.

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

The agent stops early when it has enough evidence, never exceeds five tool iterations (`MAX_AGENT_ITERATIONS=5`), handles `ask_user` pauses for missing inputs, and returns structured tool failures so `generation_node` can explain what remains unresolved.

**Current implementation:** all backend layers (ML prediction + perturbation explanations, RAG pipeline/API, Neo4j graph), the LangGraph agent, Streamlit UI, interactive CLI, unified `/chat` HTTP API, `policy_id` cross-store bridge, and iteration logging are implemented and verified. See [Project status](#project-status).

---

## Features

### Attrition prediction

- Trained on the IBM HR Employee Attrition dataset.
- Uses preprocessing that matches the training notebook: numerical scaling, one-hot encoding, and SMOTE on the training set.
- Tuned MLP selected for better recall and F1 on the imbalanced attrition class.
- Exposed through a FastAPI service (`/predict`, `/predict/explain`, `/predict/batch`) and direct Python wrappers (`src/ml/predict.py`, `src/ml/predictor.py`).
- Supports local perturbation sensitivity explanations (`top_factors`) and natural-language attribute extraction (`src/ml/feature_extraction.py`) with transparent IBM HR baseline imputation when partial employee details are provided.

### HR document retrieval

- Loads Markdown, text, and PDF files.
- Splits documents into overlapping chunks (800 characters, 120-character overlap).
- Embeds chunks with ChromaDB's default `all-MiniLM-L6-v2` model.
- Stores source file, section heading, page number, category, `policy_id`, and sample-data flags as metadata.
- Supports filtered search, including `{"is_sample": true}`.
- Exposed through the FastAPI `/search` endpoint and `vector_search` agent tool.

### HR knowledge graph

- Neo4j graph with departments, job roles, benefits, training programs, HR policies, and retention strategies.
- Validated seed data with idempotent writes and uniqueness constraints.
- Policy IDs (`RAG-37S-###`) link `HRPolicy` nodes in Neo4j directly to retrieved ChromaDB chunks.
- Case-insensitive, whitespace-normalized matching with aliases.
- Eight registered, parameterized question types.
- Exposed through a manual CLI (`src/graph_db/cli.py`) and the `graph_search` agent tool.

### LangGraph agent, UI & observability

- `decision_node`, `action_node`, and `generation_node` with conditional routing (`src/agent/routing.py`) and a 5-iteration safety limit.
- Structured JSONL iteration trace logging (`logs/agent_iterations.log`) recording iteration number, selected action, tool input, and tool output.
- Available via the **Streamlit UI** (`src/app/streamlit_app.py`), **interactive CLI** (`src/app/cli.py`), and **unified FastAPI `/chat` API** (`src/app/api.py`), with grounded fallback responses when the LLM is unavailable or rate-limited.

### Testing and validation

- Unit and integration tests across ML prediction/explanations, natural-language feature extraction, RAG ingestion/`policy_id` matching, Neo4j seeding/queries, LangGraph nodes/routing/generation/behavior, logger traces, HTTP APIs, and CLI (`121 passed`).
- Seed validation rejects malformed policy IDs, duplicate IDs, missing nodes, invalid types, alias collisions, and inconsistent relationships.
- Graph and live-API tests skip gracefully when Neo4j, ChromaDB, or `GOOGLE_API_KEY` are unavailable.

---

## Project status

| Component | Status | Notes |
|---|---|---|
| ML training notebook | ✅ Complete | `src/ml/employee_attrition_prediction_mlp.ipynb` |
| Attrition predictor & NL extraction | ✅ Working | `src/ml/predictor.py`, `src/ml/predict.py`, `src/ml/feature_extraction.py` |
| Attrition ML API (`/predict`, `/predict/explain`) | ✅ Working | `src/ml/attrition-api/app.py` |
| Document ingestion & `policy_id` bridge | ✅ Working | `src/vector_db/ingestion.py` |
| RAG search | ✅ Working | `src/vector_db/retriever.py` |
| Unified Agent + RAG HTTP API (`/search`, `/chat`) | ✅ Working | `src/app/api.py` |
| Neo4j schema, seeding, query layer & CLI | ✅ Working | `src/graph_db/` |
| LangGraph orchestration & grounded generation | ✅ Working | `src/agent/graph.py`, `src/agent/nodes.py`, `src/agent/routing.py` |
| Iteration trace logging | ✅ Working | `src/utils/logger.py` → `logs/agent_iterations.log` |
| Streamlit UI | ✅ Working | `src/app/streamlit_app.py` |
| Main CLI | ✅ Working | `src/app/cli.py` |

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| ML | scikit-learn, pandas, NumPy, joblib |
| APIs | FastAPI, Uvicorn, Pydantic |
| RAG | ChromaDB, ONNX MiniLM-L6-v2, PyMuPDF |
| Graph | Neo4j 5 Community, Cypher |
| Agent & LLM | LangGraph, LangChain, Google Gemini (`langchain-google-genai`) |
| UI | Streamlit |
| Infrastructure | Docker Compose, PowerShell launcher (`run.ps1`) |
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
│   ├── rag-policy-sections.json   # Authoritative policy registry (36 sections)
│   └── test_logs/                 # Pytest & live multi-tool trace evidence
├── logs/                          # Iteration trace logs (`agent_iterations.log`, `graph_tests.log`)
├── models/
│   └── attrition_model/           # Canonical trained MLP bundle and parameters
├── src/
│   ├── agent/                     # LangGraph state, LLM factory, nodes, routing, tools
│   ├── app/                       # Shared chat service, FastAPI `/chat` & `/search`, CLI, Streamlit UI
│   ├── graph_db/                  # Neo4j connection, schema, seed, queries, CLI
│   ├── ml/                        # Notebook, predictor, predict wrapper, NL feature extraction, ML API
│   ├── utils/                     # Config and PII-conscious + iteration logging
│   └── vector_db/                 # Chunking, embeddings, ingestion, retrieval
├── tests/                         # ML, RAG, Graph, Agent, API, CLI, and Logger tests
├── docker-compose.yml             # Neo4j service
├── run.ps1                        # Windows one-command launcher (`ui`, `cli`, `api`, `ml-api`)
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
- Policy IDs are immutable and join ChromaDB chunks (`policy_id` metadata) to Neo4j `HRPolicy` nodes via `policy_details`.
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

- `models/attrition_model/mlp_model.joblib` — canonical trained model, scaler, encoder, label encoder, and feature metadata used by `src/ml/predictor.py` and the ML API.
- `models/attrition_model/mlp_parameters.json` — human-readable hyperparameters, weights, biases, and preprocessing values.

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
- `policy_id`, `policy_title`, `policy_topics` — matched from `docs/rag-policy-sections.json` when section headings align
- `is_sample` — whether the document is sample data
- `corpus`, `source_url`, `accessed_on`, `license_status` when listed in `sources.json`
- `chunk_index`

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
        "policy_id": "RAG-37S-010",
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
- Docker and Docker Compose (for Neo4j)
- A Google Gemini API key (`GOOGLE_API_KEY` in `.env`)
- Enough memory for Neo4j, ChromaDB, and the embedding model (2 GB+ recommended)

### Quick launch on Windows (`run.ps1`)

After one-time environment setup (`.venv` + `pip install -r requirements.txt` + `.env`), run:

```powershell
.\run.ps1                # Start Neo4j (if Docker is running), index ChromaDB if needed, launch Streamlit UI
.\run.ps1 -Mode cli      # Launch the interactive terminal CLI
.\run.ps1 -Mode api      # Launch the unified Agent + RAG FastAPI server (port 8000)
.\run.ps1 -Mode ml-api   # Launch the standalone ML FastAPI server (port 8001)
.\run.ps1 -Reindex -Seed # Re-index ChromaDB and re-seed Neo4j before launching
```

### Manual setup & run steps

#### 1. One-time environment setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env    # Set GOOGLE_API_KEY and NEO4J_PASSWORD (8+ chars)
```

#### 2. Start Neo4j and seed/index data

```bash
docker compose up -d
python -m src.graph_db.seed
python -m src.vector_db.ingestion --input-dir data/hr_documents
```

Neo4j Browser: <http://127.0.0.1:7474> (`bolt://localhost:7687`). The first RAG ingestion downloads the MiniLM embedding model (~80 MB) into `chroma_db/model_cache/`.

#### 3. Launch an interface

- **Streamlit Web UI** (<http://localhost:8501>):

  ```bash
  python -m streamlit run src/app/streamlit_app.py
  ```

- **Interactive CLI**:

  ```bash
  python -m src.app.cli
  # Optional preloaded employee JSON:
  python -m src.app.cli --employee-json employee.json
  ```

- **Unified Agent + RAG HTTP API** (<http://127.0.0.1:8000/docs>):

  ```bash
  python -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000 --reload
  ```

- **Standalone Attrition ML API** (<http://127.0.0.1:8001/docs>):

  ```bash
  python -m uvicorn app:app --app-dir src/ml/attrition-api --host 127.0.0.1 --port 8001 --reload
  ```

#### 4. Run tests or direct graph queries

```bash
python -m pytest -q
python -m src.graph_db.cli --list
python -m src.graph_db.cli policy_details --param policy_id=RAG-37S-001
```

#### 5. Stop Neo4j

```bash
docker compose stop    # preserves seeded graph data
docker compose down -v # removes container and data volume
```

---

## API reference

### Unified Agent + RAG API — port 8000

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/search` | Search HR handbook passages in ChromaDB |
| `POST` | `/chat` | Run one conversational LangGraph agent turn (with optional `session_id` and `employee_features`) |

`POST /search` body:

```json
{
  "query": "What benefits are available?",
  "k": 3,
  "filters": {"is_sample": true}
}
```

`POST /chat` body:

```json
{
  "question": "Assess attrition risk and check PTO policies.",
  "employee_features": {},
  "session_id": null
}
```

### ML API — port 8001

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `{"status": "ok"}` |
| `POST` | `/predict` | Predict attrition for one employee |
| `POST` | `/predict/explain` | Predict attrition plus top 5 local perturbation sensitivity factors and disclaimer |
| `POST` | `/predict/batch` | Predict attrition for a list of employees |

`POST /predict` body: one employee record with all 30 required fields (see `src/ml/attrition-api/app.py` or `/docs` for the full Pydantic schema).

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
| `LLM_PROVIDER` | Agent LLM provider | `google` |
| `LLM_MODEL` | Gemini model name | `gemini-3.6-flash` |
| `GOOGLE_API_KEY` | Google Gemini API key | empty |
| `LLM_BASE_URL` | Optional provider base URL | empty |
| `NEO4J_URI` | Neo4j Bolt URI | `bolt://localhost:7687` |
| `NEO4J_USERNAME` | Neo4j username | `neo4j` |
| `NEO4J_PASSWORD` | Neo4j password | empty |
| `NEO4J_DATABASE` | Neo4j database | `neo4j` |
| `CHROMA_PERSIST_DIRECTORY` | ChromaDB storage directory | `./chroma_db` |
| `CHROMA_COLLECTION_NAME` | ChromaDB collection | `hr_documents` |
| `CHROMA_MODEL_CACHE_DIRECTORY` | Embedding model cache | `./chroma_db/model_cache` |
| `MAX_AGENT_ITERATIONS` | Agent iteration limit | `5` |
| `LOG_LEVEL` | Logging level | `INFO` |

Do not commit `.env`; it is ignored by Git. When `GOOGLE_API_KEY` is missing or hits a quota limit, `generation_node` falls back to a deterministic grounded summary of `tool_results`.

---

## Testing

Run the full test suite from the repository root:

```bash
python -m pytest -v
```

With Neo4j, ChromaDB, and `GOOGLE_API_KEY` configured, all **121 tests** pass (when external services are unavailable, conditional live integration checks skip cleanly).

Test and trace deliverables:

- `docs/test_logs/full_test_report.md` — full `pytest -v` results and live multi-tool agent trace
- `docs/test_logs/graph_tests.md` & `logs/graph_tests.log` — Neo4j seeding and query logs
- `logs/agent_iterations.log` — JSONL trace of each agent iteration, selected tool, input, and output

Coverage run:

```bash
python -m pytest --cov=src --cov-report=term-missing
```

---

## Troubleshooting

### `Could not connect to Neo4j`

Check that Docker Desktop and the Neo4j container are running and the password matches `.env`:

```bash
docker compose ps
docker compose logs neo4j
```

Neo4j requires a password of at least eight characters.

### Gemini `429 RESOURCE_EXHAUSTED` or `404 NOT_FOUND`

Free-tier Gemini API keys enforce per-model daily request quotas, and older Flash aliases may be closed to new keys. Switch `LLM_MODEL` in `.env` (for example `gemini-3.5-flash-lite` or `gemini-3.7-flash`) and restart Streamlit or Uvicorn.

### ChromaDB model download is slow

The first ingestion downloads the MiniLM model into `chroma_db/model_cache/`. Subsequent runs reuse the cached model.

### `InconsistentVersionWarning` from scikit-learn

The saved MLP bundle was trained with scikit-learn 1.6.1. A newer scikit-learn version can still load it and emits a warning. For exact reproduction, use an environment matching `src/ml/attrition-api/requirements.txt`.

### Graph query returns no results

Graph matching is case-insensitive and whitespace-normalized, but it only accepts known canonical names and aliases. Check available names with:

```bash
python -m src.graph_db.cli --list
python -m src.graph_db.cli roles_in_department --param department=Designers
```

---

## Limitations and roadmap

### Current limitations

- The ML model is trained on a public IBM dataset and does not represent a real employer's workforce.
- When a user describes an employee in natural language with fewer than 30 fields, missing features are filled with IBM HR dataset baseline defaults (and disclosed in Limitations).
- The handbook corpus is sample data (Basecamp/37signals) and should not be presented as an employer's official policy.
- Training programs and retention strategies in Neo4j are synthetic fixtures, and policy-to-strategy links carry `basis: "inferred"`.
- The model predicts statistical risk and local perturbation sensitivity, not causal proof.

### Suggested next steps

1. Add automated retrieval/groundedness evaluation benchmarks.
2. Add a formal Model Card and Data Card.
3. Expand the handbook corpus only with authorized organization documents.
4. Add CI workflows for automated linting and testing.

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
