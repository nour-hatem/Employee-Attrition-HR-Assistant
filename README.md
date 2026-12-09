# Employee Attrition HR Assistant

A human-centered HR decision-support demo that combines a local employee attrition model, semantic search over HR documents, a Neo4j knowledge graph, and a Gemini-powered LangGraph agent. Use it to explore the project’s ML, retrieval-augmented generation (RAG), graph, and agent components together.

> **Demo and responsible-use notice:** This project is not an employment decision system. An attrition score is an uncertain model output, not an explanation, diagnosis, or recommendation to hire, fire, promote, or otherwise treat an employee. The bundled handbook is sample Basecamp/37signals material, not the project team’s or your organization’s policy. The graph also contains synthetic examples.

## What it can do

- **Estimate attrition risk** for one employee using the included trained MLP model and the IBM HR Analytics attrition dataset’s feature schema.
- **Find relevant handbook passages** in a local ChromaDB vector index, with source and section metadata.
- **Look up structured HR relationships** such as roles by department, benefits, training examples, and policy metadata in Neo4j.
- **Coordinate the tools** with a LangGraph agent that chooses one action at a time, asks for missing employee fields, and produces an answer from tool results.
- **Run through a terminal or browser** using the interactive CLI or the FastAPI chat interface.

## How it fits together

```mermaid
flowchart LR
    User[User] --> UI[CLI or browser chat]
    UI --> Agent[LangGraph agent<br/>Gemini decision and answer steps]
    Agent --> ML[Local MLP predictor]
    Agent --> RAG[ChromaDB<br/>HR document passages]
    Agent --> Graph[Neo4j<br/>HR reference graph]
    Agent --> Ask[Ask for missing fields]
    RAG --> Docs[Markdown, text, and PDF files]
    Graph --> Seed[JSON graph fixtures<br/>and policy registry]
```

For each question, the agent selects an applicable tool, executes at most one tool call per iteration, and repeats up to five actions. It then writes an answer from the collected results. The iteration limit is currently a constant in `src/agent/state.py`. If employee fields required by the model are absent, the agent can pause and ask the user to provide them.

The predictor is called directly in-process by the assistant; you do not need to run the separate ML HTTP service to use the assistant. The browser UI and the standalone ML API are separate services for different workflows.

## Requirements

- Python 3.11 or newer recommended
- Docker with the Docker Compose plugin (for Neo4j)
- A Google Gemini API key (for the agent and browser chat)
- Internet access on first ChromaDB use to download its embedding model

## Quick start

Run these commands from the repository root.

### 1. Create an environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure the services

Create a `.env` file in the repository root. There is no `.env.example` in this repository.

```dotenv
GOOGLE_API_KEY=your_gemini_api_key
LLM_MODEL=gemini-3.6-flash

NEO4J_PASSWORD=choose_a_local_neo4j_password
# Optional; these defaults match docker-compose.yml:
NEO4J_USERNAME=neo4j
NEO4J_URI=bolt://localhost:7687
NEO4J_DATABASE=neo4j
```

`GEMINI_API_KEY` is also accepted in place of `GOOGLE_API_KEY`. The Neo4j password must be set because Docker Compose requires it. Keep `.env` private; it is ignored by Git.

### 3. Start and seed Neo4j

```bash
docker compose up -d
python -m src.graph_db.seed
```

Neo4j Browser is available at <http://localhost:7474>. The graph seed command creates the schema and loads reference data from `data/graph/` and the policy registry in `docs/rag-policy-sections.json`. Seeding is safe to repeat. The optional `--reset` flag deletes this application’s graph data before seeding; use it with care.

### 4. Build the local document index

```bash
python -m src.vector_db.ingestion --input-dir data/hr_documents
```

This creates `chroma_db/` locally. Markdown, text, and PDF files are supported; files are split into 800-character chunks with 120-character overlap. Chroma uses its default `all-MiniLM-L6-v2` embedding function and downloads the model on first use. Re-run ingestion after adding or changing source documents.

### 5. Start the assistant

Interactive CLI:

```bash
python -m src.app.cli
```

Ask a question at the `Question:` prompt. Type `exit` to quit. To start with an employee feature record:

```bash
python -m src.app.cli --employee-json examples/employee.json
```

If the agent asks for missing fields, supply a JSON object at the `JSON>` prompt. The CLI prints the answer and an iteration log for tool calls.

Browser chat:

```bash
python -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000 --reload
```

Open <http://127.0.0.1:8000/>. Choose a starter question on the welcome screen or write your own, then send it to run the configured agent. Attach a JSON employee feature record with the paperclip control, or use the conversation controls to start fresh and clear the current employee context. API documentation is at <http://127.0.0.1:8000/docs>.

## Interfaces and endpoints

The main FastAPI app (`src.app.api:app`) serves the browser chat and these endpoints:

| Method and path | Purpose |
|---|---|
| `GET /health` | Check that the app is running. |
| `POST /chat` | Send a question, optional employee `features`, and optional conversation token. Returns the answer, evidence summary, and conversation token. |
| `POST /chat/reset` | Clear a conversation using its token. |
| `POST /search` | Search the ChromaDB index directly with `query`, optional `k` (1–20), and optional Chroma `filters`. |

Example direct document search:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"What does the handbook say about paid time off?","k":3}'
```


The separate ML prediction service is optional. To run it, install `src/ml/attrition-api/requirements.txt` into an environment with the project root on the Python path, then start it from the repository root:

```bash
python -m pip install -r src/ml/attrition-api/requirements.txt
python -m uvicorn app:app --app-dir src/ml/attrition-api --host 127.0.0.1 --port 8001 --reload
```

It exposes `GET /health`, `POST /predict`, and `POST /predict/batch`; open <http://127.0.0.1:8001/docs> for request schemas. A complete single-record example is in [`examples/employee.json`](examples/employee.json). The standalone service validates all 30 expected fields and rejects extra fields.

## Data and model

### Attrition model

The assistant’s bundled model is `models/attrition_model/mlp_model.joblib`. `src/ml/predictor.py` loads the model, scaler, encoders, and feature definitions from that bundle; `MODEL_PATH` can point to a compatible replacement bundle. The model expects 23 numeric and 7 categorical employee fields. See [`examples/employee.json`](examples/employee.json) for the full input shape and valid category examples. The training dataset is included at `data/ml/WA_Fn-UseC_-HR-Employee-Attrition.csv`, and the training workflow is documented in [`src/ml/employee_attrition_prediction_mlp.ipynb`](src/ml/employee_attrition_prediction_mlp.ipynb).

Predictions return an `attrition` label and a probability. The probability is a model score; it does not explain why an employee may leave and should not be read as a calibrated individual likelihood without separate validation.

### Documents and graph

The sample corpus is under `data/hr_documents/sample/basecamp-handbook/`. Retrieved text reflects that sample source. Check its reuse terms before redistributing the corpus. Add authorized `.md`, `.markdown`, `.txt`, or searchable `.pdf` files under `data/hr_documents/`, then run ingestion again. You can filter sample passages with `{"is_sample": true}` in direct `/search` calls.

The graph stores reference entities and relationships: departments, job roles, benefits, policies, training programs, and retention strategies. It does not store employee records, employee identifiers, or model scores. Training programs and retention strategies are synthetic fixtures; policy-to-strategy links are explicitly inferred. Dataset department and role names are kept separate from handbook names.

For query types, graph data boundaries, policy IDs, and operational details, see [`docs/graph_db.md`](docs/graph_db.md) and [`docs/graph_contract.md`](docs/graph_contract.md). For ingestion and retrieval details, see [`docs/rag.md`](docs/rag.md).

## Configuration

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | None | Gemini credential required by the agent. `GOOGLE_API_KEY` takes precedence. |
| `LLM_MODEL` | `gemini-3.6-flash` | Gemini model used for agent decisions and final answers. |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j Bolt connection URI. |
| `NEO4J_USERNAME` | `neo4j` | Neo4j username. |
| `NEO4J_PASSWORD` | Empty in application config | Neo4j password; required by the included Compose configuration. |
| `NEO4J_DATABASE` | `neo4j` | Neo4j database name. |
| `CHROMA_PERSIST_DIRECTORY` | `./chroma_db` | Local vector-store directory. |
| `CHROMA_COLLECTION_NAME` | `hr_documents` | Chroma collection name. |
| `CHROMA_MODEL_CACHE_DIRECTORY` | `./chroma_db/model_cache` | Local cache for Chroma’s embedding model. |
| `MODEL_PATH` | `models/attrition_model/mlp_model.joblib` | Path to a compatible serialized model bundle. Only load trusted joblib files. |
| `LOG_LEVEL` | `INFO` | Application logging level. |

## Graph query CLI

After starting and seeding Neo4j, list registered question types or run a query:

```bash
python -m src.graph_db.cli --list
python -m src.graph_db.cli training_for_department --param department=Designers
python -m src.graph_db.cli roles_in_department --param department=Sales
```

## Project layout

```text
src/
  agent/       LangGraph state, routing, prompts, and tool wrappers
  app/         CLI, browser chat, and main FastAPI application
  graph_db/    Neo4j schema, seed loader, and registered queries
  ml/          Attrition prediction and separate prediction API
  vector_db/   Document loading, chunking, embeddings, and retrieval
  utils/       Environment configuration and logging
data/
  graph/       Graph reference fixtures and vocabulary snapshots
  hr_documents/ Sample HR document corpus and source manifest
  ml/          Attrition dataset used by the training notebook
docs/          Architecture, graph, RAG, and scenario documentation
examples/      Example valid and invalid employee records
models/        Serialized attrition model bundle
tests/         Agent, app, graph, ML, and RAG test suite
```

## Logs and privacy

Agent tool calls are appended to `logs/agent_iterations.jsonl` with the iteration, tool name, arguments, and result. The attrition tool does not put the employee feature dictionary in its logged arguments, but questions, search terms, graph parameters, and tool results are stored there. Avoid identifiable or confidential data in demo questions, and handle or delete logs according to your data policy. Browser conversation state is held in process memory and inactive conversations expire after one hour; the tool-call log is a separate local file.

## Tests and scenarios

Run the full test suite with:

```bash
python -m pytest -q
```

Some integration tests require Neo4j. See [`docs/scenarios.md`](docs/scenarios.md) for end-to-end CLI prompts and expected tool behavior. The architecture overview is in [`docs/architecture.md`](docs/architecture.md).

## License

The project code is licensed under the MIT License; see [`LICENSE`](LICENSE). The sample handbook and other third-party data may have separate reuse terms.
