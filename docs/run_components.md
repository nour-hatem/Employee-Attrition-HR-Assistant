# Running GymTech Components

Commands below assume PowerShell from the repository root on Windows, matching the supplied `.venv\Scripts\python.exe` workflow. Create and activate the environment once:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`: set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) for Gemini, and change `NEO4J_PASSWORD` from the template value. The current Compose file requires a password. No real key should be committed.

## 1. Neo4j graph database

Start Neo4j Community in Docker:

```powershell
docker compose up -d
docker compose ps
```

Neo4j uses Bolt at `bolt://localhost:7687` by default and exposes its browser interface on port `7474`. Initialize its schema and seed graph data:

```powershell
python -m src.graph_db.seed
```

Optional reset of nodes carrying GymTech's graph labels, followed by reseeding:

```powershell
python -m src.graph_db.seed --reset
```

`--reset` deletes application graph nodes with its six labels before reseeding. Use it carefully if the database contains graph data you need to retain.

Run a graph query from the command line:

```powershell
python -m src.graph_db.cli --list
python -m src.graph_db.cli roles_in_department --param department=Designers
python -m src.graph_db.cli training_for_department --param department=Designers
```

## 2. ChromaDB document index and retrieval

Build or refresh the local index from the HR document directory:

```powershell
python -m src.vector_db.ingestion --input-dir data/hr_documents
```

This creates local Chroma files under `./chroma_db` by default. The first embedding use can download the ONNX embedding model. Start the main FastAPI app (section 4 below), then query its search endpoint from another PowerShell window:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/search -ContentType 'application/json' -Body '{"query":"What benefits are available?","k":4}'
```

The endpoint returns passages and metadata. The conversational agent also calls this local retriever through its `vector_search` tool; no separate Chroma server is started.

## 3. Attrition model

The main agent loads `models/attrition_model/mlp_model.joblib` through the Python predictor. It needs no separate model server to make predictions. To exercise the agent-connected model with a complete example record:

```powershell
python -m src.app.cli --employee-json examples/employee.json
```

The provided invalid-input example can be run with:

```powershell
python -m src.app.cli --employee-json examples/employee_invalid.json
```

The repository also includes an optional standalone prediction API. It is independent of the agent tool path and defaults to port `8000`:

```powershell
python -m uvicorn app:app --app-dir src/ml/attrition-api --host 127.0.0.1 --port 8000 --reload
```

Open <http://127.0.0.1:8000/docs> for `/health`, `/predict`, and `/predict/batch`. The API requires a complete employee record and validates field names and values. The standalone service and main application both default to port `8000`; run them separately or change the main app's Uvicorn port. The standalone client currently targets port `8000`.

## 4. Agent CLI

Ensure `.env` contains a Gemini key. If using graph or document retrieval, also start Neo4j and ingest documents as described above. Start an interactive session:

```powershell
python -m src.app.cli
```

Or preload the complete example employee record:

```powershell
python -m src.app.cli --employee-json examples/employee.json
```

Enter questions at `Question:`. If the agent requests missing employee fields, provide a JSON object at `JSON>`. Type `exit` to quit.

## 5. Browser chat and HTTP API

Start the main FastAPI app:

```powershell
python -m uvicorn src.app.api:app --reload
```

Uvicorn listens on `http://127.0.0.1:8000` by default. Open <http://127.0.0.1:8000/> for the browser chat or <http://127.0.0.1:8000/docs> for API docs. Implemented endpoints include:

- `POST /chat` and `POST /chat/reset` for the conversational interface.
- `POST /search` for standalone document retrieval.
- `GET /health` for an API liveness response.

Chat needs Gemini credentials. Requests that use Neo4j or ChromaDB also need the corresponding graph database or indexed collection available.

## 6. Streamlit entry point

`src/app/streamlit_app.py` currently displays a Streamlit page scaffold and an informational note; it does not connect to the LangGraph workflow. If you want to inspect that scaffold, run:

```powershell
python -m streamlit run src/app/streamlit_app.py
```

## 7. Tests

Run the whole pytest suite:

```powershell
python -m pytest -q
```

Run the full suite only against a disposable Neo4j database: marked graph integration fixtures seed and reset graph data. The audit's safe subset excludes those tests with `python -m pytest -q -m 'not integration'`.

Run selected component suites:

```powershell
python -m pytest -q tests/agent
python -m pytest -q tests/app
python -m pytest -q tests/graph
python -m pytest -q tests/ml
python -m pytest -q tests/rag
```

Graph integration tests need reachable Neo4j. Some live service and Gemini checks may skip when their dependencies or credentials are unavailable. See [Manual Test Cases](test_cases.md) for the supplied end-to-end prompts and expected checks.

## Useful order for a complete local run

1. Configure `.env`.
2. Start Neo4j with `docker compose up -d`.
3. Seed graph data with `python -m src.graph_db.seed`.
4. Index documents with `python -m src.vector_db.ingestion --input-dir data/hr_documents`.
5. Start either the CLI or main browser API.
