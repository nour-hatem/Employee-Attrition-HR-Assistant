# Employee Attrition HR Assistant

An HR decision-support prototype that brings together a trained attrition classifier, sample handbook retrieval, a Neo4j HR reference graph, and a Gemini-driven LangGraph agent. It is built to demonstrate how these components can be coordinated; it is not an employment decision system.

## What happens when you ask a question

```mermaid
flowchart LR
  U[Question + optional employee data] --> D[Gemini decision step]
  D -->|attrition risk| M[Local MLP model]
  D -->|policy wording| V[Chroma passage search]
  D -->|structured HR lookup| G[Neo4j query]
  D -->|required fields missing| A[Ask user]
  M --> D
  V --> D
  G --> D
  D -->|answer from collected results| F[Gemini answer step]
```

The agent takes one action per iteration and stops after five actions. Employee features can come from an attached/CLI JSON record or from explicitly stated values parsed from the question. For an attrition request, the model requires 30 fields (23 numeric, 7 categorical); missing fields trigger clarification. The serialized model returns a label and probability, not causal explanations or feature attributions.

The three information stores have distinct roles:

- **ML:** `models/attrition_model/mlp_model.joblib`, trained using the IBM HR Analytics attrition dataset in `data/ml/`. The assistant loads and calls it locally; the separate HTTP prediction API is optional.
- **Document search:** Markdown, text, and PDF files are split into overlapping chunks and indexed in local ChromaDB. The bundled Basecamp/37signals handbook is sample material, not this project’s or your employer’s policy.
- **Knowledge graph:** Neo4j holds departments, roles, benefits, policy metadata, and sample training/retention relationships. It contains no employee records or model scores. Training and retention fixtures are synthetic; policy-to-strategy links are inferred.

The graph policy registry and document index are maintained separately. Current ingestion records document source, section/page, and sample metadata; it does not attach registry `policy_id` values to chunks automatically.

## Run locally

Requires Python, Docker Compose (Neo4j), and a Gemini API key. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate       # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` (there is no `.env.example`):

```dotenv
GOOGLE_API_KEY=your_gemini_api_key
NEO4J_PASSWORD=your_local_neo4j_password
```

`GEMINI_API_KEY` is accepted as an alternative. The model defaults to `gemini-3.6-flash`; set `LLM_MODEL` to override it.

Start Neo4j and prepare the two local data stores:

```bash
docker compose up -d
python -m src.graph_db.seed
python -m src.vector_db.ingestion --input-dir data/hr_documents
```

Run the CLI:

```bash
python -m src.app.cli
# Or preload the example employee record:
python -m src.app.cli --employee-json examples/employee.json
```

Type `exit` to quit. The CLI accepts JSON at `JSON>` when the agent requests missing employee fields.

Run the browser chat instead:

```bash
python -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000 --reload
```

Open <http://127.0.0.1:8000/>. The main app serves the chat UI, `POST /chat`, `POST /chat/reset`, `POST /search`, and `GET /health`. API schemas are at <http://127.0.0.1:8000/docs>. The separate model service in `src/ml/attrition-api/` exposes `/predict` and `/predict/batch`; it is not used by the agent.

## Code map

| Path | Responsibility |
|---|---|
| `src/agent/` | LangGraph state, tool selection, execution, answer generation, five-action limit. |
| `src/ml/feature_extraction.py` | Extracts explicitly provided employee fields from JSON or supported plain-text patterns. |
| `src/ml/predictor.py` | Loads the saved model bundle and performs preprocessing and inference. |
| `src/vector_db/` | Reads, chunks, embeds, indexes, and retrieves HR documents. |
| `src/graph_db/` | Neo4j schema, validated seed process, and registered queries. |
| `src/app/` | CLI, FastAPI chat/search API, and browser client. |
| `data/`, `models/`, `examples/` | Training data, graph/document fixtures, model bundle, and example employee records. |

## Boundaries to keep in mind

- Attrition results are statistical risk signals, not reasons someone may leave and not hiring, firing, promotion, or other employment recommendations.
- The bundled handbook describes Basecamp/37signals. Confirm its reuse terms before redistribution; never present it as your organization’s policy.
- Graph training programs and retention strategies are synthetic examples. Benefits are modeled as company-wide; inferred graph relationships must be described as inferred.
- Tool calls are appended to `logs/agent_iterations.jsonl`. Avoid confidential data in questions and follow your organization’s retention rules for local logs.

## Further documentation

- [Architecture](docs/architecture.md)
- [Graph setup, schema, and queries](docs/graph_db.md) · [Graph integration contract](docs/graph_contract.md)
- [Document retrieval](docs/rag.md)
- [CLI scenarios](docs/scenarios.md)
- [Model training notebook](src/ml/employee_attrition_prediction_mlp.ipynb)

Run the test suite with `python -m pytest -q`. Some graph integration tests require Neo4j. Project code is MIT licensed; third-party corpus terms may differ ([LICENSE](LICENSE)).
