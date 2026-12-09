# Employee Attrition HR Assistant

## What it is

A LangGraph ReAct agent for HR decision support. It combines an ML attrition predictor, ChromaDB policy search, Neo4j knowledge graph queries, and `ask_user` for missing employee features.

## Architecture

```mermaid
flowchart TD
    CLI[CLI: src/app/cli.py - fresh state per question, prints log] -->|new question keeps employee_features| START[START]
    START --> D[decision_node]
    D --> R1{route_after_decision}
    R1 -->|tool_calls| A[action_node]
    R1 -->|no tool_calls| G[generation_node]
    A --> ML[ml_prediction]
    A --> VS[vector_search]
    A --> GS[graph_search]
    A --> AU[ask_user]
    A -.->|append 4 fields| LOG[logs/agent_iterations.jsonl]
    A --> R2{route_after_action}
    R2 -->|count under 5| D
    R2 -->|count >= 5| G
    R2 -->|awaiting_user| END[END]
    G --> END
    END -.->|ask_user reply continues state| CLI
```

The graph runs `START -> decision_node -> (action_node -> decision_node)* -> generation_node -> END`, executing one action per iteration up to `MAX_ITERATIONS = 5` (defined as a constant in `src/agent/state.py`, not read from `MAX_AGENT_ITERATIONS` in `src/utils/config.py`). `generation_node` makes one Gemini call from `tool_results` JSON (with fallback text if the model fails) and appends `UNRESOLVED_NOTE` at the limit plus `RESPONSIBLE_USE_NOTE` and `SAMPLE_DATA_NOTE`.

## Setup

1. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`), `LLM_MODEL` (default `gemini-3.6-flash`), and `NEO4J_PASSWORD`.
3. Start Neo4j, seed the graph, and index the HR documents:
   ```powershell
   docker compose up -d
   python -m src.graph_db.seed
   python -m src.vector_db.ingestion --input-dir data/hr_documents
   ```

## Run

Start the CLI (optionally preloading employee features from JSON):

```powershell
python -m src.app.cli
python -m src.app.cli --employee-json path/to/employee.json
```

When tools run, the CLI prints `Iteration log:` after the answer, and `action_node` appends each step to `logs/agent_iterations.jsonl`.
See `docs/scenarios.md` for copy-paste CLI test scenarios using `examples/employee.json` and `examples/employee_invalid.json`:

```powershell
.venv\Scripts\python.exe -m src.app.cli --employee-json examples/employee.json
```

## Tests

Run the test suite (saved verbose output is in `logs/test_results.txt`):

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Notes

- Each action logs four fields: `iteration`, `action`, `tool_input`, and `tool_output`.
- The HR handbook content (Basecamp) is sample data, not an employer's real policy.
- Attrition predictions are risk signals, not hiring, firing, or promotion decisions.
- History is kept in-memory only within one question (between `ask_user` and the user's reply) and reset on each new question (keeping `employee_features`); `decision_node` and `generation_node` share `get_llm()`.

## Chat interface

From the repository root, launch the chat with the project dependencies installed:

```powershell
python -m uvicorn src.app.api:app --reload
```

Open http://127.0.0.1:8000/ in your browser. Choose a starter question on the welcome screen or write your own, then send it to run the configured agent. Use the paperclip to attach an employee feature record such as `examples/employee.json`. Conversation settings let you start fresh and clear the current employee context.
