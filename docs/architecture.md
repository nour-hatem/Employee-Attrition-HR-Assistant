# GymTech Architecture — Current Repository

This document follows the current source tree. It separates the application workflow, the three backend services, and local persisted data. LangGraph is the agent orchestrator; Neo4j is the HR knowledge graph.

## 1. Overall system architecture

```mermaid
flowchart LR
    U[User]
    CLI[CLI — src/app/cli.py]
    WEB[Browser UI — static HTML/JS]
    API[FastAPI — src/app/api.py and chat router]
    STATE[AgentState]
    LG[LangGraph workflow]
    GEM[Gemini via ChatGoogleGenerativeAI]
    TOOLS[Backend tool executor]
    ML[Local MLP predictor]
    MODEL[(models/attrition_model/mlp_model.joblib)]
    RAG[Vector retriever]
    CHROMA[(Persistent ChromaDB — local directory)]
    ING[Document ingestion]
    DOCS[HR documents]
    GRAPH[Registered Cypher query layer]
    NEO[(Neo4j HR graph)]
    ASK[Clarification prompt]
    LOG[logs/agent_iterations.jsonl]

    U --> CLI
    U --> WEB --> API
    CLI --> LG
    API --> LG
    LG <--> STATE
    LG --> GEM
    GEM -->|Tool choice + arguments| LG
    LG --> TOOLS
    TOOLS --> ML --> MODEL
    TOOLS --> RAG --> CHROMA
    TOOLS --> GRAPH --> NEO
    TOOLS --> ASK
    DOCS --> ING --> CHROMA
    TOOLS --> LOG
    LG -->|Final response or question| CLI
    LG -->|Final response or question| API
```

The standalone FastAPI attrition service in `src/ml/attrition-api/app.py` is a separate interface to the same local model. The agent does not call it; the agent imports `src.ml.predict` and uses the model bundle directly. `src/app/streamlit_app.py` is currently a scaffold and is not wired to the agent.

The inspected workspace contains a local ChromaDB collection. The Neo4j server was unavailable during this audit, so the current remote/local graph contents and query execution could not be inspected live.

## 2. LangGraph agent workflow

```mermaid
flowchart TD
    S([START]) --> D[decision_node]
    D --> RD{route_after_decision}
    RD -->|Latest AI message has tool_calls| A[action_node]
    RD -->|No tool_calls| G[generation_node]
    A --> RA{route_after_action}
    RA -->|iteration_count >= 5| G
    RA -->|awaiting_user is true| E([END — return question to app])
    RA -->|Otherwise| D
    G --> F([END — return final_answer])
```

### State and nodes

`AgentState` in `src/agent/state.py` carries:

- `messages`, reduced with LangGraph's `add_messages` reducer;
- `tool_results`, accumulated with list addition;
- `iteration_count`;
- `employee_features`;
- `final_answer`; and
- `awaiting_user`.

`decision_node` calls Gemini with tool definitions and prior messages. The model proposes tool calls and arguments. It does not connect to databases or run Python model inference.

`route_after_decision` checks the latest AI message for tool calls. `action_node` executes only the first call in that response. Any additional calls are answered with a `skipped` ToolMessage. The next decision iteration may select another tool using prior results. An action increments `iteration_count`, appends one structured result to state, and writes an action record to `logs/agent_iterations.jsonl`.

`route_after_action` checks the hard-coded `MAX_ITERATIONS = 5` before checking `awaiting_user`: at five actions it routes to generation; below five, an `ask_user` action ends the invocation; otherwise it returns to decision. `MAX_AGENT_ITERATIONS` is defined in environment config but does not drive this constant.

`generation_node` passes human messages and serialized tool results to Gemini. Its prompt asks for evidence-grounded answers, source details, and limitations. This is a prompt-level constraint, not a separate factuality validator. It adds fixed responsible-use and sample-data notes to every answer.

### Tools and execution boundary

| Tool | Backend behavior |
|---|---|
| `ml_prediction` | Calls the lazy predictor wrapper with employee features from state. Gemini supplies no employee fields as tool arguments. |
| `vector_search` | Embeds the query through the collection embedding function and retrieves Chroma passages. |
| `graph_search` | Selects a registered `QUESTION_REGISTRY` entry; validates parameters; runs its fixed parameterized Cypher statement. |
| `ask_user` | Returns a question and optional field names; performs no external operation. |

No arbitrary Text-to-Cypher generation is implemented.

## 3. RAG ingestion and retrieval

```mermaid
flowchart TD
    DOC[Markdown, text, and PDF files]
    DOC --> LOAD[Load text / split Markdown headings / extract PDF pages]
    LOAD --> CHUNK[800-character chunks / 120-character overlap]
    CHUNK --> EMB[Chroma ONNX all-MiniLM-L6-v2]
    EMB --> VEC[384-dimensional embeddings]
    VEC --> DB[(Persistent ChromaDB — HNSW cosine)]
    META[Source, section/page when available, file and sample metadata] --> DB

    Q[User question] --> QEMB[Same embedding function]
    QEMB --> SEARCH[Vector nearest-neighbor query]
    DB --> SEARCH
    SEARCH --> TOP[Top-K chunks, metadata, distance]
    TOP --> TOOL[vector_search tool result]
    TOOL --> GEN[Gemini generation prompt]
    GEN --> ANSWER[App response]
```

`src/vector_db/ingestion.py` reads supported `.md`, `.markdown`, `.txt`, and `.pdf` files, chunks them, and upserts document text and metadata. `src/vector_db/retriever.py` queries the persisted collection. The Python retrieval default is `k=4`; the agent tool default is `k=3`. Chroma cosine distance is lower for more similar vectors.

### Current persisted index versus checked-in ingestion

The current workspace collection has 186 records, 384-dimensional embeddings, and chunk counts matching the 17 current supported input files. It has `policy_id` metadata on 122 records, covering 35 of 36 registry IDs. The source, section, and policy title for tagged records match the registry; `RAG-37S-031` is missing. However, the checked-in ingestion code does not read `docs/rag-policy-sections.json` or populate `policy_id`, `policy_title`, or `policy_topics`. The existing IDs are therefore not reproduced by this pipeline, and a fresh clone does not contain the ignored local index. No re-ingestion was performed during the audit.

## 4. Neo4j knowledge graph

```mermaid
flowchart LR
    D[Department]
    J[JobRole]
    B[Benefit]
    T[TrainingProgram]
    P[HRPolicy]
    R[RetentionStrategy]
    D -->|HAS_ROLE| J
    D -->|OFFERS| B
    D -->|GOVERNED_BY| P
    J -->|RECOMMENDS| T
    B -->|DEFINED_IN| P
    P -->|SUPPORTS — basis=inferred| R
    T -->|SUPPORTS| R
```

`src/graph_db/schema.py` declares six labels and seven source/target relationship definitions across six relationship types. Uniqueness constraints use department/role names and stable IDs for benefit, training, policy, and strategy nodes. `src/graph_db/seed.py` validates the JSON fixtures and policy registry, builds source-tagged dataset department/role nodes, then uses Neo4j `MERGE` writes. The seed builder currently derives 8 departments, 33 roles, 8 training programs, 36 policies, 24 benefits, 2 retention strategies, and the relationships described in its fixtures.

`src/graph_db/queries.py` contains eight fixed query templates. Inputs are validated and bound as parameters. A valid unknown entity produces success with an empty result list. `benefits_for_department` filters by the matched department but the seed intentionally links every company-wide benefit to every department. `policies_for_department` combines that department's `GOVERNED_BY` policies with global benefit policies.

### Seed-derived correctness findings

- Policy-to-strategy `SUPPORTS` links are assigned by modulo iteration through the strategy list, not by semantic matching. The edge property says `basis="inferred"`.
- Three dataset-derived synthetic training programs have no `SUPPORTS` relationship.
- One shared `Manager` job-role node is connected to Human Resources, Research & Development, and Sales. Each department-specific synthetic program is recommended by this shared node. The current `training_for_department` traversal consequently reaches all three dataset training programs for each of those three departments. This was verified by evaluating the generated seed relationships against the query's traversal; live Neo4j execution was unavailable.
- `RAG-37S-025` through `RAG-37S-028` are in the registry but have no generated `GOVERNED_BY` edges. These general career policies therefore do not appear in `policies_for_department` for dataset departments.
- The aliases include entries such as `Design`, `Operations`, `Programming`, and `Support`, but not `HR` or `R&D`.

## 5. ChromaDB and Neo4j through policy identifiers

```mermaid
flowchart LR
    DOC[HR handbook source]
    DOC --> ING[Current ingestion code]
    ING --> C[(ChromaDB chunks + embeddings + source metadata)]
    REG[Policy registry — RAG-37S IDs] --> SEED[Neo4j seed builder]
    SEED --> N[(Neo4j HRPolicy nodes + graph relationships)]
    C -. "policy_id when present in existing local records" .-> N
    C -. Checked-in ingestion does not write these IDs .-> GAP[Fresh-index integration gap]
```

The intended lookup is: retrieve a passage with `policy_id`, then pass that value to `graph_search(question_type="policy_details", parameters={"policy_id": ...})`. This works only for records that already carry a valid ID and when Neo4j is available. In the audited workspace, the local metadata is mostly consistent but incomplete; the checked-in ingestion path cannot create it. ChromaDB passages and Neo4j nodes remain different representations, even when the ID matches.

## 6. End-to-end request lifecycle

```mermaid
sequenceDiagram
    actor User
    participant App as CLI or FastAPI chat
    participant Graph as LangGraph
    participant LLM as Gemini
    participant Tool as Python tool/backend
    participant Store as ChromaDB / Neo4j / local MLP

    User->>App: Submit question and optional employee features
    App->>Graph: Initialize/resume AgentState
    Graph->>LLM: decision_node + available tools + state messages
    LLM-->>Graph: One or more proposed tool calls, or stop
    Graph->>Tool: action_node executes first call only
    Tool->>Store: Run local inference or data query
    Store-->>Tool: Prediction or retrieved records
    Tool-->>Graph: Structured result appended to state
    alt More tools needed and fewer than five actions
        Graph->>LLM: Decide using previous tool results
    else Missing user information
        Graph-->>App: End invocation with clarification prompt
        App-->>User: Ask for missing fields/clarification
        User->>App: Provide additional input
        App->>Graph: Resume saved in-process state
    else Stop or iteration limit
        Graph->>LLM: generation_node with tool-result JSON
        LLM-->>Graph: Final answer text
        Graph-->>App: final_answer and available tool evidence
        App-->>User: Display answer
    end
```

The actual `/chat` conversation registry is in process memory and expires inactive conversations after one hour. This is not durable session persistence. The API has no authentication or rate-limiting middleware in the current source.
