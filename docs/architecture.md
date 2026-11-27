# Architecture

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

The agent must stop early when it has enough evidence and must never exceed five iterations. Tool failures are returned as structured results so the assistant can explain what remains unresolved.
