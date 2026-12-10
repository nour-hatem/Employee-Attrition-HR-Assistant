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
