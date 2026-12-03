# Neo4j HR knowledge graph

## Run Neo4j and seed the graph

The graph runs with Neo4j Community Edition on Docker Engine. From the repository root, create a local environment file, set a Neo4j password of at least eight characters, and start the service:

```bash
cp .env.example .env
# Edit .env: set NEO4J_PASSWORD; keep the Neo4j URI, username, and database values.
docker compose up -d
docker compose ps
python -m src.graph_db.seed
```

The seed command validates all inputs before writing, applies uniqueness constraints, merges rows idempotently, and prints node counts by label and relationship counts by type. Use `python -m src.graph_db.seed --reset` to delete nodes carrying this application's labels before reseeding. Other graph labels are left in place. The reset command is destructive to this application's graph data.

## Schema

`docs/rag-policy-sections.json` is the single source of truth for HRPolicy nodes and benefit sections. The seed loader reads it each time; policy rows must not be copied into `data/graph/`.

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

| Label | Properties |
|---|---|
| `Department` | `name`, `aliases` |
| `JobRole` | `name`, `aliases`, `synthetic` |
| `Benefit` | `benefit_id`, `name` |
| `TrainingProgram` | `program_id`, `name`, `level`, `synthetic` |
| `HRPolicy` | `policy_id`, `title`, `source_file`, `section_heading`, `topics`, `synthetic` |
| `RetentionStrategy` | `strategy_id`, `name`, `description`, `synthetic` |

Uniqueness constraints cover each node's stable identifier: department and role names, plus the IDs for benefits, training programs, policies, and retention strategies.

## Question types

Call `query_hr_graph(question_type, parameters)` with one of the registered question types. Results use `entity`, `relationship`, and `properties`. HRPolicy properties include `policy_id`, `title`, `source_file`, and `section_heading` so a result can be cited.

| Question type | Required parameters | Example result entities |
|---|---|---|
| `training_for_department` | `department` | `Designers` → `Synthetic Designers Development Workshop` |
| `training_for_role` | `job_role` | `Designer (L2)` → `Synthetic Designers Development Workshop` |
| `benefits_for_department` | `department` | `Ops` → `Health Insurance`, `Medical Insurance`, … |
| `roles_in_department` | `department` | `Designers` → `Designer (L2)`, `Senior Designer (L3)`, … |
| `policies_for_strategy` | `strategy` | `Synthetic Career Growth Support` → policy `RAG-37S-001` and other tagged policies |
| `retention_resources_for_department` | `department` | `Support` → benefits, synthetic training, and synthetic strategies |
| `policies_for_department` | `department` | `Designers` → career policy `RAG-37S-029` and company-wide benefit policies |
| `policy_details` | `policy_id` | `RAG-37S-001` → policy, `Health Insurance` benefit, and an inferred strategy |

For example, `query_hr_graph("policy_details", {"policy_id": "RAG-37S-001"})` returns a `POLICY_DETAILS` record for “Health Insurance”, a `DEFINED_IN` benefit record, and a `SUPPORTS` strategy record when one is linked. A policy result includes its registry ID and source section fields.

Department and role lookups compare case-insensitively after trimming and collapsing whitespace. They match the canonical name or one of the natural synonyms in `data/graph/aliases.json`. Dataset-specific aliases remain empty until the ML owner supplies mappings.

## Error codes

| Code | Meaning |
|---|---|
| `invalid_question_type` | The question type is not in the query registry. |
| `invalid_parameters` | A required parameter is missing, empty, the wrong type, or has an invalid policy ID format. |
| `graph_unavailable` | The configured Neo4j server could not be reached. |
| `query_failed` | An approved query could not be completed. |

A valid query with no matches returns success, an empty `results` list, and a short note in `data`.

## Policy IDs and ChromaDB

The registry's `policy_id` (for example `RAG-37S-001`) is the join key between retrieved passages and graph policy metadata. ChromaDB chunks should carry this ID in their metadata. After retrieval, pass the hit's ID to `query_hr_graph("policy_details", {"policy_id": policy_id})` to resolve the matching policy, benefit, and related strategy nodes. The graph validates the `RAG-37S-###` format and returns the source filename and section heading for citation. The current ChromaDB ingestion and retrieval modules are separate from this graph implementation.

## Real and synthetic data boundary

- HRPolicy rows and benefit names are loaded from the registry. Policy nodes use `synthetic=false`; benefit nodes are generated from registry sections tagged `benefits`.
- Department names and job titles come from the handbook's department title files. The job titles were read from the `titles-for-*.md` source files on `origin/main`; the graph stores the titles, not their handbook descriptions.
- Every department offers every registry benefit because benefits are company-wide in this model.
- Training programs and retention strategies are sample graph fixtures, not handbook policies. They are marked `synthetic=true`.
- HRPolicy-to-RetentionStrategy `SUPPORTS` relationships exist only for policies tagged `retention_related`. Their `basis` is `inferred`; this mapping is a graph sample, not an explicit handbook claim.
- `GOVERNED_BY` links use the registry source filename for department-specific title policies. Company-wide career sections from `making-a-career.md` are not assigned to a department.
- Natural aliases are maintained in `data/graph/aliases.json`. Dataset aliases are pending the ML owner.

## Tests

Start the Neo4j container and run:

```bash
python -m pytest -q tests/graph
```

Integration tests seed the graph, check stable counts and aliases, and run every question through `src.agent.tools`. They skip if Neo4j is unreachable. Test outcomes are written without query values or personal data to `logs/graph_tests.log` using the application's logger.

## Manual CLI

The CLI prints registered query results or errors as formatted JSON. Use `--list` to see question types and their required parameters.

```bash
python -m src.graph_db.cli --list
python -m src.graph_db.cli training_for_department --param department=Designers
```
