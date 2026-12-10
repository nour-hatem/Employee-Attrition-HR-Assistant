# Graph integration contract

This contract describes the graph owner's current defaults for the ML and agent owners. The graph owner will follow these defaults unless an owner requests a change. See [graph setup, schema, and query details](graph_db.md) for implementation and operations.

## 1. Scope

The graph stores reference knowledge only: departments, roles, benefits, training programs, policies, and retention strategies. It contains no employee data and has no `Employee` node. It never receives employee features, employee IDs, or model risk output.

## 2. For the agent owner

### Tool and response contract

The graph owner's default tool interface is:

```python
query_hr_graph(question_type: str, parameters: dict | None = None) -> dict
```

A non-empty result has this exact outer shape:

```json
{"success": true, "data": {"results": [{"entity": "...", "relationship": "...", "properties": {}}]}, "error": null}
```

An empty match is still successful:

```json
{"success": true, "data": {"results": [], "note": "No matching graph records were found."}, "error": null}
```

An error has this shape:

```json
{"success": false, "data": null, "error": {"code": "...", "message": "..."}}
```

Each result has `entity`, `relationship`, and `properties`. Results for relationships with stored properties also include a top-level `relationship_properties` object; rows without relationship properties omit this key. For example, an HRPolicy-to-RetentionStrategy `SUPPORTS` result includes `"relationship_properties": {"basis": "inferred"}`. For an HRPolicy result, `properties` carries `policy_id`, `title`, `source_file`, and `section_heading` (along with its other stored properties). The graph owner's default is that the agent builds its tool description from `list_question_types()` so the registered parameter names and descriptions stay aligned.

### Registered questions

| Question type | Parameters | Example call |
|---|---|---|
| `training_for_department` | `department` | `query_hr_graph("training_for_department", {"department": "Designers"})` |
| `training_for_role` | `job_role` | `query_hr_graph("training_for_role", {"job_role": "Designer (L2)"})` |
| `benefits_for_department` | `department` | `query_hr_graph("benefits_for_department", {"department": "Ops"})` |
| `roles_in_department` | `department` | `query_hr_graph("roles_in_department", {"department": "QA"})` |
| `policies_for_strategy` | `strategy` | `query_hr_graph("policies_for_strategy", {"strategy": "Synthetic Career Growth Support"})` |
| `retention_resources_for_department` | `department` | `query_hr_graph("retention_resources_for_department", {"department": "Customer Support"})` |
| `policies_for_department` | `department` | `query_hr_graph("policies_for_department", {"department": "Programmers"})` |
| `policy_details` | `policy_id` | `query_hr_graph("policy_details", {"policy_id": "RAG-37S-001"})` |

The graph owner's default is to accept free-text `department` and `job_role` arguments and match them case-insensitively after trimming and collapsing whitespace, against canonical names or their aliases. The graph does not extract these values from a user message.

The graph owner's default input limit is 200 characters per string parameter, measured before trimming. Only the parameter names listed for a question type are accepted; extra keys and `parameters=None` return `invalid_parameters`. `question_type=None` returns `invalid_question_type`. Unicode strings are accepted subject to the same length limit.

If `data.results` is empty, the agent must say that the graph has no match and must not invent entities. It may use other grounded sources if available, while keeping the graph's empty result clear.

### Errors and agent reactions

| Error code | Graph owner's recommended default agent reaction |
|---|---|
| `invalid_question_type` | Use a type from `list_question_types()`; do not repeat the same invalid type. |
| `invalid_parameters` | Correct the argument names or values, or ask for clarification; do not retry unchanged input. |
| `graph_unavailable` | Say the graph lookup is unavailable and answer only from other grounded sources. Retry at most once, within the agent iteration limit. |
| `query_failed` | Say the graph lookup failed; do not invent a result. A single retry is reasonable only after a transient failure is suspected. |

### ChromaDB bridge, citations, and honesty

The intended cross-store key is `policy_id`: pass an ID from a retrieved ChromaDB chunk to `policy_details` to get the matching policy node and any linked benefits or strategies. The expected registry ID format is `RAG-37S-###`. **Current integration limitation:** checked-in `src/vector_db/ingestion.py` does not read the policy registry or attach `policy_id`. The ignored local Chroma index inspected during the current audit had IDs on 122 of 186 records, covering 35 of 36 registry IDs; `RAG-37S-031` was absent. Those local IDs cannot be reproduced by the current ingestion code, so callers must not assume a retrieved chunk has one. A fresh index does not provide this bridge.

Any policy the agent mentions must carry `policy_id`, `title`, `source_file`, and `section_heading` from an HRPolicy result. The graph owner's default is that the agent cites those returned fields and does not substitute a guessed source.

The agent must describe `TrainingProgram` and `RetentionStrategy` results as synthetic sample data. When `relationship_properties.basis` is `inferred`, the agent must present the edge as an inferred association, not as a statement from the handbook. Benefits are company-wide; they must not be presented as benefits unique to a department.

## 3. For the ML owner

The graph owner's default vocabulary, exactly as stored, is grouped by source:

| Source | Department names |
|---|---|
| `handbook` | `Designers`, `Ops`, `Programmers`, `QA`, `Customer Support` |
| `ml_dataset` | `Human Resources`, `Research & Development`, `Sales` |

| Source | Department | Job role names |
|---|---|---|
| `handbook` | Designers | `Designer (L2)`, `Senior Designer (L3)`, `Lead Designer (L4)`, `Principal Designer (L5)` |
| `handbook` | Ops | `Junior SRE (L1)`, `SRE (L2)`, `Senior SRE (L3)`, `Lead SRE (L4)`, `Principal SRE (L5)` |
| `handbook` | Programmers | `Junior Programmer (L1)`, `Programmer (L2)`, `Senior Programmer (L3)`, `Lead Programmer (L4)`, `Principal Programmer (L5)` |
| `handbook` | QA | `Senior QA Tester (L3)`, `Lead QA Tester (L4)` |
| `handbook` | Customer Support | `Junior Customer Support Rep (L1)`, `Customer Support Rep (L2)`, `Senior Customer Support Rep (L3)`, `Lead Customer Support Rep (L4)`, `Principal Customer Support Rep (L5)`, `Customer Support Manager (M1)`, `Senior Customer Support Manager (M2)`, `Head of Customer Support (M3)` |
| `ml_dataset` | Human Resources | `Human Resources`, `Manager` |
| `ml_dataset` | Research & Development | `Healthcare Representative`, `Laboratory Technician`, `Manager`, `Manufacturing Director`, `Research Director`, `Research Scientist` |
| `ml_dataset` | Sales | `Manager`, `Sales Executive`, `Sales Representative` |

The dataset vocabulary is a versioned snapshot derived from the ML CSV. `Manager` is one `JobRole` node linked to all three dataset departments. Dataset departments have company-wide benefit relationships and synthetic sample training programs; they have no `GOVERNED_BY` links. Accordingly, `policies_for_department` for a dataset department returns only the company-wide benefit policies.

The graph owner's default is to keep model and dataset values unchanged and not cross-map dataset values to handbook names. If the ML owner later requests additional dataset aliases, the graph owner records them under `dataset_aliases_pending_ml_owner` in `data/graph/aliases.json`. Its exact shape is a graph label mapped to canonical graph names, each mapped to a list of dataset values:

```json
{
  "Department": {
    "<graph department name>": ["<dataset department value>"]
  },
  "JobRole": {
    "<graph job role name>": ["<dataset job role value>"]
  }
}
```

The shipped maps are empty until the ML owner provides real values. Natural language aliases already present in that file are not guesses about dataset encodings.

The graph owner asks the ML owner to provide the exact department and job-role column values and the final feature key names. These are open items below; no model or dataset change is implied by this contract.

## 4. Open items

| Item | Owner | Status | Graph owner's default meanwhile |
|---|---|---|---|
| Dataset-to-graph alias mapping | ML owner supplies the value table; graph owner records it | Pending ML values | Keep `dataset_aliases_pending_ml_owner` empty; accept only current graph names and natural aliases. |
| Which component extracts department and role from user input | Agent owner | Pending confirmation | Agent layer extracts `department` or `job_role` and passes it as free text; graph performs matching only. |
| Risk band format | ML owner | Pending ML contract | No risk band is accepted or stored by the graph. Do not infer a band from the model score. |
| Exact department and job-role column values | Graph owner | Recorded from the ML CSV snapshot | Use the source-grouped vocabulary above; do not map dataset names onto handbook nodes. |
| Final model feature key names | ML owner | Requested | Keep feature names outside the graph contract; graph tool parameters remain the registered names above. |

## 5. Policy ID rules

The graph owner's default is that `policy_id` values come only from [`docs/rag-policy-sections.json`](rag-policy-sections.json). Once published, IDs are immutable and are never edited or recreated in graph seed data; the seed loader reads the registry directly.

To request a policy ID or registry change, contact the RAG owner to update the registry, then reseed the graph. Do not hand-edit policy rows or IDs in `data/graph/`.
