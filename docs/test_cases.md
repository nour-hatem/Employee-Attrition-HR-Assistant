# GymTech Manual Test Cases

These scenarios are based on questions provided for the project and the behavior implemented in the repository. They are manual end-to-end checks, not guaranteed exact-response scripts: Gemini wording and tool selection can vary. Validate grounding, selected tools, and returned data instead of matching the answer word for word.

## Before testing

From the repository root, activate the environment and ensure the needed services and data are ready:

```powershell
.venv\Scripts\Activate.ps1
docker compose up -d
python -m src.graph_db.seed
python -m src.vector_db.ingestion --input-dir data/hr_documents
```

Set a valid Gemini key in `.env` for interactive agent cases. Start the agent CLI for CLI scenarios:

```powershell
python -m src.app.cli
```

Use `exit` at the `Question:` prompt to finish. For attrition, provide a complete feature record when prompted at `JSON>`; the model requires 30 fields (23 numeric and 7 categorical). Avoid treating a model probability as an explanation or employment decision.

## Test cases

### TC-01 — Invalid employee feature

**Start command:**

```powershell
python -m src.app.cli --employee-json examples/employee_invalid.json
```

**Question:**

```text
What is this employee's attrition risk?
```

**Expected behavior:** The prediction tool returns an `invalid_features` error for `Age`, whose value in `examples/employee_invalid.json` is the string `abc`. The assistant should explain that a numeric age is required and should not report a prediction for this input.

### TC-02 — Attrition question with partial employee details

**Question:**

```text
What is the attrition risk for a 26-year-old single female laboratory technician in Research & Development earning $2,450/month who works overtime, travels frequently, has work-life balance 1, and has 1 year at the company?
```

**Expected behavior:** This does not supply all 30 model features. The agent should not fabricate the missing attributes or return a prediction as if it had a complete record. It should request the missing employee fields; provide a complete JSON record at `JSON>` to continue. Check that the answer is framed as a statistical risk signal for human review.

**Validation note:** The natural-language extractor recognizes only a supported subset of values and patterns. A phrase in the question is not guaranteed to populate every intended feature, so inspect the requested fields rather than assuming all mentioned details were parsed.

### TC-03 — Unsupported general-knowledge question

**Question:**

```text
How old is Elon Musk?
```

**Expected behavior:** The question is outside the assistant's HR corpus and graph. The agent should not invent an answer or cite an HR source as evidence. Inspect whether it stops without an HR tool call and responds that it cannot answer from its available information.

### TC-04 — Career progression and handbook retrieval

**Question:**

```text
I have a Senior QA Tester who wants to move up to Lead QA Tester—what changes are expected at the Lead level, and what training or career policies can we offer to support them?
```

**Expected behavior:** This is a combined document and structured-knowledge question. The agent may use `vector_search` for handbook title/career text and `graph_search` for QA roles, training, or policy records. The seeded handbook role list includes `Senior QA Tester (L3)` and `Lead QA Tester (L4)`. It should distinguish handbook content from synthetic graph training and cite available source metadata. Do not treat a synthetic training fixture or inferred graph relationship as an official policy.

### TC-05 — Department roles and recommended training

**Question:**

```text
What job roles exist in the Designers department, and what training programs are recommended for them?
```

**Expected behavior:** The graph path can use `roles_in_department` and `training_for_department`. The seeded Designer roles are `Designer (L2)`, `Senior Designer (L3)`, `Lead Designer (L4)`, and `Principal Designer (L5)`. The connected `Synthetic Designers Development Workshop` is synthetic sample data and should be identified as such.

### TC-06 — Sales department roles

**Question:**

```text
Which job roles are in the Sales department?
```

**Expected behavior:** The graph path should use `roles_in_department` and list only roles returned for Sales. The current dataset-derived vocabulary contains `Manager`, `Sales Executive`, and `Sales Representative` for Sales. These are sourced from the ML dataset vocabulary, not the handbook title hierarchy. If graph data is unavailable, the assistant should say the lookup could not be completed instead of inventing a result.

### TC-07 — Greeting / small talk

**Question:**

```text
how you doning
```

**Expected behavior:** A brief polite response that explains relevant assistant capabilities is appropriate. The decision prompt says not to call tools for greetings or small talk; there should be no HR data lookup.

## Review checklist

- Confirm tool names and arguments in the printed `Iteration log:` when a tool is used.
- Check that no missing employee feature, numeric score, policy, entity, or source is invented.
- Check that handbook passages are labeled as Basecamp/37signals sample content when relevant.
- Check that graph training programs and retention strategies are labeled synthetic, and inferred `SUPPORTS` edges are described as inferred.
- Check that graph benefits are presented as company-wide in this graph model.
- For attrition predictions, verify a complete input record was provided and the response calls the score a risk signal, not a causal explanation or employment decision.
