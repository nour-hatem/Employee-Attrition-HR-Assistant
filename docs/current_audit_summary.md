# GymTech Current Audit Summary

**Audit date:** 2026-12-10  
**Decision:** **Not ready for submission** against the official Natural Language Understanding project cover sheet.

The current repository demonstrates a working HR assistant prototype with an MLP attrition predictor, Chroma retrieval, registered Neo4j query templates, and a LangGraph tool workflow. However, the official brief explicitly requires LoRA fine-tuning of the selected base model. The repository uses a separately trained scikit-learn MLP for attrition and contains no verified LoRA training or adapter artifacts. Several additional data-quality, reproducibility, and live-integration gaps remain.

## A. Cover Sheet compliance

The cover sheet has eight graded criteria totaling 20 marks. Current evidence-based statuses:

| Status | Count |
|---|---:|
| PASS | 2 |
| PARTIAL | 5 |
| FAIL | 1 |
| UNVERIFIED | 0 of the eight criteria |
| NOT APPLICABLE | 0 |

The public repository criterion and structured-output demonstration have supporting repository/runtime evidence. Project framing, dataset documentation, base-model explanation, evaluation, and comparative analysis are partial. LoRA fine-tuning is absent and is the primary failing criterion. Presentation quality and any administrative submission requirements cannot be evaluated from the repository; they are tracked separately in the [complete compliance checklist](compliance_audit.md).

## B. Previously reported issues

| Historical issue | Current status |
|---|---|
| Chroma `policy_id` metadata | Partially fixed in the local persisted collection; not produced by checked-in ingestion and incomplete in current records |
| Training programs missing `SUPPORTS` | Still present for three generated programs |
| Shared Manager cross-department contamination | Still present in seed-derived query traversal |
| Missing entity aliases | Partially fixed; `HR` and `R&D` remain absent |
| Round-robin policy-to-strategy assignment | Still present for inferred policy edges |
| Missing `GOVERNED_BY` on policy IDs 025–028 | Still present in generated seed data |
| Department-specific benefit retrieval concern | No longer applies as originally described; benefit query filters department and current fixtures model these benefits as company-wide. Live DB behavior unverified. |
| ML API port mismatch | Fixed in source and verified with a local HTTP request; some older docs were stale and have been corrected |
| scikit-learn model-version mismatch | Partially fixed operationally; load/predict works with warnings, but root dependency is not pinned to artifact version |
| API session durability | Still in-memory with expiry; no durable persistence |
| API authentication and rate limiting | Still absent in inspected API implementation |
| Missing agent iteration log | Fixed; the JSONL file exists, but records are unredacted and tracked |
| Test count/report discrepancy | Current pytest count is 113 and per-file counts sum to 113; historical reports are stale |

Evidence, functions, and residual risks are listed in the [previous issues verification report](previous_issues_audit.md).

## C. New or confirmed findings

- **Cover-sheet blocker:** no LoRA fine-tuning code, adapter, or comparative LLM fine-tuning results were found.
- **ML reproducibility:** the notebook expects a CSV at the working directory root although the repository stores it under `data/ml/`; some training dependencies are not in root requirements. Encoder fitting before the split and SMOTE before cross-validation risk evaluation leakage.
- **RAG deployment mismatch:** 122 of 186 existing local Chroma records have `policy_id` metadata, but checked-in ingestion does not create it. The persisted DB is ignored/untracked and absent in a fresh clone.
- **Graph data issues:** generated cyclic policy-to-strategy links, missing graph edges, and shared-role traversal can return unrelated programs. Live Neo4j data could not be inspected because the service was unavailable.
- **Testing gap:** 96 non-integration tests passed and 2 skipped; 15 graph integration tests were deselected to avoid fixtures that reset/reseed a database. The app `/chat` route and a successful live cross-store multi-tool flow lack verified coverage.
- **Live agent evidence:** a fresh Gemini question executed `vector_search` successfully, then attempted `graph_search`; Neo4j was unavailable. The agent generated a final response with sources/notes. This verifies iteration and failure handling, but does not validate a successful cross-store answer or factual accuracy.
- **Operational/security limitations:** API chat state is in memory; authentication and rate limiting were not found. The tracked agent log records tool inputs and outputs without redaction.
- **Model compatibility:** artifact metadata records scikit-learn 1.6.1; current root runtime uses 1.9.0. The tested prediction succeeded with compatibility warnings.

## D. Prioritized remaining work

### Critical

- Implement and evaluate the required LoRA fine-tuning of the chosen base LLM, with reproducible artifacts and before/after comparative results, if the course requirement is unchanged.

### High

- Replace arbitrary policy-to-strategy edges with validated source-backed mappings; connect or intentionally exclude the generated programs with documented reasons.
- Correct the shared Manager training traversal so department-specific results cannot bleed across departments.
- Make `policy_id` generation part of the checked-in ingestion pipeline and verify a fresh index against the policy registry and Neo4j IDs.
- Resolve model artifact/dependency version compatibility and make the training workflow reproducible from a clean checkout.
- Run graph integration tests and full agent scenarios against an explicitly disposable Neo4j instance after protecting non-test data.

### Medium

- Add explicit `HR` and `R&D` aliases and tests for normalization, ambiguity, and unknown entities.
- Add `/chat` and multi-tool integration tests, including tool errors, iteration limits, and human-loop resume.
- Add log redaction/retention controls and make session persistence behavior explicit for deployment.
- Expand API security controls before exposing the service beyond a trusted local environment.

### Low

- Align historical documentation and reports with current commands and clearly mark archived results. The ML API command in `docs/run_components.md` has been corrected to port 8000; it shares that default with the main API, so run one at a time or override a port.
- Record the dataset source and preprocessing decisions in the project presentation/report with citations and clear limitations.

## E. Submission readiness

**Not ready for submission** based on the official cover sheet: the required LoRA fine-tuning criterion is not implemented, and evaluation/comparative evidence is for an MLP attrition model rather than a fine-tuned base LLM. Separately, the application is not fully operationally verified because Neo4j was unavailable and live graph integration tests were intentionally not run. The successful test subset and independent ML/Chroma checks are documented in the [test report](test_report.md); the full criterion-by-criterion evidence is in the [compliance report](compliance_audit.md).

## Scope and confidence

Source, test, config, docs, scripts, model metadata, fixtures, and read-only local Chroma artifacts were inspected. No source code or runtime configuration was modified, and no database was seeded, reset, or changed. Neo4j-dependent claims about current live database contents remain unverified; generated fixture/seed behavior was inspected independently. Existing audit artifacts are available in the [architecture documentation](architecture.md), [compliance checklist](compliance_audit.md), and [previous issues report](previous_issues_audit.md).
