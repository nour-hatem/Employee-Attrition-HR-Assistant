# Graph test evidence

Date: 2026-12-03 UTC

Neo4j was already running; no container restart or database reset command was issued before the requested seed runs.

## Full command output

```text
$ python -m src.graph_db.seed
{
  "nodes": {
    "Benefit": 24,
    "Department": 5,
    "HRPolicy": 36,
    "JobRole": 24,
    "RetentionStrategy": 2,
    "TrainingProgram": 5
  },
  "relationships": {
    "DEFINED_IN": 24,
    "GOVERNED_BY": 8,
    "HAS_ROLE": 24,
    "OFFERS": 120,
    "RECOMMENDS": 24,
    "SUPPORTS": 36
  }
}
[exit code: 0]
$ python -m src.graph_db.seed
{
  "nodes": {
    "Benefit": 24,
    "Department": 5,
    "HRPolicy": 36,
    "JobRole": 24,
    "RetentionStrategy": 2,
    "TrainingProgram": 5
  },
  "relationships": {
    "DEFINED_IN": 24,
    "GOVERNED_BY": 8,
    "HAS_ROLE": 24,
    "OFFERS": 120,
    "RECOMMENDS": 24,
    "SUPPORTS": 36
  }
}
[exit code: 0]
$ python -m pytest -v tests/graph --cov=src/graph_db --cov-report=term-missing
============================= test session starts ==============================
platform linux -- Python 3.14.10, pytest-9.1.1, pluggy-1.6.0 -- /home/nour/py/bin/python
cachedir: .pytest_cache
rootdir: /home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project
plugins: anyio-4.14.2, langsmith-0.10.10, mock-3.15.1, cov-7.1.0
collecting ... collected 15 items

tests/graph/test_queries_integration.py::test_seed_is_idempotent_and_counts_are_stable PASSED [  6%]2026-12-03 22:46:09,313 INFO graph_tests test=tests/graph/test_queries_integration.py::test_seed_is_idempotent_and_counts_are_stable outcome=passed duration=0.122

tests/graph/test_queries_integration.py::test_governed_by_mapping_and_company_benefits PASSED [ 13%]2026-12-03 22:46:09,365 INFO graph_tests test=tests/graph/test_queries_integration.py::test_governed_by_mapping_and_company_benefits outcome=passed duration=0.051

tests/graph/test_queries_integration.py::test_policy_details_round_trip_includes_policy_benefit_and_strategy PASSED [ 20%]2026-12-03 22:46:09,372 INFO graph_tests test=tests/graph/test_queries_integration.py::test_policy_details_round_trip_includes_policy_benefit_and_strategy outcome=passed duration=0.006

tests/graph/test_queries_integration.py::test_alias_matching_is_case_insensitive_and_whitespace_normalized PASSED [ 26%]2026-12-03 22:46:09,395 INFO graph_tests test=tests/graph/test_queries_integration.py::test_alias_matching_is_case_insensitive_and_whitespace_normalized outcome=passed duration=0.021

tests/graph/test_queries_integration.py::test_empty_match_returns_success_with_note PASSED [ 33%]2026-12-03 22:46:09,401 INFO graph_tests test=tests/graph/test_queries_integration.py::test_empty_match_returns_success_with_note outcome=passed duration=0.005

tests/graph/test_queries_integration.py::test_agent_tool_import_runs_every_question_type PASSED [ 40%]2026-12-03 22:46:09,458 INFO graph_tests test=tests/graph/test_queries_integration.py::test_agent_tool_import_runs_every_question_type outcome=passed duration=0.056

tests/graph/test_queries_integration.py::test_question_type_descriptions_cover_all_eight_questions PASSED [ 46%]2026-12-03 22:46:09,459 INFO graph_tests test=tests/graph/test_queries_integration.py::test_question_type_descriptions_cover_all_eight_questions outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_registry_loads_all_authoritative_policy_ids PASSED [ 53%]2026-12-03 22:46:09,461 INFO graph_tests test=tests/graph/test_queries_unit.py::test_registry_loads_all_authoritative_policy_ids outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_registry_validation_rejects_malformed_policy_id PASSED [ 60%]2026-12-03 22:46:09,465 INFO graph_tests test=tests/graph/test_queries_unit.py::test_registry_validation_rejects_malformed_policy_id outcome=passed duration=0.001

tests/graph/test_queries_unit.py::test_seed_validation_rejects_relationships_with_missing_nodes PASSED [ 66%]2026-12-03 22:46:09,467 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_relationships_with_missing_nodes outcome=passed duration=0.002

tests/graph/test_queries_unit.py::test_unknown_question_type_returns_error PASSED [ 73%]2026-12-03 22:46:09,468 INFO graph_tests test=tests/graph/test_queries_unit.py::test_unknown_question_type_returns_error outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_missing_empty_and_wrong_parameters_return_errors PASSED [ 80%]2026-12-03 22:46:09,469 INFO graph_tests test=tests/graph/test_queries_unit.py::test_missing_empty_and_wrong_parameters_return_errors outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_parameter_object_type_is_validated PASSED [ 86%]2026-12-03 22:46:09,469 INFO graph_tests test=tests/graph/test_queries_unit.py::test_parameter_object_type_is_validated outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_connection_failure_maps_to_graph_unavailable PASSED [ 93%]2026-12-03 22:46:09,470 INFO graph_tests test=tests/graph/test_queries_unit.py::test_connection_failure_maps_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_failure_maps_to_query_failed PASSED [100%]2026-12-03 22:46:09,471 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_failure_maps_to_query_failed outcome=passed duration=0.000


================================ tests coverage ================================
_______________ coverage: platform linux, python 3.14.10-final-0 _______________

Name                         Stmts   Miss  Cover   Missing
----------------------------------------------------------
src/graph_db/__init__.py         0      0   100%
src/graph_db/connection.py      19      7    63%   22-28
src/graph_db/queries.py         62      3    95%   166, 218-219
src/graph_db/schema.py           6      0   100%
src/graph_db/seed.py           210     38    82%   43-44, 47, 53, 56, 61, 69, 73, 81-82, 88, 96, 99, 102, 110, 124, 132, 134, 142, 149, 155, 164, 167, 171, 174, 197, 224, 314-324, 328
----------------------------------------------------------
TOTAL                          297     48    84%
============================== 15 passed in 1.03s ==============================
[exit code: 0]
```

## Question type test map

| Question type | Exercising test |
|---|---|
| `training_for_department` | `test_agent_tool_import_runs_every_question_type` |
| `training_for_role` | `test_alias_matching_is_case_insensitive_and_whitespace_normalized; test_agent_tool_import_runs_every_question_type` |
| `benefits_for_department` | `test_agent_tool_import_runs_every_question_type` |
| `roles_in_department` | `test_alias_matching_is_case_insensitive_and_whitespace_normalized; test_agent_tool_import_runs_every_question_type` |
| `policies_for_strategy` | `test_agent_tool_import_runs_every_question_type` |
| `retention_resources_for_department` | `test_agent_tool_import_runs_every_question_type` |
| `policies_for_department` | `test_governed_by_mapping_and_company_benefits; test_agent_tool_import_runs_every_question_type` |
| `policy_details` | `test_policy_details_round_trip_includes_policy_benefit_and_strategy; test_agent_tool_import_runs_every_question_type` |
