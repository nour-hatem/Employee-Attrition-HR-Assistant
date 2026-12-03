# Graph test evidence

Date: 2026-12-03 UTC

Neo4j was already running; the current container and volume were kept in place.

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
[seed run 1 exit code: 0]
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
[seed run 2 exit code: 0]
$ python -m pytest -v tests/graph --cov=src/graph_db --cov-report=term-missing
============================= test session starts ==============================
platform linux -- Python 3.14.10, pytest-9.1.1, pluggy-1.6.0 -- /home/nour/py/bin/python
rootdir: /home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project
plugins: anyio-4.14.2, langsmith-0.10.10, mock-3.15.1, cov-7.1.0
collecting ... collected 35 items

tests/graph/test_cli.py::test_list_uses_question_type_registry PASSED    [  2%]2026-12-03 23:03:48,683 INFO graph_tests test=tests/graph/test_cli.py::test_list_uses_question_type_registry outcome=passed duration=0.001

tests/graph/test_cli.py::test_arguments_are_passed_to_query_tool PASSED  [  5%]2026-12-03 23:03:48,685 INFO graph_tests test=tests/graph/test_cli.py::test_arguments_are_passed_to_query_tool outcome=passed duration=0.001

tests/graph/test_cli.py::test_malformed_arguments_print_structured_error_without_traceback PASSED [  8%]2026-12-03 23:03:48,687 INFO graph_tests test=tests/graph/test_cli.py::test_malformed_arguments_print_structured_error_without_traceback outcome=passed duration=0.000

tests/graph/test_cli.py::test_unknown_cli_option_prints_structured_error PASSED [ 11%]2026-12-03 23:03:48,688 INFO graph_tests test=tests/graph/test_cli.py::test_unknown_cli_option_prints_structured_error outcome=passed duration=0.000

tests/graph/test_cli.py::test_query_error_is_printed_and_returns_nonzero PASSED [ 14%]2026-12-03 23:03:48,689 INFO graph_tests test=tests/graph/test_cli.py::test_query_error_is_printed_and_returns_nonzero outcome=passed duration=0.000

tests/graph/test_cli.py::test_unexpected_query_exception_does_not_print_traceback PASSED [ 17%]2026-12-03 23:03:48,690 INFO graph_tests test=tests/graph/test_cli.py::test_unexpected_query_exception_does_not_print_traceback outcome=passed duration=0.000

tests/graph/test_cli.py::test_cli_executes_a_query_against_live_graph PASSED [ 20%]2026-12-03 23:03:48,780 INFO graph_tests test=tests/graph/test_cli.py::test_cli_executes_a_query_against_live_graph outcome=passed duration=0.090

tests/graph/test_queries_integration.py::test_seed_is_idempotent_and_counts_are_stable PASSED [ 22%]2026-12-03 23:03:48,970 INFO graph_tests test=tests/graph/test_queries_integration.py::test_seed_is_idempotent_and_counts_are_stable outcome=passed duration=0.075

tests/graph/test_queries_integration.py::test_failed_reset_reseed_rolls_back_existing_graph PASSED [ 25%]2026-12-03 23:03:49,097 INFO graph_tests test=tests/graph/test_queries_integration.py::test_failed_reset_reseed_rolls_back_existing_graph outcome=passed duration=0.126

tests/graph/test_queries_integration.py::test_reset_preserves_nodes_with_unrelated_labels PASSED [ 28%]2026-12-03 23:03:49,221 INFO graph_tests test=tests/graph/test_queries_integration.py::test_reset_preserves_nodes_with_unrelated_labels outcome=passed duration=0.124

tests/graph/test_queries_integration.py::test_governed_by_mapping_and_company_benefits PASSED [ 31%]2026-12-03 23:03:49,265 INFO graph_tests test=tests/graph/test_queries_integration.py::test_governed_by_mapping_and_company_benefits outcome=passed duration=0.042

tests/graph/test_queries_integration.py::test_policy_details_round_trip_includes_policy_benefit_and_strategy PASSED [ 34%]2026-12-03 23:03:49,271 INFO graph_tests test=tests/graph/test_queries_integration.py::test_policy_details_round_trip_includes_policy_benefit_and_strategy outcome=passed duration=0.005

tests/graph/test_queries_integration.py::test_alias_matching_is_case_insensitive_and_whitespace_normalized PASSED [ 37%]2026-12-03 23:03:49,290 INFO graph_tests test=tests/graph/test_queries_integration.py::test_alias_matching_is_case_insensitive_and_whitespace_normalized outcome=passed duration=0.018

tests/graph/test_queries_integration.py::test_empty_match_returns_success_with_note PASSED [ 40%]2026-12-03 23:03:49,296 INFO graph_tests test=tests/graph/test_queries_integration.py::test_empty_match_returns_success_with_note outcome=passed duration=0.005

tests/graph/test_queries_integration.py::test_agent_tool_import_runs_every_question_type PASSED [ 42%]2026-12-03 23:03:49,360 INFO graph_tests test=tests/graph/test_queries_integration.py::test_agent_tool_import_runs_every_question_type outcome=passed duration=0.062

tests/graph/test_queries_integration.py::test_question_type_descriptions_cover_all_eight_questions PASSED [ 45%]2026-12-03 23:03:49,361 INFO graph_tests test=tests/graph/test_queries_integration.py::test_question_type_descriptions_cover_all_eight_questions outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_registry_loads_all_authoritative_policy_ids PASSED [ 48%]2026-12-03 23:03:49,363 INFO graph_tests test=tests/graph/test_queries_unit.py::test_registry_loads_all_authoritative_policy_ids outcome=passed duration=0.001

tests/graph/test_queries_unit.py::test_registry_validation_rejects_malformed_policy_id PASSED [ 51%]2026-12-03 23:03:49,368 INFO graph_tests test=tests/graph/test_queries_unit.py::test_registry_validation_rejects_malformed_policy_id outcome=passed duration=0.001

tests/graph/test_queries_unit.py::test_seed_validation_rejects_relationships_with_missing_nodes PASSED [ 54%]2026-12-03 23:03:49,375 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_relationships_with_missing_nodes outcome=passed duration=0.005

tests/graph/test_queries_unit.py::test_seed_validation_rejects_missing_schema_properties PASSED [ 57%]2026-12-03 23:03:49,378 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_missing_schema_properties outcome=passed duration=0.002

tests/graph/test_queries_unit.py::test_seed_validation_rejects_non_object_json_rows PASSED [ 60%]2026-12-03 23:03:49,379 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_non_object_json_rows outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_seed_validation_rejects_normalized_alias_collisions PASSED [ 62%]2026-12-03 23:03:49,382 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_normalized_alias_collisions outcome=passed duration=0.002

tests/graph/test_queries_unit.py::test_dataset_aliases_are_merged_by_graph_name PASSED [ 65%]2026-12-03 23:03:49,387 INFO graph_tests test=tests/graph/test_queries_unit.py::test_dataset_aliases_are_merged_by_graph_name outcome=passed duration=0.004

tests/graph/test_queries_unit.py::test_unknown_question_type_returns_error PASSED [ 68%]2026-12-03 23:03:49,388 INFO graph_tests test=tests/graph/test_queries_unit.py::test_unknown_question_type_returns_error outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_missing_empty_and_wrong_parameters_return_errors PASSED [ 71%]2026-12-03 23:03:49,390 INFO graph_tests test=tests/graph/test_queries_unit.py::test_missing_empty_and_wrong_parameters_return_errors outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_parameter_object_type_is_validated PASSED [ 74%]2026-12-03 23:03:49,391 INFO graph_tests test=tests/graph/test_queries_unit.py::test_parameter_object_type_is_validated outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_none_question_and_parameters_return_explicit_errors PASSED [ 77%]2026-12-03 23:03:49,392 INFO graph_tests test=tests/graph/test_queries_unit.py::test_none_question_and_parameters_return_explicit_errors outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_long_string_and_extra_parameter_are_rejected PASSED [ 80%]2026-12-03 23:03:49,392 INFO graph_tests test=tests/graph/test_queries_unit.py::test_long_string_and_extra_parameter_are_rejected outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_unicode_parameter_is_normalized_and_bound PASSED [ 82%]2026-12-03 23:03:49,393 INFO graph_tests test=tests/graph/test_queries_unit.py::test_unicode_parameter_is_normalized_and_bound outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_connection_failure_maps_to_graph_unavailable PASSED [ 85%]2026-12-03 23:03:49,394 INFO graph_tests test=tests/graph/test_queries_unit.py::test_connection_failure_maps_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_failure_maps_to_query_failed PASSED [ 88%]2026-12-03 23:03:49,395 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_failure_maps_to_query_failed outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable[session-exception0] PASSED [ 91%]2026-12-03 23:03:49,396 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable[run-exception1] PASSED [ 94%]2026-12-03 23:03:49,397 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable[records-exception2] PASSED [ 97%]2026-12-03 23:03:49,398 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_validation_exception_is_mapped_without_escaping PASSED [100%]2026-12-03 23:03:49,399 INFO graph_tests test=tests/graph/test_queries_unit.py::test_validation_exception_is_mapped_without_escaping outcome=passed duration=0.000


================================ tests coverage ================================
_______________ coverage: platform linux, python 3.14.10-final-0 _______________

Name                         Stmts   Miss  Cover   Missing
----------------------------------------------------------
src/graph_db/__init__.py         0      0   100%
src/graph_db/cli.py             73     16    78%   30, 32, 56-60, 64-65, 69-71, 80-82, 100
src/graph_db/connection.py      19      7    63%   22-28
src/graph_db/queries.py         85      4    95%   165-166, 248-249
src/graph_db/schema.py           6      0   100%
src/graph_db/seed.py           262     49    81%   43-44, 47, 53, 56, 61, 69, 73, 81-82, 88, 94, 98, 102, 106, 114, 130, 135, 148, 154, 156, 165, 167, 175, 183, 185, 193, 199, 207, 212, 221, 224, 227, 233, 238, 243, 266, 293, 383-393, 397
----------------------------------------------------------
TOTAL                          445     76    83%
============================== 35 passed in 1.29s ==============================
[pytest exit code: 0]
```

## Question type and test map

| Question type or CLI behavior | Exercising test(s) |
|---|---|
| `training_for_department` | `test_agent_tool_import_runs_every_question_type` |
| `training_for_role` | `test_alias_matching_is_case_insensitive_and_whitespace_normalized`; `test_agent_tool_import_runs_every_question_type` |
| `benefits_for_department` | `test_agent_tool_import_runs_every_question_type` |
| `roles_in_department` | `test_cli_executes_a_query_against_live_graph`; `test_alias_matching_is_case_insensitive_and_whitespace_normalized`; `test_agent_tool_import_runs_every_question_type` |
| `policies_for_strategy` | `test_agent_tool_import_runs_every_question_type` |
| `retention_resources_for_department` | `test_agent_tool_import_runs_every_question_type` |
| `policies_for_department` | `test_governed_by_mapping_and_company_benefits`; `test_agent_tool_import_runs_every_question_type` |
| `policy_details` | `test_policy_details_round_trip_includes_policy_benefit_and_strategy`; `test_agent_tool_import_runs_every_question_type` |
| CLI listing, parsing, and structured errors | `test_list_uses_question_type_registry`; `test_arguments_are_passed_to_query_tool`; `test_malformed_arguments_print_structured_error_without_traceback`; `test_unknown_cli_option_prints_structured_error`; `test_query_error_is_printed_and_returns_nonzero`; `test_unexpected_query_exception_does_not_print_traceback` |
