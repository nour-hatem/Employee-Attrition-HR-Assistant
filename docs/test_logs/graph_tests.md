# Graph test evidence

> **Historical live-service report (2026-12-04).** The counts and results below are archived evidence from that run, not current test results. See [the current audit test report](../test_report.md) for the latest collection and safe test run.

Date: 2026-12-04 UTC

Neo4j was already running; the current container and volume were kept in place.

## Seed run 1

```text
$ python -m src.graph_db.seed
{
  "nodes": {
    "Benefit": 24,
    "Department": 8,
    "HRPolicy": 36,
    "JobRole": 33,
    "RetentionStrategy": 2,
    "TrainingProgram": 8
  },
  "relationships": {
    "DEFINED_IN": 24,
    "GOVERNED_BY": 8,
    "HAS_ROLE": 35,
    "OFFERS": 192,
    "RECOMMENDS": 35,
    "SUPPORTS": 36
  }
}
[seed run 1 exit code: 0]
```

## Seed run 2

```text
$ python -m src.graph_db.seed
{
  "nodes": {
    "Benefit": 24,
    "Department": 8,
    "HRPolicy": 36,
    "JobRole": 33,
    "RetentionStrategy": 2,
    "TrainingProgram": 8
  },
  "relationships": {
    "DEFINED_IN": 24,
    "GOVERNED_BY": 8,
    "HAS_ROLE": 35,
    "OFFERS": 192,
    "RECOMMENDS": 35,
    "SUPPORTS": 36
  }
}
[seed run 2 exit code: 0]
```

## Full command output

The coverage table is included verbatim in the pytest output.

```text
$ python -m pytest -v tests/graph --cov=src/graph_db --cov-report=term-missing
============================= test session starts ==============================
platform linux -- Python 3.14.10, pytest-9.1.1, pluggy-1.6.0 -- /home/nour/py/bin/python
rootdir: /home/nour/FCAI-H/fourth year last_dance/Sem1/Data Science/project
configfile: pytest.ini
plugins: anyio-4.14.2, langsmith-0.10.10, mock-3.15.1, cov-7.1.0
collecting ... collected 45 items

tests/graph/test_cli.py::test_list_uses_question_type_registry PASSED    [  2%]2026-12-04 13:50:50,600 INFO graph_tests test=tests/graph/test_cli.py::test_list_uses_question_type_registry outcome=passed duration=0.001

tests/graph/test_cli.py::test_arguments_are_passed_to_query_tool PASSED  [  4%]2026-12-04 13:50:50,602 INFO graph_tests test=tests/graph/test_cli.py::test_arguments_are_passed_to_query_tool outcome=passed duration=0.001

tests/graph/test_cli.py::test_malformed_arguments_print_structured_error_without_traceback PASSED [  6%]2026-12-04 13:50:50,607 INFO graph_tests test=tests/graph/test_cli.py::test_malformed_arguments_print_structured_error_without_traceback outcome=passed duration=0.000

tests/graph/test_cli.py::test_unknown_cli_option_prints_structured_error PASSED [  8%]2026-12-04 13:50:50,608 INFO graph_tests test=tests/graph/test_cli.py::test_unknown_cli_option_prints_structured_error outcome=passed duration=0.000

tests/graph/test_cli.py::test_query_error_is_printed_and_returns_nonzero PASSED [ 11%]2026-12-04 13:50:50,609 INFO graph_tests test=tests/graph/test_cli.py::test_query_error_is_printed_and_returns_nonzero outcome=passed duration=0.000

tests/graph/test_cli.py::test_unexpected_query_exception_does_not_print_traceback PASSED [ 13%]2026-12-04 13:50:50,610 INFO graph_tests test=tests/graph/test_cli.py::test_unexpected_query_exception_does_not_print_traceback outcome=passed duration=0.000

tests/graph/test_cli.py::test_cli_executes_a_query_against_live_graph PASSED [ 15%]2026-12-04 13:50:50,685 INFO graph_tests test=tests/graph/test_cli.py::test_cli_executes_a_query_against_live_graph outcome=passed duration=0.074

tests/graph/test_queries_integration.py::test_seed_is_idempotent_and_counts_are_stable PASSED [ 17%]2026-12-04 13:50:50,841 INFO graph_tests test=tests/graph/test_queries_integration.py::test_seed_is_idempotent_and_counts_are_stable outcome=passed duration=0.062

tests/graph/test_queries_integration.py::test_failed_reset_reseed_rolls_back_existing_graph PASSED [ 20%]2026-12-04 13:50:50,933 INFO graph_tests test=tests/graph/test_queries_integration.py::test_failed_reset_reseed_rolls_back_existing_graph outcome=passed duration=0.092

tests/graph/test_queries_integration.py::test_reset_preserves_nodes_with_unrelated_labels PASSED [ 22%]2026-12-04 13:50:51,034 INFO graph_tests test=tests/graph/test_queries_integration.py::test_reset_preserves_nodes_with_unrelated_labels outcome=passed duration=0.099

tests/graph/test_queries_integration.py::test_governed_by_mapping_and_company_benefits PASSED [ 24%]2026-12-04 13:50:51,066 INFO graph_tests test=tests/graph/test_queries_integration.py::test_governed_by_mapping_and_company_benefits outcome=passed duration=0.031

tests/graph/test_queries_integration.py::test_policy_details_round_trip_includes_policy_benefit_and_strategy PASSED [ 26%]2026-12-04 13:50:51,071 INFO graph_tests test=tests/graph/test_queries_integration.py::test_policy_details_round_trip_includes_policy_benefit_and_strategy outcome=passed duration=0.005

tests/graph/test_queries_integration.py::test_policies_for_strategy_exposes_inferred_basis PASSED [ 28%]2026-12-04 13:50:51,077 INFO graph_tests test=tests/graph/test_queries_integration.py::test_policies_for_strategy_exposes_inferred_basis outcome=passed duration=0.005

tests/graph/test_queries_integration.py::test_retention_resources_without_edge_properties_keep_existing_shape PASSED [ 31%]2026-12-04 13:50:51,085 INFO graph_tests test=tests/graph/test_queries_integration.py::test_retention_resources_without_edge_properties_keep_existing_shape outcome=passed duration=0.006

tests/graph/test_queries_integration.py::test_training_and_benefit_queries_keep_existing_result_shape PASSED [ 33%]2026-12-04 13:50:51,098 INFO graph_tests test=tests/graph/test_queries_integration.py::test_training_and_benefit_queries_keep_existing_result_shape outcome=passed duration=0.012

tests/graph/test_queries_integration.py::test_ml_dataset_vocabulary_supports_every_question_type PASSED [ 35%]2026-12-04 13:50:51,192 INFO graph_tests test=tests/graph/test_queries_integration.py::test_ml_dataset_vocabulary_supports_every_question_type outcome=passed duration=0.094

tests/graph/test_queries_integration.py::test_dataset_department_roles_and_synthetic_training_are_shared_by_pairs PASSED [ 37%]2026-12-04 13:50:51,199 INFO graph_tests test=tests/graph/test_queries_integration.py::test_dataset_department_roles_and_synthetic_training_are_shared_by_pairs outcome=passed duration=0.006

tests/graph/test_queries_integration.py::test_alias_matching_is_case_insensitive_and_whitespace_normalized PASSED [ 40%]2026-12-04 13:50:51,213 INFO graph_tests test=tests/graph/test_queries_integration.py::test_alias_matching_is_case_insensitive_and_whitespace_normalized outcome=passed duration=0.013

tests/graph/test_queries_integration.py::test_empty_match_returns_success_with_note PASSED [ 42%]2026-12-04 13:50:51,218 INFO graph_tests test=tests/graph/test_queries_integration.py::test_empty_match_returns_success_with_note outcome=passed duration=0.004

tests/graph/test_queries_integration.py::test_agent_tool_import_runs_every_question_type XFAIL [ 44%]2026-12-04 13:50:51,247 INFO graph_tests test=tests/graph/test_queries_integration.py::test_agent_tool_import_runs_every_question_type outcome=skipped duration=0.001

tests/graph/test_queries_integration.py::test_question_type_descriptions_cover_all_eight_questions PASSED [ 46%]2026-12-04 13:50:51,248 INFO graph_tests test=tests/graph/test_queries_integration.py::test_question_type_descriptions_cover_all_eight_questions outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_registry_loads_all_authoritative_policy_ids PASSED [ 48%]2026-12-04 13:50:51,249 INFO graph_tests test=tests/graph/test_queries_unit.py::test_registry_loads_all_authoritative_policy_ids outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_registry_validation_rejects_malformed_policy_id PASSED [ 51%]2026-12-04 13:50:51,251 INFO graph_tests test=tests/graph/test_queries_unit.py::test_registry_validation_rejects_malformed_policy_id outcome=passed duration=0.001

tests/graph/test_queries_unit.py::test_seed_validation_rejects_relationships_with_missing_nodes PASSED [ 53%]2026-12-04 13:50:51,256 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_relationships_with_missing_nodes outcome=passed duration=0.004

tests/graph/test_queries_unit.py::test_seed_validation_rejects_missing_schema_properties PASSED [ 55%]2026-12-04 13:50:51,260 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_missing_schema_properties outcome=passed duration=0.003

tests/graph/test_queries_unit.py::test_seed_validation_rejects_non_object_json_rows PASSED [ 57%]2026-12-04 13:50:51,261 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_non_object_json_rows outcome=passed duration=0.001

tests/graph/test_queries_unit.py::test_seed_validation_rejects_normalized_alias_collisions PASSED [ 60%]2026-12-04 13:50:51,265 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_normalized_alias_collisions outcome=passed duration=0.003

tests/graph/test_queries_unit.py::test_dataset_aliases_are_merged_by_graph_name PASSED [ 62%]2026-12-04 13:50:51,269 INFO graph_tests test=tests/graph/test_queries_unit.py::test_dataset_aliases_are_merged_by_graph_name outcome=passed duration=0.003

tests/graph/test_queries_unit.py::test_ml_dataset_snapshot_builds_distinct_source_tagged_nodes_and_pairs PASSED [ 64%]2026-12-04 13:50:51,272 INFO graph_tests test=tests/graph/test_queries_unit.py::test_ml_dataset_snapshot_builds_distinct_source_tagged_nodes_and_pairs outcome=passed duration=0.003

tests/graph/test_queries_unit.py::test_seed_validation_rejects_unknown_source[Department] PASSED [ 66%]2026-12-04 13:50:51,276 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_unknown_source outcome=passed duration=0.003

tests/graph/test_queries_unit.py::test_seed_validation_rejects_unknown_source[JobRole] PASSED [ 68%]2026-12-04 13:50:51,280 INFO graph_tests test=tests/graph/test_queries_unit.py::test_seed_validation_rejects_unknown_source outcome=passed duration=0.003

tests/graph/test_queries_unit.py::test_ml_dataset_vocabulary_validation_rejects_duplicate_pairs PASSED [ 71%]2026-12-04 13:50:51,281 INFO graph_tests test=tests/graph/test_queries_unit.py::test_ml_dataset_vocabulary_validation_rejects_duplicate_pairs outcome=passed duration=0.001

tests/graph/test_queries_unit.py::test_unknown_question_type_returns_error PASSED [ 73%]2026-12-04 13:50:51,282 INFO graph_tests test=tests/graph/test_queries_unit.py::test_unknown_question_type_returns_error outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_missing_empty_and_wrong_parameters_return_errors PASSED [ 75%]2026-12-04 13:50:51,283 INFO graph_tests test=tests/graph/test_queries_unit.py::test_missing_empty_and_wrong_parameters_return_errors outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_parameter_object_type_is_validated PASSED [ 77%]2026-12-04 13:50:51,283 INFO graph_tests test=tests/graph/test_queries_unit.py::test_parameter_object_type_is_validated outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_none_question_and_parameters_return_explicit_errors PASSED [ 80%]2026-12-04 13:50:51,284 INFO graph_tests test=tests/graph/test_queries_unit.py::test_none_question_and_parameters_return_explicit_errors outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_long_string_and_extra_parameter_are_rejected PASSED [ 82%]2026-12-04 13:50:51,285 INFO graph_tests test=tests/graph/test_queries_unit.py::test_long_string_and_extra_parameter_are_rejected outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_unicode_parameter_is_normalized_and_bound PASSED [ 84%]2026-12-04 13:50:51,286 INFO graph_tests test=tests/graph/test_queries_unit.py::test_unicode_parameter_is_normalized_and_bound outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_connection_failure_maps_to_graph_unavailable PASSED [ 86%]2026-12-04 13:50:51,286 INFO graph_tests test=tests/graph/test_queries_unit.py::test_connection_failure_maps_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_failure_maps_to_query_failed PASSED [ 88%]2026-12-04 13:50:51,287 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_failure_maps_to_query_failed outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable[session-exception0] PASSED [ 91%]2026-12-04 13:50:51,289 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable[run-exception1] PASSED [ 93%]2026-12-04 13:50:51,290 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable[records-exception2] PASSED [ 95%]2026-12-04 13:50:51,292 INFO graph_tests test=tests/graph/test_queries_unit.py::test_query_time_connectivity_errors_map_to_graph_unavailable outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_validation_exception_is_mapped_without_escaping PASSED [ 97%]2026-12-04 13:50:51,292 INFO graph_tests test=tests/graph/test_queries_unit.py::test_validation_exception_is_mapped_without_escaping outcome=passed duration=0.000

tests/graph/test_queries_unit.py::test_relationship_properties_are_exposed_only_for_property_bearing_results PASSED [100%]2026-12-04 13:50:51,293 INFO graph_tests test=tests/graph/test_queries_unit.py::test_relationship_properties_are_exposed_only_for_property_bearing_results outcome=passed duration=0.000


================================ tests coverage ================================
_______________ coverage: platform linux, python 3.14.10-final-0 _______________

Name                         Stmts   Miss  Cover   Missing
----------------------------------------------------------
src/graph_db/__init__.py         0      0   100%
src/graph_db/cli.py             73     16    78%   30, 32, 56-60, 64-65, 69-71, 80-82, 100
src/graph_db/connection.py      19      7    63%   22-28
src/graph_db/queries.py         85      4    95%   169-170, 259-260
src/graph_db/schema.py           6      0   100%
src/graph_db/seed.py           305     56    82%   44-45, 48, 54, 57, 62, 70, 74, 82-83, 97, 101, 103, 113, 118, 129, 139, 146, 152, 156, 160, 164, 172, 188, 197, 210, 216, 218, 227, 229, 237, 245, 247, 256, 262, 270, 275, 306, 309, 312, 318, 323, 328, 351, 393, 483-493, 497
----------------------------------------------------------
TOTAL                          488     83    83%
======================== 44 passed, 1 xfailed in 1.30s =========================
[pytest exit code: 0]
```

## Question type and test map

| Question type or behavior | Exercising test(s) |
|---|---|
| `training_for_department` | `test_training_and_benefit_queries_keep_existing_result_shape`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| `training_for_role` | `test_alias_matching_is_case_insensitive_and_whitespace_normalized`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| `benefits_for_department` | `test_training_and_benefit_queries_keep_existing_result_shape`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| `roles_in_department` | `test_alias_matching_is_case_insensitive_and_whitespace_normalized`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| `policies_for_strategy` | `test_policies_for_strategy_exposes_inferred_basis`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| `retention_resources_for_department` | `test_retention_resources_without_edge_properties_keep_existing_shape`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| `policies_for_department` | `test_governed_by_mapping_and_company_benefits`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| `policy_details` | `test_policy_details_round_trip_includes_policy_benefit_and_strategy`; `test_ml_dataset_vocabulary_supports_every_question_type` |
| Dataset node and edge construction | `test_ml_dataset_snapshot_builds_distinct_source_tagged_nodes_and_pairs`; `test_dataset_department_roles_and_synthetic_training_are_shared_by_pairs` |
| Source property validation | `test_seed_validation_rejects_unknown_source[Department]`; `test_seed_validation_rejects_unknown_source[JobRole]` |
| Agent tool import | `test_agent_tool_import_runs_every_question_type` (XFAIL: upstream `src.ml.predict` break) |
| CLI listing, parsing, and structured errors | `test_list_uses_question_type_registry`; `test_arguments_are_passed_to_query_tool`; `test_malformed_arguments_print_structured_error_without_traceback`; `test_unknown_cli_option_prints_structured_error`; `test_query_error_is_printed_and_returns_nonzero`; `test_unexpected_query_exception_does_not_print_traceback` |
