"""Neo4j integration coverage; skipped when no graph server is available."""

import pytest

from src.graph_db.connection import GraphConnectionError, close_driver, get_driver
from src.graph_db.queries import list_question_types, query_hr_graph
from src.graph_db import seed as seed_module
from src.graph_db.seed import _counts, seed_database
from src.utils import config

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def graph_driver():
    try:
        driver = get_driver()
    except GraphConnectionError as exc:
        pytest.skip(f"Neo4j is unreachable: {exc}")
    yield driver
    close_driver(driver)


@pytest.fixture(scope="module")
def seeded_graph(graph_driver):
    return seed_database(graph_driver, reset=True)


def _query(question_type, **parameters):
    result = query_hr_graph(question_type, parameters)
    assert result["success"] is True, result
    return result["data"]["results"]


def test_seed_is_idempotent_and_counts_are_stable(graph_driver, seeded_graph):
    second = seed_database(graph_driver)
    assert second == seeded_graph
    assert second["nodes"] == {
        "Department": 5,
        "JobRole": 24,
        "Benefit": 24,
        "TrainingProgram": 5,
        "HRPolicy": 36,
        "RetentionStrategy": 2,
    }
    assert second["relationships"]["OFFERS"] == 120
    assert second["relationships"]["DEFINED_IN"] == 24


def test_failed_reset_reseed_rolls_back_existing_graph(graph_driver, seeded_graph, monkeypatch):
    before = _counts(graph_driver)
    merge_relationships = seed_module._merge_relationships

    def fail_after_relationship_writes(tx, relationships):
        merge_relationships(tx, relationships)
        raise RuntimeError("forced transaction failure")

    monkeypatch.setattr(seed_module, "_merge_relationships", fail_after_relationship_writes)
    with pytest.raises(RuntimeError, match="forced transaction failure"):
        seed_database(graph_driver, reset=True)

    assert _counts(graph_driver) == before


def test_reset_preserves_nodes_with_unrelated_labels(graph_driver, seeded_graph):
    marker = "graph-reset-preserve-test"
    with graph_driver.session(database=config.NEO4J_DATABASE) as session:
        session.run(
            "CREATE (:GraphResetTest {marker: $marker})",
            marker=marker,
        ).consume()
    try:
        seed_database(graph_driver, reset=True)
        with graph_driver.session(database=config.NEO4J_DATABASE) as session:
            record = session.run(
                "MATCH (n:GraphResetTest {marker: $marker}) RETURN count(n) AS count",
                marker=marker,
            ).single()
        assert record["count"] == 1
    finally:
        with graph_driver.session(database=config.NEO4J_DATABASE) as session:
            session.run(
                "MATCH (n:GraphResetTest {marker: $marker}) DETACH DELETE n",
                marker=marker,
            ).consume()


def test_governed_by_mapping_and_company_benefits(seeded_graph):
    expected = {
        "Design": {"RAG-37S-029"},
        "Ops": {"RAG-37S-030"},
        "Programming": {"RAG-37S-031", "RAG-37S-032", "RAG-37S-033"},
        "QA": {"RAG-37S-034"},
        "Support": {"RAG-37S-035", "RAG-37S-036"},
    }
    for department, career_ids in expected.items():
        records = _query("policies_for_department", department=f"  {department.upper()}   ")
        returned_ids = {row["properties"]["policy_id"] for row in records}
        assert career_ids <= returned_ids
        assert {f"RAG-37S-{index:03d}" for index in range(1, 25)} <= returned_ids


def test_policy_details_round_trip_includes_policy_benefit_and_strategy(seeded_graph):
    records = _query("policy_details", policy_id=" RAG-37S-001 ")
    policy = next(row for row in records if row["relationship"] == "POLICY_DETAILS")
    assert policy["properties"]["policy_id"] == "RAG-37S-001"
    assert policy["properties"]["source_file"].endswith("benefits-and-perks.md")
    assert policy["properties"]["section_heading"] == "Health Insurance"
    assert any(row["relationship"] == "DEFINED_IN" and row["entity"] == "Health Insurance" for row in records)
    strategy = next(row for row in records if row["relationship"] == "SUPPORTS")
    assert strategy["properties"]["synthetic"] is True
    assert strategy["relationship_properties"] == {"basis": "inferred"}
    assert set(policy) == {"entity", "relationship", "properties"}
    benefit = next(row for row in records if row["relationship"] == "DEFINED_IN")
    assert set(benefit) == {"entity", "relationship", "properties"}


def test_policies_for_strategy_exposes_inferred_basis(seeded_graph):
    records = _query("policies_for_strategy", strategy="Synthetic Career Growth Support")
    assert records
    assert all(row["relationship"] == "SUPPORTS" for row in records)
    assert all(row["relationship_properties"] == {"basis": "inferred"} for row in records)
    assert all({"policy_id", "title", "source_file", "section_heading"} <= row["properties"].keys() for row in records)


def test_retention_resources_without_edge_properties_keep_existing_shape(seeded_graph):
    records = _query("retention_resources_for_department", department="Support")
    assert records
    assert all(set(row) == {"entity", "relationship", "properties"} for row in records)


def test_training_and_benefit_queries_keep_existing_result_shape(seeded_graph):
    training = _query("training_for_department", department="Designers")
    benefits = _query("benefits_for_department", department="Ops")
    assert training and benefits
    assert all(set(row) == {"entity", "relationship", "properties"} for row in training + benefits)


def test_alias_matching_is_case_insensitive_and_whitespace_normalized(seeded_graph):
    assert _query("roles_in_department", department="  dEsIgN ")
    assert _query("roles_in_department", department="   CUSTOMER    SUPPORT ")
    assert _query("training_for_role", job_role="  DEVELOPERs ")


def test_empty_match_returns_success_with_note(seeded_graph):
    result = query_hr_graph("roles_in_department", {"department": "No such department"})
    assert result["success"] is True
    assert result["data"]["results"] == []
    assert result["data"]["note"]


def test_agent_tool_import_runs_every_question_type(seeded_graph):
    try:
        from src.agent.tools import query_hr_graph as agent_query_hr_graph
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("src.ml"):
            pytest.xfail(f"upstream break: src.agent.tools imports removed {exc.name}")
        raise

    examples = {
        "training_for_department": {"department": "Designers"},
        "training_for_role": {"job_role": "Designer (L2)"},
        "benefits_for_department": {"department": "Ops"},
        "roles_in_department": {"department": "QA"},
        "policies_for_strategy": {"strategy": "Synthetic Career Growth Support"},
        "retention_resources_for_department": {"department": "Support"},
        "policies_for_department": {"department": "Programmers"},
        "policy_details": {"policy_id": "RAG-37S-001"},
    }
    assert set(examples) == set(list_question_types())
    for question_type, parameters in examples.items():
        result = agent_query_hr_graph(question_type, parameters)
        assert result["success"] is True, question_type
        assert result["data"]["results"], question_type


def test_question_type_descriptions_cover_all_eight_questions():
    assert len(list_question_types()) == 8
