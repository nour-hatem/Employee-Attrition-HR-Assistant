"""Neo4j integration coverage; skipped when no graph server is available."""

import pytest

from src.graph_db.connection import GraphConnectionError, close_driver, get_driver
from src.graph_db.queries import list_question_types, query_hr_graph
from src.graph_db.seed import seed_database

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def graph_driver():
    try:
        driver = get_driver()
    except GraphConnectionError as exc:
        pytest.skip(f"Neo4j is unreachable: {exc}")
    yield driver
    close_driver(driver)


def _query(question_type, **parameters):
    result = query_hr_graph(question_type, parameters)
    assert result["success"] is True, result
    return result["data"]["results"]


def test_seed_twice_is_idempotent(graph_driver):
    first = seed_database(graph_driver)
    second = seed_database(graph_driver)
    assert first == second
    assert first["nodes"]["Department"] >= 3
    assert first["relationships"]["HAS_ROLE"] >= 4


@pytest.mark.parametrize(
    ("question_type", "parameters", "expected"),
    [
        ("training_for_department", {"department": "Engineering"}, "Technical foundations"),
        ("training_for_role", {"job_role": "Software Engineer"}, "Technical foundations"),
        ("benefits_for_department", {"department": "Engineering"}, "Learning stipend"),
        ("roles_in_department", {"department": "Engineering"}, "Software Engineer"),
        ("policies_for_strategy", {"strategy": "Career growth"}, "Placeholder learning support policy"),
        ("retention_resources_for_department", {"department": "Engineering"}, "Career growth"),
    ],
)
def test_each_question_type_returns_expected_data(graph_driver, question_type, parameters, expected):
    seed_database(graph_driver)
    results = _query(question_type, **parameters)
    assert expected in {row["entity"] for row in results}


def test_department_and_role_aliases_match(graph_driver):
    seed_database(graph_driver)
    assert _query("roles_in_department", department="technology")
    assert _query("training_for_role", job_role="developer")


def test_empty_match_returns_success_with_note(graph_driver):
    seed_database(graph_driver)
    result = query_hr_graph("roles_in_department", {"department": "No such department"})
    assert result["success"] is True
    assert result["data"]["results"] == []
    assert result["data"]["note"]


def test_question_type_descriptions_cover_registry():
    assert len(list_question_types()) == 6
