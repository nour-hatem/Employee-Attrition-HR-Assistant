"""Unit coverage for registry validation and query input handling."""

import json

import pytest
from neo4j.exceptions import ServiceUnavailable, SessionExpired

from src.graph_db import queries, seed
from src.graph_db.connection import GraphConnectionError
from src.graph_db.seed import SeedValidationError


def test_registry_loads_all_authoritative_policy_ids():
    rows = seed.load_registry()
    assert len(rows) == 36
    assert rows[0]["policy_id"] == "RAG-37S-001"
    assert rows[-1]["policy_id"] == "RAG-37S-036"
    assert all("synthetic" not in row for row in rows)


def test_registry_validation_rejects_malformed_policy_id(tmp_path):
    registry = json.loads(seed.REGISTRY_PATH.read_text(encoding="utf-8"))
    registry["sections"][0]["policy_id"] = "not-a-rag-policy"
    path = tmp_path / "bad-registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    with pytest.raises(SeedValidationError, match="Invalid policy ID"):
        seed.load_registry(path)


def test_seed_validation_rejects_relationships_with_missing_nodes():
    nodes, relationships = seed._build_seed_data()
    nodes["JobRole"].pop()
    with pytest.raises(SeedValidationError, match="missing node"):
        seed._validate_seed(nodes, relationships)


def test_seed_validation_rejects_missing_schema_properties():
    nodes, relationships = seed._build_seed_data()
    nodes["TrainingProgram"][0].pop("synthetic")
    with pytest.raises(SeedValidationError, match="missing synthetic"):
        seed._validate_seed(nodes, relationships)


def test_seed_validation_rejects_non_object_json_rows(monkeypatch):
    load_json = seed._load_json

    def load_with_bad_department(filename):
        if filename == "departments.json":
            return [None]
        return load_json(filename)

    monkeypatch.setattr(seed, "_load_json", load_with_bad_department)
    with pytest.raises(SeedValidationError, match="departments.json row 1 must be a JSON object"):
        seed._build_seed_data()


def test_seed_validation_rejects_normalized_alias_collisions():
    nodes, relationships = seed._build_seed_data()
    designers = next(row for row in nodes["Department"] if row["name"] == "Designers")
    designers["aliases"].append("  operations  ")
    with pytest.raises(SeedValidationError, match="Normalized alias collision in Department"):
        seed._validate_seed(nodes, relationships)


def test_dataset_aliases_are_merged_by_graph_name(monkeypatch):
    load_json = seed._load_json

    def load_with_dataset_aliases(filename):
        data = load_json(filename)
        if filename == "aliases.json":
            data["dataset_aliases_pending_ml_owner"] = {
                "Department": {"Designers": ["Dataset design team"]},
                "JobRole": {"Programmer (L2)": ["Dataset programmer"]},
            }
        return data

    monkeypatch.setattr(seed, "_load_json", load_with_dataset_aliases)
    nodes, _ = seed._build_seed_data()
    departments = {row["name"]: row for row in nodes["Department"]}
    roles = {row["name"]: row for row in nodes["JobRole"]}
    assert "Dataset design team" in departments["Designers"]["aliases"]
    assert "Dataset programmer" in roles["Programmer (L2)"]["aliases"]


def test_ml_dataset_snapshot_builds_distinct_source_tagged_nodes_and_pairs():
    vocabulary = seed._load_ml_dataset_vocabulary()
    nodes, relationships = seed._build_seed_data()

    assert vocabulary["schema_version"] == 1
    assert len(vocabulary["departments"]) == 3
    assert len(vocabulary["job_roles"]) == 9
    dataset_departments = [row for row in nodes["Department"] if row["source"] == "ml_dataset"]
    dataset_roles = [row for row in nodes["JobRole"] if row["source"] == "ml_dataset"]
    assert all(row["source"] == "handbook" for row in nodes["Department"] if row not in dataset_departments)
    assert all(row["source"] == "handbook" for row in nodes["JobRole"] if row not in dataset_roles)
    assert {row["name"] for row in dataset_departments} == set(vocabulary["departments"])
    assert {row["name"] for row in dataset_roles} == set(vocabulary["job_roles"])
    assert len(dataset_departments) == 3
    assert len(dataset_roles) == 9

    dataset_pairs = {
        (row["from"]["name"], row["to"]["name"])
        for row in relationships
        if row["type"] == "HAS_ROLE"
        and row["from"]["name"] in vocabulary["departments"]
    }
    expected_pairs = {
        (pair["department"], pair["job_role"])
        for pair in vocabulary["department_job_role_pairs"]
    }
    assert dataset_pairs == expected_pairs
    dataset_programs = [
        row for row in nodes["TrainingProgram"]
        if row["program_id"].startswith("synthetic-training:ml-dataset:")
    ]
    assert len(dataset_programs) == 3
    assert all(row["synthetic"] and row["name"].startswith("Synthetic ML Dataset Training") for row in dataset_programs)
    program_by_department = {
        row["name"].split(" — ", 1)[1]: row["program_id"]
        for row in dataset_programs
    }
    dataset_recommends = {
        (row["from"]["name"], row["to"]["program_id"])
        for row in relationships
        if row["type"] == "RECOMMENDS"
        and row["to"].get("program_id", "").startswith("synthetic-training:ml-dataset:")
    }
    expected_recommends = {
        (pair["job_role"], program_by_department[pair["department"]])
        for pair in vocabulary["department_job_role_pairs"]
    }
    assert dataset_recommends == expected_recommends
    assert not any(
        row["type"] == "GOVERNED_BY" and row["from"]["name"] in vocabulary["departments"]
        for row in relationships
    )
    aliases = seed._load_json("aliases.json")
    assert aliases["dataset_aliases_pending_ml_owner"] == {"Department": {}, "JobRole": {}}
    assert all(aliases["departments"][name] == [] for name in vocabulary["departments"])
    assert all(aliases["job_roles"][name] == [] for name in vocabulary["job_roles"])


@pytest.mark.parametrize("label", ["Department", "JobRole"])
def test_seed_validation_rejects_unknown_source(label):
    nodes, relationships = seed._build_seed_data()
    nodes[label][0]["source"] = "unknown"
    with pytest.raises(SeedValidationError, match="source.*handbook.*ml_dataset"):
        seed._validate_seed(nodes, relationships)


def test_ml_dataset_vocabulary_validation_rejects_duplicate_pairs(monkeypatch):
    load_json = seed._load_json

    def load_with_duplicate_pair(filename):
        data = load_json(filename)
        if filename == seed.ML_DATASET_VOCABULARY:
            data["department_job_role_pairs"].append(data["department_job_role_pairs"][0])
        return data

    monkeypatch.setattr(seed, "_load_json", load_with_duplicate_pair)
    with pytest.raises(SeedValidationError, match="duplicate department/job role pair"):
        seed._build_seed_data()


def test_unknown_question_type_returns_error():
    result = queries.query_hr_graph("delete_everything", {})
    assert result["success"] is False
    assert result["error"]["code"] == "invalid_question_type"


def test_missing_empty_and_wrong_parameters_return_errors():
    cases = [
        ("training_for_department", {}),
        ("training_for_department", {"department": "  "}),
        ("training_for_department", {"department": None}),
        ("training_for_department", {"department": 7}),
        ("training_for_department", {"department": ["Design"]}),
        ("training_for_department", {"department": {"name": "Design"}}),
        ("policy_details", {"policy_id": "not-a-rag-policy"}),
    ]
    for question_type, parameters in cases:
        result = queries.query_hr_graph(question_type, parameters)
        assert result["success"] is False
        assert result["error"]["code"] == "invalid_parameters"


def test_parameter_object_type_is_validated():
    result = queries.query_hr_graph("training_for_department", ["Design"])
    assert result["error"]["code"] == "invalid_parameters"


def test_none_question_and_parameters_return_explicit_errors():
    assert queries.query_hr_graph(None, {"department": "Design"})["error"]["code"] == "invalid_question_type"
    assert queries.query_hr_graph("training_for_department", None)["error"]["code"] == "invalid_parameters"


def test_long_string_and_extra_parameter_are_rejected():
    long_result = queries.query_hr_graph("training_for_department", {"department": "D" * 201})
    extra_result = queries.query_hr_graph(
        "training_for_department",
        {"department": "Design", "employee_id": "not forwarded"},
    )
    assert long_result["error"]["code"] == "invalid_parameters"
    assert extra_result["error"]["code"] == "invalid_parameters"


def test_unicode_parameter_is_normalized_and_bound(monkeypatch):
    call = {}

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, cypher, **parameters):
            call["cypher"] = cypher
            call["parameters"] = parameters
            return []

    class FakeDriver:
        def session(self, **_kwargs):
            return FakeSession()

        def close(self):
            pass

    monkeypatch.setattr(queries, "get_driver", FakeDriver)
    result = queries.query_hr_graph(
        "training_for_department",
        {"department": "  MÜNCHEN   Ops  "},
    )
    assert result["success"] is True
    assert result["data"]["results"] == []
    assert call["parameters"] == {"department": "münchen ops"}
    assert "münchen" not in call["cypher"]


def test_connection_failure_maps_to_graph_unavailable(monkeypatch):
    def fail_connection():
        raise GraphConnectionError("unreachable")

    monkeypatch.setattr(queries, "get_driver", fail_connection)
    result = queries.query_hr_graph("training_for_department", {"department": "Design"})
    assert result["success"] is False
    assert result["error"]["code"] == "graph_unavailable"


def test_query_failure_maps_to_query_failed(monkeypatch):
    class BrokenSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, *_args, **_kwargs):
            raise RuntimeError("query failed")

    class BrokenDriver:
        def session(self, **_kwargs):
            return BrokenSession()

        def close(self):
            pass

    monkeypatch.setattr(queries, "get_driver", BrokenDriver)
    result = queries.query_hr_graph("training_for_department", {"department": "Design"})
    assert result["error"]["code"] == "query_failed"


@pytest.mark.parametrize(
    ("failure_stage", "exception"),
    [
        ("session", ServiceUnavailable("service unavailable")),
        ("run", SessionExpired("session expired")),
        ("records", ServiceUnavailable("connection lost while reading")),
    ],
)
def test_query_time_connectivity_errors_map_to_graph_unavailable(monkeypatch, failure_stage, exception):
    class BrokenRecords:
        def __iter__(self):
            raise exception

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, *_args, **_kwargs):
            if failure_stage == "run":
                raise exception
            return BrokenRecords()

    class FakeDriver:
        def session(self, **_kwargs):
            if failure_stage == "session":
                raise exception
            return FakeSession()

        def close(self):
            pass

    monkeypatch.setattr(queries, "get_driver", FakeDriver)
    result = queries.query_hr_graph("training_for_department", {"department": "Design"})
    assert result["error"]["code"] == "graph_unavailable"


def test_validation_exception_is_mapped_without_escaping(monkeypatch):
    class BrokenParameters(dict):
        def get(self, *_args, **_kwargs):
            raise RuntimeError("broken mapping")

    monkeypatch.setattr(queries, "get_driver", lambda: pytest.fail("validation must precede connection"))
    result = queries.query_hr_graph("training_for_department", BrokenParameters())
    assert result["success"] is False
    assert result["error"]["code"] == "invalid_parameters"


def test_relationship_properties_are_exposed_only_for_property_bearing_results(monkeypatch):
    records = []

    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def run(self, *_args, **_kwargs):
            return records

    class FakeDriver:
        def session(self, **_kwargs):
            return FakeSession()

        def close(self):
            pass

    monkeypatch.setattr(queries, "get_driver", FakeDriver)

    records[:] = [
        {
            "entity": "Synthetic Career Growth Support",
            "relationship": "SUPPORTS",
            "properties": {"policy_id": "RAG-37S-001", "title": "Health Insurance"},
            "relationship_properties": {"basis": "inferred"},
        }
    ]
    strategy_results = queries.query_hr_graph("policies_for_strategy", {"strategy": "Career Growth"})
    assert strategy_results["data"]["results"][0]["relationship_properties"] == {"basis": "inferred"}

    records[:] = [
        {
            "entity": "Health Insurance",
            "relationship": "POLICY_DETAILS",
            "properties": {"policy_id": "RAG-37S-001", "title": "Health Insurance"},
            "relationship_properties": None,
        },
        {
            "entity": "Synthetic Career Growth Support",
            "relationship": "SUPPORTS",
            "properties": {"name": "Synthetic Career Growth Support", "synthetic": True},
            "relationship_properties": {"basis": "inferred"},
        },
    ]
    details_results = queries.query_hr_graph("policy_details", {"policy_id": "RAG-37S-001"})
    details = details_results["data"]["results"]
    assert set(details[0]) == {"entity", "relationship", "properties"}
    assert details[0]["properties"]["policy_id"] == "RAG-37S-001"
    assert details[1]["relationship_properties"] == {"basis": "inferred"}

    records[:] = [
        {
            "entity": "Junior Designer Training",
            "relationship": "RECOMMENDS",
            "properties": {"synthetic": True},
            "relationship_properties": None,
        }
    ]
    ordinary_results = queries.query_hr_graph("training_for_department", {"department": "Designers"})
    assert set(ordinary_results["data"]["results"][0]) == {"entity", "relationship", "properties"}
