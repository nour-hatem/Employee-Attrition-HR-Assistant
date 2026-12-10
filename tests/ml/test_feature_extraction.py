import json
from pathlib import Path

from langchain_core.messages import AIMessage

from src.agent.state import create_initial_state
from src.ml.feature_extraction import (
    extract_employee_features_with_llm,
    parse_employee_message,
    validate_extracted_features,
)


def test_full_employee_description_matches_sample_record():
    message = """The employee is 41, female, and single. She works as a Sales Executive
    in the Sales department at job level 2. Her field of study was Life Sciences,
    and her education level is recorded as 2. She rarely travels for work, works
    overtime, and her distance from home is recorded as 1.
    She has 8 years of total work experience and has worked for 8 companies.
    She's been with her current company for 6 years, in her current role for 4 years,
    and with her current manager for 5 years. Her last promotion was less than a year ago.
    Her monthly income is 5,993. The record lists her hourly rate as 94, daily rate
    as 1,102, and monthly rate as 19,479. Her last salary increase was 11%, and her
    stock option level is 0. Her recorded ratings are 4 for performance, 4 for job
    satisfaction, 3 for job involvement, 2 for work environment satisfaction, 1 for
    relationship satisfaction, and 1 for work-life balance. She had no training
    sessions last year."""
    sample = Path(__file__).resolve().parents[2] / "examples" / "employee.json"
    fixture = json.loads(sample.read_text())
    # The user's narrative explicitly gives a performance rating of 4.
    expected = {**fixture, "PerformanceRating": 4}
    assert create_initial_state(message)["employee_features"] == expected
    assert parse_employee_message(sample.read_text()) == fixture


def test_partial_profile_preserves_context_and_omits_unstated_values():
    state = create_initial_state("The employee is 42 and never works overtime.", {"Age": 41, "DailyRate": 1102})
    assert state["employee_features"] == {"Age": 42, "DailyRate": 1102, "OverTime": "No"}
    assert parse_employee_message("What is the overtime policy?") == {}


def test_natural_language_prompt_extracts_all_ten_fields():
    prompt = (
        "What is the attrition risk for a 26-year-old single female laboratory technician "
        "in Research & Development earning $2,450/month who works overtime, travels frequently, "
        "has work-life balance 1, and has 1 year at the company?"
    )
    assert parse_employee_message(prompt) == {
        "Age": 26,
        "MaritalStatus": "Single",
        "Gender": "Female",
        "JobRole": "Laboratory Technician",
        "Department": "Research & Development",
        "MonthlyIncome": 2450,
        "OverTime": "Yes",
        "BusinessTravel": "Travel_Frequently",
        "WorkLifeBalance": 1,
        "YearsAtCompany": 1,
    }


def test_false_positive_guards():
    assert parse_employee_message("Which roles are in Sales?") == {}
    assert parse_employee_message("What benefits are in Human Resources?") == {}
    assert parse_employee_message("Paste as a single line") == {}
    assert parse_employee_message("What is the overtime policy?") == {}
    assert parse_employee_message("She worked with her current manager for 5 years.") == {
        "YearsWithCurrManager": 5
    }


def test_validate_extracted_features_canonicalizes_and_rejects_invalid():
    raw = {
        "Department": "  r&d ",
        "Gender": "female",
        "JobRole": "laboratory technician",
        "MonthlyIncome": "$2,450",
        "PercentSalaryHike": "12%",
        "Age": True,
        "WorkLifeBalance": 9,
        "DistanceFromHome": 5,
        "BusinessTravel": "Always",
        "UnknownField": "foo",
        "OverTime": "Yes",
    }
    assert validate_extracted_features(raw) == {
        "Department": "Research & Development",
        "Gender": "Female",
        "JobRole": "Laboratory Technician",
        "MonthlyIncome": 2450,
        "PercentSalaryHike": 12,
        "DistanceFromHome": 5,
        "OverTime": "Yes",
    }
    assert validate_extracted_features({"Age": 15}) == {}
    assert validate_extracted_features({"Age": 26, "OverTime": "Yes"}, allowed_fields={"Age"}) == {"Age": 26}


def test_extract_employee_features_with_llm_filters_invalid_and_handles_failures():
    class _FakeExtractor:
        def __init__(self, reply=None, exc=None):
            self.reply = reply
            self.exc = exc

        def invoke(self, messages):
            if self.exc is not None:
                raise self.exc
            return self.reply

    fenced = '```json\n{"Department": "r&d", "Age": 15, "MonthlyIncome": "$2,450", "Gender": "Female", "Fake": 1}\n```'
    extracted = extract_employee_features_with_llm(
        "She works in R&D and makes $2,450/month.",
        missing_fields=["Department", "Age", "MonthlyIncome"],
        llm_factory=lambda: _FakeExtractor(reply=AIMessage(content=fenced)),
    )
    assert extracted == {"Department": "Research & Development", "MonthlyIncome": 2450}

    assert (
        extract_employee_features_with_llm(
            "Some text",
            missing_fields=["Age"],
            llm_factory=lambda: _FakeExtractor(reply=AIMessage(content="Fake grounded answer.")),
        )
        == {}
    )
    assert (
        extract_employee_features_with_llm(
            "Some text",
            missing_fields=["Age"],
            llm_factory=lambda: _FakeExtractor(exc=RuntimeError("API down")),
        )
        == {}
    )
