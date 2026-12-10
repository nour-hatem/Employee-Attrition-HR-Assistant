import json
from pathlib import Path

from src.agent.state import create_initial_state
from src.ml.feature_extraction import parse_employee_message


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
