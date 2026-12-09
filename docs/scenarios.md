# CLI Test Scenarios

Neo4j must be running (`docker compose up -d`) and the Chroma index must exist (see `README.md` Setup).

Model output varies slightly between runs, so check the tools used and the grounding, not the exact wording.

## Checklist for Every Scenario
- No invented numbers, probabilities, policy details, or source names.
- Both fixed notes appear at the end of the answer (`Responsible use:` and `Data note:`).
- `Iteration log:` is printed with the four fields (`iteration`, `action`, `tool_input`, `tool_output`).
- Type `exit` at `Question:` to leave the CLI.

## 1. Policy Question (`vector_search` only)
- **Command**: `.venv\Scripts\python.exe -m src.app.cli`
- **Question**: `What does the handbook say about paid time off and vacation?`
- **JSON>**: *(not shown)*
- **Expected tools**: `vector_search`
- **Check**: Answer summarizes handbook PTO/vacation text from tool results with no invented details.

## 2. Graph Question (`graph_search` only)
- **Command**: `.venv\Scripts\python.exe -m src.app.cli`
- **Question**: `Which job roles are in the Sales department?`
- **JSON>**: *(not shown)*
- **Expected tools**: `graph_search` (`roles_in_department`)
- **Check**: Answer lists only the Sales roles returned by Neo4j.

## 3. Two Tools (`ml_prediction` then `vector_search`)
- **Command**: `.venv\Scripts\python.exe -m src.app.cli --employee-json examples/employee.json`
- **Question**: `What is this employee's attrition risk, and what does the handbook say about overtime and work-life balance?`
- **JSON>**: *(not shown)*
- **Expected tools**: `ml_prediction`, `vector_search`
- **Check**: Answer reports attrition risk (`Yes`, `0.8753` / `87.53%`) and handbook work-hours/balance guidance.

## 4. Missing Information (`ask_user` + `JSON>` continuation)
- **Command**: `.venv\Scripts\python.exe -m src.app.cli`
- **Question**: `What is the attrition risk for this employee?`
- **JSON>** *(paste as a single line)*:
  `{"Age": 41, "BusinessTravel": "Travel_Rarely", "DailyRate": 1102, "Department": "Sales", "DistanceFromHome": 1, "Education": 2, "EducationField": "Life Sciences", "EnvironmentSatisfaction": 2, "Gender": "Female", "HourlyRate": 94, "JobInvolvement": 3, "JobLevel": 2, "JobRole": "Sales Executive", "JobSatisfaction": 4, "MaritalStatus": "Single", "MonthlyIncome": 5993, "MonthlyRate": 19479, "NumCompaniesWorked": 8, "OverTime": "Yes", "PercentSalaryHike": 11, "PerformanceRating": 3, "RelationshipSatisfaction": 1, "StockOptionLevel": 0, "TotalWorkingYears": 8, "TrainingTimesLastYear": 0, "WorkLifeBalance": 1, "YearsAtCompany": 6, "YearsInCurrentRole": 4, "YearsSinceLastPromotion": 0, "YearsWithCurrManager": 5}`
- **Expected tools**: `ml_prediction` (`missing_features`), `ask_user`, `ml_prediction`
- **Check**: CLI pauses at `JSON>`, accepts the single-line JSON, and returns attrition `Yes` and `0.8753`.

## 5. Invalid Input (`--employee-json examples/employee_invalid.json`)
- **Command**: `.venv\Scripts\python.exe -m src.app.cli --employee-json examples/employee_invalid.json`
- **Question**: `What is this employee's attrition risk?`
- **Expected tools**: `ml_prediction` (`invalid_features`)
- **Check**: The answer identifies `Age` as needing a numeric value. The CLI returns to `Question:` without requesting the entire record again.

## 6. Iteration Limit (5 actions)
- **Command**: `.venv\Scripts\python.exe -m src.app.cli --employee-json examples/employee.json`
- **Question**: `Check this employee's attrition risk, search the handbook separately for vacation, sick time, parental leave, sabbatical, and moonlighting, and check training programs for the Sales department.`
- **JSON>**: *(not shown)*
- **Expected tools**: 5 actions across `ml_prediction`, `vector_search`, `graph_search`
- **Check**: The iteration log has 5 entries and the answer includes `Note: the agent reached the limit of 5 actions.` Any outstanding requests are identified separately from this limit notice.

## 7. Two Questions in One Session (fresh state per question)
- **Command**: `.venv\Scripts\python.exe -m src.app.cli --employee-json examples/employee.json`
- **Question (1)**: `What is this employee's attrition risk, and what does the handbook say about overtime and work-life balance?`
- **Question (2)**: `What is the attrition risk for this employee?`
- **JSON>**: *(not shown)*
- **Expected tools**: Q1: `ml_prediction`, `vector_search`; Q2: `ml_prediction`
- **Check**: Answer 2 gives the attrition risk only and does not mention overtime or work-life balance as unresolved.
