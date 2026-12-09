"""Parse explicitly stated employee attributes into the predictor's JSON fields."""
import json
import re


# Each label accepts either its JSON key or its ordinary English spelling.
NUMERIC_LABELS = {
    "Age": "age|aged",
    "DailyRate": "daily rate",
    "DistanceFromHome": "distance from home",
    "Education": "education level|education",
    "EnvironmentSatisfaction": "(?:work )?environment satisfaction",
    "HourlyRate": "hourly rate",
    "JobInvolvement": "job involvement",
    "JobLevel": "job level",
    "JobSatisfaction": "job satisfaction",
    "MonthlyIncome": "monthly income|monthly salary",
    "MonthlyRate": "monthly rate",
    "NumCompaniesWorked": "number of companies worked",
    "PercentSalaryHike": "(?:last )?salary (?:increase|hike)|raise",
    "PerformanceRating": "performance(?: rating)?",
    "RelationshipSatisfaction": "relationship satisfaction",
    "StockOptionLevel": "stock option level",
    "TotalWorkingYears": "total working years",
    "TrainingTimesLastYear": "training times last year",
    "WorkLifeBalance": "work[- ]life balance",
    "YearsAtCompany": "years at (?:the )?company",
    "YearsInCurrentRole": "years in (?:the )?current role",
    "YearsSinceLastPromotion": "years since (?:the )?last promotion",
    "YearsWithCurrManager": "years with (?:the )?current manager",
}

NUMBER = r"(?P<number>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
LINK = r"\s*(?:(?:is|was|as|of|=|:)\s*|(?:is )?recorded as\s*)?\$?"
TENURE = r"(?:her |his |their |the )?"
PHRASES = {
    "Age": [rf"(?:employee is |employee aged ){NUMBER}\b", rf"{NUMBER}[- ]years?[- ]old"],
    "TotalWorkingYears": [rf"{NUMBER} years? of (?:total )?(?:work(?:ing)? )?experience"],
    "NumCompaniesWorked": [rf"worked (?:for|at) {NUMBER} companies"],
    "YearsAtCompany": [rf"{NUMBER} years? (?:at|with) {TENURE}(?:current )?company",
                       rf"with {TENURE}(?:current )?company for {NUMBER} years?"],
    "YearsInCurrentRole": [rf"{NUMBER} years? in {TENURE}current role", rf"in {TENURE}current role for {NUMBER} years?"],
    "YearsWithCurrManager": [rf"{NUMBER} years? with {TENURE}current manager", rf"with {TENURE}current manager for {NUMBER} years?"],
    "YearsSinceLastPromotion": [rf"{NUMBER} years? since {TENURE}last promotion", rf"last promotion was {NUMBER} years? ago"],
    "TrainingTimesLastYear": [rf"{NUMBER} training (?:sessions?|courses?) last year"],
}

CATEGORIES = {
    "Department": ["Sales", "Human Resources", "Research & Development"],
    "EducationField": ["Life Sciences", "Marketing", "Medical", "Technical Degree", "Human Resources", "Other"],
    "Gender": ["Female", "Male"],
    "JobRole": ["Sales Executive", "Sales Representative", "Healthcare Representative", "Laboratory Technician",
                "Manufacturing Director", "Research Director", "Research Scientist", "Human Resources", "Manager"],
    "MaritalStatus": ["Single", "Married", "Divorced"],
    "BusinessTravel": ["Travel_Rarely", "Travel_Frequently", "Non-Travel"],
    "OverTime": ["Yes", "No"],
}


def parse_employee_message(text: str) -> dict:
    """Return known fields only. Absent information stays absent for clarification."""
    try:
        record = json.loads(text)
    except ValueError:
        record = None
    if isinstance(record, dict):
        return {k: v for k, v in record.items() if k in NUMERIC_LABELS or k in CATEGORIES}

    text = " ".join(text.lower().split()).replace("’", "'")
    fields = {}
    for key, label in NUMERIC_LABELS.items():
        patterns = [rf"\b(?:{key.lower()}|{label})\b{LINK}{NUMBER}\b", *PHRASES.get(key, [])]
        if key in {"EnvironmentSatisfaction", "PerformanceRating", "JobInvolvement", "JobSatisfaction",
                   "RelationshipSatisfaction", "WorkLifeBalance"}:
            patterns.append(rf"{NUMBER} for (?:{label})\b")
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                value = match["number"].replace(",", "")
                fields[key] = float(value) if "." in value else int(value)
                break

    for key, choices in CATEGORIES.items():
        values = "|".join(re.escape(choice.lower()) for choice in choices)
        label = re.sub(r"(?<!^)(?=[A-Z])", " ", key).lower()
        patterns = [rf"\b(?:{key.lower()}|{label})\b{LINK}(?P<value>{values})\b"]
        if key == "Department":
            patterns.append(rf"\bin (?:the )?(?P<value>{values}) (?:department|team)\b")
        elif key == "JobRole":
            patterns.append(rf"\b(?:as|is) (?:an? )?(?P<value>{values})\b")
        elif key == "EducationField":
            patterns.append(rf"\b(?:field of study (?:is|was)|studied|degree in) (?P<value>{values})\b")
        elif key in {"Gender", "MaritalStatus"}:
            patterns.append(rf"(?:\bis |, (?:and )?|\band )(?P<value>{values})\b")
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                fields[key] = next(choice for choice in choices if choice.lower() == match["value"])
                break

    if re.search(r"\b(?:does(?:n't| not) work|never works) overtime\b", text):
        fields["OverTime"] = "No"
    elif re.search(r"\bworks overtime\b", text):
        fields["OverTime"] = "Yes"
    for frequency, value in [("rarely", "Travel_Rarely"), ("frequently", "Travel_Frequently"), ("never", "Non-Travel")]:
        if re.search(rf"\b(?:{frequency} travels|travels {frequency})\b", text):
            fields["BusinessTravel"] = value
    if re.search(r"\bno training sessions last year\b", text):
        fields["TrainingTimesLastYear"] = 0
    if re.search(r"\blast promotion was less than (?:a|one|1) year ago\b", text):
        fields["YearsSinceLastPromotion"] = 0
    return fields
