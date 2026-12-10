"""Parse explicitly stated employee attributes into the predictor's JSON fields."""
import json
import math
import re

from langchain_core.messages import HumanMessage, SystemMessage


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

NUMERIC_BOUNDS = {
    "Age": (18, 100),
    "DailyRate": (0, None),
    "DistanceFromHome": (0, None),
    "Education": (1, 5),
    "EnvironmentSatisfaction": (1, 4),
    "HourlyRate": (0, None),
    "JobInvolvement": (1, 4),
    "JobLevel": (1, 5),
    "JobSatisfaction": (1, 4),
    "MonthlyIncome": (0, None),
    "MonthlyRate": (0, None),
    "NumCompaniesWorked": (0, None),
    "PercentSalaryHike": (0, 100),
    "PerformanceRating": (1, 4),
    "RelationshipSatisfaction": (1, 4),
    "StockOptionLevel": (0, 3),
    "TotalWorkingYears": (0, None),
    "TrainingTimesLastYear": (0, None),
    "WorkLifeBalance": (1, 4),
    "YearsAtCompany": (0, None),
    "YearsInCurrentRole": (0, None),
    "YearsSinceLastPromotion": (0, None),
    "YearsWithCurrManager": (0, None),
}

NUMBER = r"(?P<number>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
LINK = r"\s*(?:(?:is|was|as|of|=|:)\s*|(?:is )?recorded as\s*)?\$?"
TENURE = r"(?:her |his |their |the )?"
PHRASES = {
    "Age": [rf"(?:employee is |employee aged ){NUMBER}\b", rf"{NUMBER}[- ]years?[- ]old"],
    "DistanceFromHome": [
        rf"lives?\s+{NUMBER}\s*(?:miles?|km|kilometers?)?\s+(?:from|away from)\s+(?:home|work|the office)\b",
        rf"{NUMBER}\s*(?:miles?|km)\s+from\s+(?:home|work|office)\b",
    ],
    "MonthlyIncome": [
        rf"(?:earning|earns|making|makes|paid|salary of|income of)\s*\$?{NUMBER}\s*(?:/|per |a )?(?:month|mo)\b",
        rf"\${NUMBER}\s*(?:/|per |a )(?:month|mo)\b",
        rf"\${NUMBER}\s+monthly\b",
    ],
    "PercentSalaryHike": [rf"{NUMBER}%\s*(?:salary )?(?:hike|increase|raise)\b"],
    "TotalWorkingYears": [rf"{NUMBER} years? of (?:total )?(?:work(?:ing)? )?experience"],
    "NumCompaniesWorked": [rf"worked (?:for|at) {NUMBER} companies"],
    "YearsAtCompany": [rf"{NUMBER} years? (?:at|with) {TENURE}(?:current )?company",
                       rf"(?:at|with) {TENURE}(?:current )?company for {NUMBER} years?"],
    "YearsInCurrentRole": [rf"{NUMBER} years? in {TENURE}current role", rf"in {TENURE}current role for {NUMBER} years?"],
    "YearsWithCurrManager": [rf"{NUMBER} years? with {TENURE}current manager", rf"with {TENURE}current manager for {NUMBER} years?"],
    "YearsSinceLastPromotion": [rf"{NUMBER} years? since {TENURE}last promotion", rf"last promotion was {NUMBER} years? ago"],
    "TrainingTimesLastYear": [
        rf"{NUMBER} training (?:sessions?|courses?) last year",
        rf"had {NUMBER} trainings? last year\b",
    ],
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

UNAMBIGUOUS_JOB_ROLES = [
    "Sales Executive",
    "Sales Representative",
    "Healthcare Representative",
    "Laboratory Technician",
    "Manufacturing Director",
    "Research Director",
    "Research Scientist",
]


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

    unambiguous_roles = "|".join(re.escape(role.lower()) for role in UNAMBIGUOUS_JOB_ROLES)
    for key, choices in CATEGORIES.items():
        values = "|".join(re.escape(choice.lower()) for choice in choices)
        label = re.sub(r"(?<!^)(?=[A-Z])", " ", key).lower()
        patterns = [rf"\b(?:{key.lower()}|{label})\b{LINK}(?P<value>{values})\b"]
        if key == "Department":
            patterns.extend([
                rf"\bin (?:the )?(?P<value>{values}) (?:department|team)\b",
                rf"(?<!\bare )\bin (?:the )?(?P<value>{values})\b",
            ])
        elif key == "JobRole":
            patterns.extend([
                rf"\b(?:as|is) (?:an? )?(?P<value>{values})\b",
                rf"\b(?P<value>{unambiguous_roles})\b",
            ])
        elif key == "EducationField":
            patterns.append(rf"\b(?:field of study (?:is|was)|studied|degree in) (?P<value>{values})\b")
        elif key == "Gender":
            patterns.extend([
                rf"(?:\bis |, (?:and )?|\band )(?P<value>{values})\b",
                rf"\b(?:a|an|old|single|married|divorced)\s+(?P<value>{values})\b",
                rf"\b(?P<value>{values})\b(?=\s+(?:single|married|divorced|employee|worker|staff|person|manager|{unambiguous_roles})\b)",
                rf"\b(?P<value>{values})\b(?=\s*,\s*\d)",
            ])
        elif key == "MaritalStatus":
            patterns.extend([
                rf"(?:\bis |, (?:and )?|\band )(?P<value>{values})\b",
                rf"\b(?P<value>{values})\b(?=\s+(?:female|male|man|woman|employee|worker|staff|person|\d+[- ]year|manager|{unambiguous_roles})\b)",
                rf"\b(?:old|female|male)\s+(?P<value>{values})\b",
            ])
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                fields[key] = next(choice for choice in choices if choice.lower() == match["value"])
                break

    if "Department" not in fields and re.search(r"(?<!\bare )\bin (?:the )?r&d(?: (?:department|team))?\b", text):
        fields["Department"] = "Research & Development"

    if re.search(r"\b(?:does(?:n't| not) (?:work|do)|never works|no|without) overtime\b", text):
        fields["OverTime"] = "No"
    elif re.search(r"\b(?:works|working|does|with|has) overtime\b", text):
        fields["OverTime"] = "Yes"
    for frequency, value in [("rarely", "Travel_Rarely"), ("frequently", "Travel_Frequently"), ("never", "Non-Travel")]:
        if re.search(rf"\b(?:{frequency} travels|travels {frequency})\b", text):
            fields["BusinessTravel"] = value
    if "BusinessTravel" not in fields:
        if re.search(r"\b(?:frequent(?:ly)? (?:business )?travel|travels a lot)\b", text):
            fields["BusinessTravel"] = "Travel_Frequently"
        elif re.search(r"\b(?:rare|occasional) (?:business )?travel|travels occasionally\b", text):
            fields["BusinessTravel"] = "Travel_Rarely"
        elif re.search(r"\b(?:no|non[- ])\s*(?:business )?travel|does(?:n't| not) travel\b", text):
            fields["BusinessTravel"] = "Non-Travel"
    if re.search(r"\bno training sessions last year\b", text):
        fields["TrainingTimesLastYear"] = 0
    if re.search(r"\blast promotion was less than (?:a|one|1) year ago\b", text):
        fields["YearsSinceLastPromotion"] = 0
    return fields


def validate_extracted_features(raw: dict, allowed_fields: set[str] | None = None) -> dict:
    """Validate and canonicalize extracted employee fields against the model schema."""
    if not isinstance(raw, dict):
        return {}

    validated = {}
    for key, value in raw.items():
        if allowed_fields is not None and key not in allowed_fields:
            continue
        if value is None:
            continue
        if key in CATEGORIES:
            if not isinstance(value, str):
                continue
            normalized = " ".join(value.strip().split()).lower()
            if key == "Department" and normalized == "r&d":
                validated[key] = "Research & Development"
                continue
            match = next((choice for choice in CATEGORIES[key] if choice.lower() == normalized), None)
            if match is not None:
                validated[key] = match
        elif key in NUMERIC_LABELS:
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                num = float(value)
            elif isinstance(value, str):
                cleaned = value.strip().lstrip("$").replace(",", "").rstrip("%").strip()
                if not cleaned:
                    continue
                try:
                    num = float(cleaned)
                except ValueError:
                    continue
            else:
                continue
            if not math.isfinite(num):
                continue
            low, high = NUMERIC_BOUNDS[key]
            if low is not None and num < low:
                continue
            if high is not None and num > high:
                continue
            validated[key] = int(num) if num.is_integer() else num
    return validated


def _extract_json_object(raw_text: str) -> dict | None:
    """Extract a JSON object from raw LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_employee_features_with_llm(text: str, missing_fields: list[str], llm_factory) -> dict:
    """Extract explicitly stated missing fields via LLM and validate against schema."""
    if not text or not text.strip() or not missing_fields:
        return {}
    try:
        parsed_direct = json.loads(text)
    except ValueError:
        parsed_direct = None
    if isinstance(parsed_direct, dict):
        return {}

    field_lines = []
    for field in missing_fields:
        if field in CATEGORIES:
            field_lines.append(f"- {field}: one of {CATEGORIES[field]}")
        elif field in NUMERIC_LABELS:
            low, high = NUMERIC_BOUNDS[field]
            bound_desc = f"{low} to {high}" if high is not None else f">= {low}"
            field_lines.append(f"- {field}: number ({bound_desc})")

    if not field_lines:
        return {}

    system_prompt = (
        "Extract ONLY employee attributes that are explicitly stated in the user message(s).\n"
        "Target fields:\n"
        + "\n".join(field_lines)
        + "\n\nRules:\n"
        "- Return ONLY a single valid JSON object.\n"
        "- Omit any field not explicitly stated.\n"
        "- NEVER guess, infer, estimate, or fabricate values."
    )

    try:
        reply = llm_factory().invoke([SystemMessage(system_prompt), HumanMessage(text)])
        raw_content = getattr(reply, "content", None)
        if raw_content is None:
            raw_content = getattr(reply, "text", "")
        if isinstance(raw_content, list):
            raw_content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in raw_content
            )
        if not isinstance(raw_content, str):
            return {}
        parsed = _extract_json_object(raw_content)
        if parsed is None:
            return {}
        return validate_extracted_features(parsed, allowed_fields=set(missing_fields))
    except Exception:
        return {}
