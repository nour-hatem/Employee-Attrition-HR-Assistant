"""Natural-language employee feature extraction and IBM HR baseline imputation."""
from __future__ import annotations

import re
from typing import Any

DEFAULT_EMPLOYEE_BASELINE: dict[str, Any] = {
    "Age": 36,
    "DailyRate": 802,
    "DistanceFromHome": 7,
    "Education": 3,
    "EnvironmentSatisfaction": 3,
    "HourlyRate": 66,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobSatisfaction": 3,
    "MonthlyIncome": 4919,
    "MonthlyRate": 14236,
    "NumCompaniesWorked": 2,
    "PercentSalaryHike": 14,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 3,
    "StockOptionLevel": 1,
    "TotalWorkingYears": 10,
    "TrainingTimesLastYear": 3,
    "WorkLifeBalance": 3,
    "YearsAtCompany": 5,
    "YearsInCurrentRole": 3,
    "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 3,
    "BusinessTravel": "Travel_Rarely",
    "Department": "Research & Development",
    "EducationField": "Life Sciences",
    "Gender": "Male",
    "JobRole": "Research Scientist",
    "MaritalStatus": "Married",
    "OverTime": "No",
}

_DEPARTMENT_DEFAULT_ROLE: dict[str, str] = {
    "Sales": "Sales Executive",
    "Human Resources": "Human Resources",
    "Research & Development": "Research Scientist",
}

_ROLE_DEFAULT_DEPARTMENT: dict[str, str] = {
    "Sales Executive": "Sales",
    "Sales Representative": "Sales",
    "Human Resources": "Human Resources",
    "Healthcare Representative": "Research & Development",
    "Laboratory Technician": "Research & Development",
    "Manufacturing Director": "Research & Development",
    "Research Director": "Research & Development",
    "Research Scientist": "Research & Development",
}

_NUMERICAL_BOUNDS: dict[str, tuple[int, int]] = {
    "Age": (18, 100),
    "DailyRate": (0, 100000),
    "DistanceFromHome": (0, 1000),
    "Education": (1, 5),
    "EnvironmentSatisfaction": (1, 4),
    "HourlyRate": (0, 10000),
    "JobInvolvement": (1, 4),
    "JobLevel": (1, 5),
    "JobSatisfaction": (1, 4),
    "MonthlyIncome": (0, 1000000),
    "MonthlyRate": (0, 1000000),
    "NumCompaniesWorked": (0, 100),
    "PercentSalaryHike": (0, 100),
    "PerformanceRating": (1, 4),
    "RelationshipSatisfaction": (1, 4),
    "StockOptionLevel": (0, 3),
    "TotalWorkingYears": (0, 80),
    "TrainingTimesLastYear": (0, 50),
    "WorkLifeBalance": (1, 4),
    "YearsAtCompany": (0, 80),
    "YearsInCurrentRole": (0, 80),
    "YearsSinceLastPromotion": (0, 80),
    "YearsWithCurrManager": (0, 80),
}

_CATEGORICAL_CANONICAL: dict[str, dict[str, str]] = {
    "BusinessTravel": {
        "non-travel": "Non-Travel",
        "non travel": "Non-Travel",
        "nontravel": "Non-Travel",
        "no travel": "Non-Travel",
        "travel_frequently": "Travel_Frequently",
        "travel frequently": "Travel_Frequently",
        "frequent travel": "Travel_Frequently",
        "frequently": "Travel_Frequently",
        "travel_rarely": "Travel_Rarely",
        "travel rarely": "Travel_Rarely",
        "rarely": "Travel_Rarely",
    },
    "Department": {
        "human resources": "Human Resources",
        "hr": "Human Resources",
        "research & development": "Research & Development",
        "research and development": "Research & Development",
        "r&d": "Research & Development",
        "sales": "Sales",
    },
    "EducationField": {
        "human resources": "Human Resources",
        "life sciences": "Life Sciences",
        "marketing": "Marketing",
        "medical": "Medical",
        "other": "Other",
        "technical degree": "Technical Degree",
        "technical": "Technical Degree",
    },
    "Gender": {
        "female": "Female",
        "woman": "Female",
        "male": "Male",
        "man": "Male",
    },
    "JobRole": {
        "healthcare representative": "Healthcare Representative",
        "human resources": "Human Resources",
        "laboratory technician": "Laboratory Technician",
        "lab technician": "Laboratory Technician",
        "lab tech": "Laboratory Technician",
        "manager": "Manager",
        "manufacturing director": "Manufacturing Director",
        "research director": "Research Director",
        "research scientist": "Research Scientist",
        "sales executive": "Sales Executive",
        "sales exec": "Sales Executive",
        "sales representative": "Sales Representative",
        "sales rep": "Sales Representative",
    },
    "MaritalStatus": {
        "divorced": "Divorced",
        "married": "Married",
        "single": "Single",
    },
    "OverTime": {
        "no": "No",
        "false": "No",
        "none": "No",
        "yes": "Yes",
        "true": "Yes",
    },
}

_CANONICAL_LOWER_TO_KEY: dict[str, str] = {
    key.lower(): key for key in DEFAULT_EMPLOYEE_BASELINE
}


def _parse_int(raw: str, bounds: tuple[int, int]) -> int | None:
    cleaned = raw.replace(",", "").strip()
    try:
        value = int(float(cleaned))
    except ValueError:
        return None
    low, high = bounds
    return max(low, min(high, value))


def _extract_explicit_key_values(text: str) -> dict[str, Any]:
    """Extract canonical 'Key: Value' or 'Key=Value' pairs."""
    extracted: dict[str, Any] = {}
    key_pattern = "|".join(re.escape(k) for k in DEFAULT_EMPLOYEE_BASELINE)
    pattern = re.compile(
        rf"\b({key_pattern})\b\s*[:=]\s*([^\n,;]+)",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(text):
        canonical_key = _CANONICAL_LOWER_TO_KEY[match.group(1).lower()]
        raw_val = match.group(2).strip().strip("\"'")
        if canonical_key in _NUMERICAL_BOUNDS:
            num_match = re.match(r"\$?\s*([0-9][0-9,]*(?:\.[0-9]+)?)", raw_val)
            if num_match:
                parsed = _parse_int(num_match.group(1), _NUMERICAL_BOUNDS[canonical_key])
                if parsed is not None:
                    extracted[canonical_key] = parsed
        else:
            lookup = _CATEGORICAL_CANONICAL[canonical_key]
            normalized = re.sub(r"\s+", " ", raw_val.lower()).strip()
            if normalized in lookup:
                extracted[canonical_key] = lookup[normalized]
    return extracted


def extract_features_from_text(text: str) -> dict[str, Any]:
    """Extract IBM HR employee attributes from natural-language text or Key: Value pairs."""
    if not text or not text.strip():
        return {}

    features = _extract_explicit_key_values(text)
    lower = text.lower()

    # Age
    if "Age" not in features:
        age_match = re.search(
            r"\b(?:age(?:\s+is|\s+of)?\s*[:=]?\s*(\d{2})|(\d{2})\s*[-\s]?(?:years?|yrs?)[-\s]?old)\b",
            lower,
        )
        if age_match:
            raw_age = age_match.group(1) or age_match.group(2)
            parsed = _parse_int(raw_age, _NUMERICAL_BOUNDS["Age"])
            if parsed is not None:
                features["Age"] = parsed

    # Gender
    if "Gender" not in features:
        if re.search(r"\b(?:female|woman)\b", lower):
            features["Gender"] = "Female"
        elif re.search(r"\b(?:male|man)\b", lower):
            features["Gender"] = "Male"

    # MaritalStatus
    if "MaritalStatus" not in features:
        if re.search(r"\bdivorced\b", lower):
            features["MaritalStatus"] = "Divorced"
        elif re.search(r"\bmarried\b", lower):
            features["MaritalStatus"] = "Married"
        elif re.search(r"\bsingle\b", lower):
            features["MaritalStatus"] = "Single"

    # OverTime (check negations before positives)
    if "OverTime" not in features:
        if re.search(
            r"\b(?:no\s+overtime|doesn'?t\s+work\s+overtime|does\s+not\s+work\s+overtime|"
            r"not\s+working\s+overtime|without\s+overtime|overtime\s*[:=]?\s*no)\b",
            lower,
        ):
            features["OverTime"] = "No"
        elif re.search(
            r"\b(?:works?\s+overtime|working\s+overtime|does\s+overtime|"
            r"with\s+overtime|frequent\s+overtime|heavy\s+overtime|overtime\s*[:=]?\s*yes)\b",
            lower,
        ):
            features["OverTime"] = "Yes"

    # BusinessTravel
    if "BusinessTravel" not in features:
        if re.search(
            r"\b(?:non[-\s]?travel|no\s+(?:business\s+)?travel|doesn'?t\s+travel|never\s+travels?)\b",
            lower,
        ):
            features["BusinessTravel"] = "Non-Travel"
        elif re.search(
            r"\b(?:travels?\s+frequently|frequent\s+(?:business\s+)?travel|travel(?:_| )frequently)\b",
            lower,
        ):
            features["BusinessTravel"] = "Travel_Frequently"
        elif re.search(
            r"\b(?:travels?\s+rarely|rarely\s+travels?|travel(?:_| )rarely)\b",
            lower,
        ):
            features["BusinessTravel"] = "Travel_Rarely"

    # EducationField (check before JobRole/Department so "human resources degree" doesn't collide)
    if "EducationField" not in features:
        if re.search(r"\btechnical\s+degree\b", lower):
            features["EducationField"] = "Technical Degree"
        elif re.search(r"\blife\s+sciences?\b", lower):
            features["EducationField"] = "Life Sciences"
        elif re.search(r"\bmedical\b", lower):
            features["EducationField"] = "Medical"
        elif re.search(r"\bmarketing\b", lower):
            features["EducationField"] = "Marketing"
        elif re.search(r"\b(?:degree|education(?:\s+field)?|major|studied)\s+(?:in\s+)?human\s+resources\b", lower):
            features["EducationField"] = "Human Resources"

    # JobRole (check specific multi-word roles before generic "manager")
    if "JobRole" not in features:
        role_patterns = [
            (r"\bhealthcare\s+representative\b", "Healthcare Representative"),
            (r"\b(?:laboratory\s+technician|lab\s+technician|lab\s+tech)\b", "Laboratory Technician"),
            (r"\bmanufacturing\s+director\b", "Manufacturing Director"),
            (r"\bresearch\s+director\b", "Research Director"),
            (r"\bresearch\s+scientist\b", "Research Scientist"),
            (r"\b(?:sales\s+executive|sales\s+exec)\b", "Sales Executive"),
            (r"\b(?:sales\s+representative|sales\s+rep)\b", "Sales Representative"),
            (r"\b(?:hr\s+(?:role|specialist|generalist)|human\s+resources\s+(?:role|specialist|rep))\b", "Human Resources"),
            (r"\bmanager\b", "Manager"),
        ]
        for pat, role in role_patterns:
            if re.search(pat, lower):
                features["JobRole"] = role
                break

    # Department
    if "Department" not in features:
        if re.search(r"\b(?:research\s*(?:&|and)\s*development|r&d)\b", lower):
            features["Department"] = "Research & Development"
        elif re.search(
            r"\b(?:human\s+resources(?:\s+department|\s+dept|\s+team)?|(?:in|from)\s+hr\b|hr\s+department)\b",
            lower,
        ):
            features["Department"] = "Human Resources"
        elif re.search(r"\bsales(?:\s+department|\s+dept|\s+team)?\b", lower):
            features["Department"] = "Sales"

    # MonthlyIncome
    if "MonthlyIncome" not in features:
        income_patterns = [
            r"(?:monthly\s+income|monthly\s+salary|salary|earns?|makes?|paid)\s*(?:is|of|:|=)?\s*\$?\s*([0-9][0-9,]{2,})",
            r"\$\s*([0-9][0-9,]{2,})\s*(?:/\s*mo(?:nth)?|per\s+month|monthly)",
        ]
        for pat in income_patterns:
            m = re.search(pat, lower)
            if m:
                parsed = _parse_int(m.group(1), _NUMERICAL_BOUNDS["MonthlyIncome"])
                if parsed is not None:
                    features["MonthlyIncome"] = parsed
                    break

    # Ratings (1-4 / 1-5) and other natural-language numeric phrases
    numeric_phrases = [
        ("WorkLifeBalance", r"\bwork[-\s]?life\s+balance\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("JobSatisfaction", r"\bjob\s+satisfaction\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("EnvironmentSatisfaction", r"\benvironment\s+satisfaction\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("RelationshipSatisfaction", r"\brelationship\s+satisfaction\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("JobInvolvement", r"\bjob\s+involvement\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("JobLevel", r"\bjob\s+level\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("Education", r"\beducation(?:\s+level)?\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("PerformanceRating", r"\bperformance\s+rating\s*(?:is|of|:|=)?\s*(\d)\b"),
        ("StockOptionLevel", r"\bstock\s+option\s+level\s*(?:is|of|:|=)?\s*(\d)\b"),
        (
            "DistanceFromHome",
            r"\b(?:distance\s+from\s+home\s*(?:is|of|:|=)?\s*(\d+)|"
            r"(\d+)\s*(?:miles?|km)\s+from\s+home|commute\s*(?:is|of|:|=)?\s*(\d+))\b",
        ),
        (
            "YearsAtCompany",
            r"\b(?:(\d+)\s+years?\s+(?:at|with)\s+(?:the\s+)?company|"
            r"tenure\s*(?:is|of|:|=)?\s*(\d+)\s*years?)\b",
        ),
        (
            "YearsInCurrentRole",
            r"\b(\d+)\s+years?\s+in\s+(?:their\s+|current\s+)?role\b",
        ),
        (
            "YearsSinceLastPromotion",
            r"\b(\d+)\s+years?\s+since\s+(?:last\s+)?promotion\b",
        ),
        (
            "YearsWithCurrManager",
            r"\b(\d+)\s+years?\s+with\s+(?:current\s+)?manager\b",
        ),
        (
            "TotalWorkingYears",
            r"\b(\d+)\s+years?\s+(?:of\s+)?(?:total\s+)?(?:work(?:ing)?\s+)?experience\b",
        ),
        (
            "NumCompaniesWorked",
            r"\bworked\s+(?:at|for)\s+(\d+)\s+(?:previous\s+)?compan(?:y|ies)\b",
        ),
        (
            "TrainingTimesLastYear",
            r"\b(\d+)\s+trainings?\s+last\s+year\b",
        ),
        (
            "PercentSalaryHike",
            r"\b(\d{1,3})\s*%?\s*(?:salary\s+hike|raise)\b",
        ),
    ]
    for field, pat in numeric_phrases:
        if field in features:
            continue
        m = re.search(pat, lower)
        if m:
            raw_num = next((g for g in m.groups() if g is not None), None)
            if raw_num is not None:
                parsed = _parse_int(raw_num, _NUMERICAL_BOUNDS[field])
                if parsed is not None:
                    features[field] = parsed

    return features


def apply_baseline_defaults(partial_features: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Fill missing IBM HR features with dataset median/mode defaults and track imputed fields."""
    provided = {k: v for k, v in partial_features.items() if v is not None}
    complete = dict(DEFAULT_EMPLOYEE_BASELINE)
    complete.update(provided)

    # Keep Department and JobRole coherent if only one was explicitly provided.
    if "Department" in provided and "JobRole" not in provided:
        complete["JobRole"] = _DEPARTMENT_DEFAULT_ROLE.get(
            provided["Department"], complete["JobRole"]
        )
    elif "JobRole" in provided and "Department" not in provided:
        inferred_dept = _ROLE_DEFAULT_DEPARTMENT.get(provided["JobRole"])
        if inferred_dept:
            complete["Department"] = inferred_dept

    imputed = [field for field in DEFAULT_EMPLOYEE_BASELINE if field not in provided]
    return complete, imputed
