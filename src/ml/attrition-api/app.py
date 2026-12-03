"""Employee attrition API.

Run:   uvicorn app:app --reload
Docs:  http://127.0.0.1:8000/docs
"""
import os
from pathlib import Path
from typing import List, Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

# Only load model files you created yourself: joblib files can execute code.
MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).parent / "mlp_model.joblib"))

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
scaler = bundle["scaler"]
encoder = bundle["encoder"]
label_encoder = bundle["label_encoder"]
FEATURES = bundle["feature_names"]
NUMERICAL = bundle["numerical_columns"]
CATEGORICAL = bundle["categorical_columns"]


class Employee(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {
            "Age": 41, "BusinessTravel": "Travel_Rarely", "DailyRate": 1102,
            "Department": "Sales", "DistanceFromHome": 1, "Education": 2,
            "EducationField": "Life Sciences", "EnvironmentSatisfaction": 2,
            "Gender": "Female", "HourlyRate": 94, "JobInvolvement": 3,
            "JobLevel": 2, "JobRole": "Sales Executive", "JobSatisfaction": 4,
            "MaritalStatus": "Single", "MonthlyIncome": 5993,
            "MonthlyRate": 19479, "NumCompaniesWorked": 8, "OverTime": "Yes",
            "PercentSalaryHike": 11, "PerformanceRating": 3,
            "RelationshipSatisfaction": 1, "StockOptionLevel": 0,
            "TotalWorkingYears": 8, "TrainingTimesLastYear": 0,
            "WorkLifeBalance": 1, "YearsAtCompany": 6, "YearsInCurrentRole": 4,
            "YearsSinceLastPromotion": 0, "YearsWithCurrManager": 5,
        }},
    )

    Age: int = Field(ge=18, le=100)
    BusinessTravel: Literal["Non-Travel", "Travel_Frequently", "Travel_Rarely"]
    DailyRate: int = Field(ge=0)
    Department: Literal["Human Resources", "Research & Development", "Sales"]
    DistanceFromHome: int = Field(ge=0)
    Education: int = Field(ge=1, le=5)
    EducationField: Literal["Human Resources", "Life Sciences", "Marketing",
                            "Medical", "Other", "Technical Degree"]
    EnvironmentSatisfaction: int = Field(ge=1, le=4)
    Gender: Literal["Female", "Male"]
    HourlyRate: int = Field(ge=0)
    JobInvolvement: int = Field(ge=1, le=4)
    JobLevel: int = Field(ge=1, le=5)
    JobRole: Literal["Healthcare Representative", "Human Resources",
                     "Laboratory Technician", "Manager",
                     "Manufacturing Director", "Research Director",
                     "Research Scientist", "Sales Executive",
                     "Sales Representative"]
    JobSatisfaction: int = Field(ge=1, le=4)
    MaritalStatus: Literal["Divorced", "Married", "Single"]
    MonthlyIncome: int = Field(ge=0)
    MonthlyRate: int = Field(ge=0)
    NumCompaniesWorked: int = Field(ge=0)
    OverTime: Literal["No", "Yes"]
    PercentSalaryHike: int = Field(ge=0, le=100)
    PerformanceRating: int = Field(ge=1, le=4)
    RelationshipSatisfaction: int = Field(ge=1, le=4)
    StockOptionLevel: int = Field(ge=0, le=3)
    TotalWorkingYears: int = Field(ge=0)
    TrainingTimesLastYear: int = Field(ge=0)
    WorkLifeBalance: int = Field(ge=1, le=4)
    YearsAtCompany: int = Field(ge=0)
    YearsInCurrentRole: int = Field(ge=0)
    YearsSinceLastPromotion: int = Field(ge=0)
    YearsWithCurrManager: int = Field(ge=0)


class Prediction(BaseModel):
    attrition: Literal["No", "Yes"]
    probability: float


def predict(employees: List[Employee]) -> List[Prediction]:
    """Apply the same preprocessing as the notebook, then run the MLP."""
    raw = pd.DataFrame([e.model_dump() for e in employees])

    numeric = pd.DataFrame(scaler.transform(raw[NUMERICAL]), columns=NUMERICAL)
    categorical = pd.DataFrame(
        encoder.transform(raw[CATEGORICAL]),
        columns=encoder.get_feature_names_out(CATEGORICAL),
    )
    X = pd.concat([numeric, categorical], axis=1)[FEATURES]

    labels = label_encoder.inverse_transform(model.predict(X))
    probabilities = model.predict_proba(X)[:, 1]
    return [Prediction(attrition=str(l), probability=round(float(p), 4))
            for l, p in zip(labels, probabilities)]


app = FastAPI(title="Employee Attrition API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_one(employee: Employee):
    return predict([employee])[0]


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(employees: List[Employee]):
    return predict(employees) if employees else []
