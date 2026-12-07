"""Employee attrition API.

Run:   python -m uvicorn app:app --app-dir src/ml/attrition-api --reload
Docs:  http://127.0.0.1:8000/docs
"""
from typing import List, Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from src.ml.predictor import predict as predict_attrition_batch
from src.ml.predictor import predict_employee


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


class FeatureFactor(BaseModel):
    feature: str
    value: str | int | float
    impact: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class PredictionExplanation(Prediction):
    top_factors: List[FeatureFactor]
    explanation_method: str
    disclaimer: str


EXPLANATION_DISCLAIMER = (
    "Local model sensitivity only; does not establish causality or constitute an employment decision."
)


app = FastAPI(title="Employee Attrition API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict_one(employee: Employee):
    return Prediction(**predict_employee(employee.model_dump()))


@app.post("/predict/explain", response_model=PredictionExplanation)
def predict_one_explain(employee: Employee):
    result = predict_employee(employee.model_dump(), include_explanation=True)
    return PredictionExplanation(**result, disclaimer=EXPLANATION_DISCLAIMER)


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(employees: List[Employee]):
    if not employees:
        return []
    results = predict_attrition_batch([employee.model_dump() for employee in employees])
    return [Prediction(**result) for result in results]
