"""Send one example employee to the running API."""
import requests

employee = {
    "Age": 41, "BusinessTravel": "Travel_Rarely", "DailyRate": 1102,
    "Department": "Sales", "DistanceFromHome": 1, "Education": 2,
    "EducationField": "Life Sciences", "EnvironmentSatisfaction": 2,
    "Gender": "Female", "HourlyRate": 94, "JobInvolvement": 3, "JobLevel": 2,
    "JobRole": "Sales Executive", "JobSatisfaction": 4,
    "MaritalStatus": "Single", "MonthlyIncome": 5993, "MonthlyRate": 19479,
    "NumCompaniesWorked": 8, "OverTime": "Yes", "PercentSalaryHike": 11,
    "PerformanceRating": 3, "RelationshipSatisfaction": 1,
    "StockOptionLevel": 0, "TotalWorkingYears": 8, "TrainingTimesLastYear": 0,
    "WorkLifeBalance": 1, "YearsAtCompany": 6, "YearsInCurrentRole": 4,
    "YearsSinceLastPromotion": 0, "YearsWithCurrManager": 5
}

response = requests.post("http://127.0.0.1:8000/predict", json=employee, timeout=10)
response.raise_for_status()
print(response.json())
