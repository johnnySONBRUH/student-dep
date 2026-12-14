import os
import py_compile

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder

from utils import get_shap, load_models


def check_cols(dataset):
    mapp = {
        "health": [
            "Age",
            "Gender",
            "Heart_Rate",
            "Blood_Pressure_Systolic",
            "Blood_Pressure_Diastolic",
            "Stress_Level_Self_Report",
            "Physical_Activity",
            "Sleep_Quality",
            "Mood",
            "Study_Hours",
            "Project_Hours",
        ],
        "stress": [
            "anxiety_level",
            "self_esteem",
            "mental_health_history",
            "headache",
            "sleep_quality",
            "breathing_problem",
            "noise_level",
            "living_conditions",
            "safety",
            "basic_needs",
            "academic_performance",
            "study_load",
            "teacher_student_relationship",
            "future_career_concerns",
            "social_support",
            "peer_pressure",
            "extracurricular_activities",
            "bullying",
        ],
        "depression": [
            "Gender",
            "Age",
            "Academic Pressure",
            "Study Satisfaction",
            "Sleep Duration",
            "Dietary Habits",
            "Have you ever had suicidal thoughts ?",
            "Study Hours",
            "Financial Stress",
            "Family History of Mental Illness",
        ],
    }
    if dataset == "depression":
        data = pd.read_csv("Depression Student Dataset.csv", index_col=False)
        data["Family History of Mental Illness"] = data[
            "Family History of Mental Illness"
        ].map({"Yes": 1, "No": 0})
        data["Have you ever had suicidal thoughts ?"] = data[
            "Have you ever had suicidal thoughts ?"
        ].map({"Yes": 1, "No": 0})
        gender = ["Female", "Male"]
        sleep = ["5-6 hours", "Less than 5 hours", "More than 8 hours", "7-8 hours"]
        diet = ["Unhealthy", "Moderate", "Healthy"]
        col_order_cat = ["Gender", "Sleep Duration", "Dietary Habits"]
        oe = OrdinalEncoder(categories=[gender, sleep, diet])
        data[col_order_cat] = oe.fit_transform(data[col_order_cat])
        data["Depression"] = data["Depression"].map({"Yes": 1, "No": 0})
        x, y = data, data["Depression"]
        x = x.drop(columns=["Depression"])
        cols = list(x.columns)
    elif dataset == "stress":
        data = pd.read_csv("StressLevelDataset.csv", index_col=False)
        x, y = data, data["stress_level"]
        x = x.drop(columns=["depression", "stress_level", "blood_pressure"])
        cols = list(x.columns)
    elif dataset == "health":
        data = pd.read_csv("student_health_data.csv", index_col=False)
        data["Gender"] = data["Gender"].map({"F": 0, "M": 1})
        col_order = ["Physical_Activity", "Sleep_Quality", "Mood", "Health_Risk_Level"]
        phys = ["Low", "Moderate", "High"]
        sleep = ["Poor", "Moderate", "Good"]
        mood = ["Stressed", "Neutral", "Happy"]
        risk = ["Low", "Moderate", "High"]
        oe = OrdinalEncoder(categories=[phys, sleep, mood, risk])
        data[col_order] = oe.fit_transform(data[col_order])
        x, y = data, data["Health_Risk_Level"]
        x = x.drop(
            columns=["Stress_Level_Biosensor", "Student_ID", "Health_Risk_Level"]
        )
        cols = list(x.columns)
    print(cols)
    return mapp[dataset] == cols


def check_cols_nan(dataset):
    datasets = {
        "depression": pd.read_csv("Depression Student Dataset.csv", index_col=False),
        "health": pd.read_csv("student_health_data.csv", index_col=False),
        "stress": pd.read_csv("StressLevelDataset.csv", index_col=False),
    }
    data = datasets[dataset]
    for col in data.columns:
        if data[col].hasnans:
            return True
    return False


@pytest.mark.parametrize("dataset", ["depression", "stress", "health"])
def test_cols_matching(dataset):
    assert check_cols(dataset) == True


@pytest.mark.parametrize("dataset", ["depression", "stress", "health"])
def test_cols_nan(dataset):
    assert check_cols_nan(dataset) == False


def test_models_present():
    modelList = os.listdir("models")
    assert 'depression.pkl' in modelList and 'stress.pkl' in modelList and 'health.pkl' in modelList


@pytest.mark.parametrize("model", [f"models/{x}" for x in os.listdir("models")])
def test_model_load(model):
    assert joblib.load(model)


def getAllPy():
    arr = []
    for root, dire, files in os.walk("."):
        for file in files:
            if file.endswith(".py"):
                arr.append(os.path.join(root, file))
    return arr


@pytest.mark.parametrize("path", getAllPy())
def test_compile(path):
    assert py_compile.compile(str(path), doraise=True)


def test_util_load():
    assert load_models()


def test_util_shap():
    model = RandomForestClassifier()
    x, y = pd.DataFrame(np.zeros((200, 1))), pd.DataFrame(["No", "Yes"] * 100).squeeze()
    x_test, y_test = pd.DataFrame(np.zeros((1, 1))), ["No"]
    model.fit(x, y)
    pred = model.predict(x_test)
    assert get_shap("depression", model, x_test, pred)
