import os
import py_compile
import subprocess

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder

from utils import get_shap, load_models


def check_cols(dataset):
    x,model = None,None
    if dataset == "depression":
        model = joblib.load('models/depression.pkl')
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
        x, _y = data, data["Depression"]
        x = x.drop(columns=["Depression"])
    elif dataset == "stress":
        model = joblib.load('models/stress.pkl')
        data = pd.read_csv("StressLevelDataset.csv", index_col=False)
        x, _y = data, data["stress_level"]
        x = x.drop(columns=["depression", "stress_level", "blood_pressure"])
    elif dataset == "health":
        model = joblib.load('models/health.pkl')
        data = pd.read_csv("student_health_data.csv", index_col=False)
        data["Gender"] = data["Gender"].map({"F": 0, "M": 1})
        col_order = ["Physical_Activity", "Sleep_Quality", "Mood", "Health_Risk_Level"]
        phys = ["Low", "Moderate", "High"]
        sleep = ["Poor", "Moderate", "Good"]
        mood = ["Stressed", "Neutral", "Happy"]
        risk = ["Low", "Moderate", "High"]
        oe = OrdinalEncoder(categories=[phys, sleep, mood, risk])
        data[col_order] = oe.fit_transform(data[col_order])
        x, _y = data, data["Health_Risk_Level"]
        x = x.drop(
            columns=["Stress_Level_Biosensor", "Student_ID", "Health_Risk_Level"]
        )
    return model['model'].n_features_in_ == len(x.columns)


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


def test_important_files_present():
    d = os.listdir()
    assert '.gitignore' in d and 'requirements.txt' in d and 'packages.txt' in d

def test_folders_present():
    direc = os.listdir()
    assert 'pages' in direc and 'models' in direc


def test_files_present():
    direc = os.listdir()
    c = 0
    for root, dire, files in os.walk("."):
        for file in files:
            if file.endswith(".py"):
                c += 1
    assert c == 11

def test_datasets_present():
    curr = os.listdir()
    assert 'Depression Student Dataset.csv' in curr and 'StressLevelDataset.csv' in curr and 'student_health_data.csv' in curr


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
    x_test, _y_test = pd.DataFrame(np.zeros((1, 1))), ["No"]
    model.fit(x, y)
    pred = model.predict(x_test)
    assert get_shap("depression", model, x_test, pred)


@pytest.mark.parametrize('name',['depression','health','stress'])
def test_models_predict(name):
    model = joblib.load(f'models/{name}.pkl')['model']
    x = pd.DataFrame(np.zeros((1,model.n_features_in_)),columns=model.feature_names_in_)
    model.predict(x)
    print(model.predict(x))
    assert True


@pytest.mark.parametrize('name',['depression','health','stress'])
def test_model_training(name):
    filePath = f'{name}.py'
    result = subprocess.run(['python',filePath])
    assert result.returncode == 0