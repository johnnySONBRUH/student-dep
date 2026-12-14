import os
from collections import defaultdict

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler


def cleanData(data, name):
    if name == "health":
        rus = RandomUnderSampler(random_state=42)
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
        x, y = rus.fit_resample(x, y)
    elif name == "stress":
        x, y = data, data["stress_level"]
        x = x.drop(columns=["depression", "stress_level"])
    else:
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
    print(name, len(x), len(y))
    return x, y


def sortList(labels, data):
    valToIdx = {}
    for x in range(len(labels)):
        valToIdx[labels[x]] = data[x]
    data.sort()
    res = [""] * len(data)
    for x in valToIdx:
        if res[data.index(valToIdx[x])] == "":
            res[data.index(valToIdx[x])] = x
        else:
            idx = data.index(valToIdx[x])
            prev = res[idx]
            res.pop(idx)
            data.pop(idx)
            res[idx] += prev + " + " + x
    return res, data


datasets = {
    "stress": cleanData(
        pd.read_csv("StressLevelDataset.csv", index_col=False), "stress"
    ),
    "health": cleanData(
        pd.read_csv("student_health_data.csv", index_col=False), "health"
    ),
    "depression": cleanData(
        pd.read_csv("Depression Student Dataset.csv", index_col=False), "depression"
    ),
}
models = {
    "stress": {
        "rf": RandomForestClassifier(
            n_jobs=-1,
            random_state=42,
        ),
        "log": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))]
        ),
        "dum": DummyClassifier(strategy="most_frequent"),
        "hist": HistGradientBoostingClassifier(
            random_state=42,
        ),
    },
    "health": {
        "rf": RandomForestClassifier(
            n_jobs=-1,
            random_state=42,
        ),
        "log": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))]
        ),
        "dum": DummyClassifier(strategy="most_frequent"),
        "hist": HistGradientBoostingClassifier(
            random_state=42,
        ),
    },
    "depression": {
        "rf": RandomForestClassifier(
            n_jobs=-1,
            random_state=42,
        ),
        "log": Pipeline(
            [("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))]
        ),
        "dum": DummyClassifier(strategy="most_frequent"),
        "hist": HistGradientBoostingClassifier(
            random_state=42,
        ),
    },
}
metrics = {
    "stress": [
        "accuracy",
        "recall_macro",
        "precision_macro",
        "f1_macro",
        "roc_auc_ovr",
        "neg_log_loss",
    ],
    "depression": [
        "accuracy",
        "recall",
        "precision",
        "f1",
        "roc_auc_ovr",
        "neg_log_loss",
    ],
    "health": [
        "accuracy",
        "recall_macro",
        "precision_macro",
        "f1_macro",
        "roc_auc_ovr",
        "neg_log_loss",
    ],
}
kf = KFold(n_splits=5, shuffle=True, random_state=42)
logs = ""
print("START")
plotLabels = defaultdict(list)
plotData = defaultdict(dict)
for data in ["stress", "health", "depression"]:
    plotData[data] = defaultdict(list)
    for model in ["dum", "rf", "log", "hist"]:
        logs += f"CURRENT: {data} MODEL: {model}\n"
        print(f"CURRENT: {data} MODEL: {model}")
        plotLabels[data].append(model)
        for score in metrics[data]:
            cd = datasets[data]
            scores = cross_val_score(
                models[data][model], cd[0], cd[1], cv=kf, scoring=score
            )
            logs += (
                f"MEAN {score.upper()}: {scores.mean():.3f} (+/- {scores.std():.3f})\n"
            )
            print(f"MEAN {score.upper()}: {scores.mean():.3f} (+/- {scores.std():.3f})")
            plotData[data][score].append(float(f"{scores.mean():.3f}"))
        logs += "\n"
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

for x in plotLabels.keys():
    os.makedirs(f"charts/{x}", exist_ok=True)

    for y in plotData[x].keys():
        plotLabels[x], plotData[x][y] = sortList(plotLabels[x], plotData[x][y])
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(
            plotLabels[x],
            plotData[x][y],
            color="#4C72B0",
            edgecolor="#2F4B7C",
            linewidth=0.7,
            width=0.6,
            zorder=3,
        )
        clean_x = str(x).replace("_", " ").title()
        clean_y = str(y).replace("_", " ").title()
        ax.set_title(
            f"{clean_x} — {clean_y} Comparison",
            fontsize=14,
            fontweight="bold",
            pad=15,
            color="#222222",
        )
        ax.set_xlabel(clean_x, fontsize=11, labelpad=10, color="#444444")
        ax.set_ylabel(clean_y, fontsize=11, labelpad=10, color="#444444")
        ax.yaxis.grid(True, linestyle="--", alpha=0.6, color="#CCCCCC", zorder=0)
        ax.bar_label(bars, padding=3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#444444", labelsize=10)
        if len(plotLabels[x]) > 5:
            plt.xticks(rotation=30, ha="right")
        plt.savefig(
            f"charts/{x}/{y}_comparison_chart.png",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
        plt.close(fig)
with open("charts/logs.txt", "w") as f:
    f.write(logs)
print("DONE")
