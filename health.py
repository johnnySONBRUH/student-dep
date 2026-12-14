def trainHealth():
    print("TRAINING HEALTH MODEL")
    import pandas as pd
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, make_scorer
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.preprocessing import OrdinalEncoder

    macro_ap_scorer = make_scorer(
        average_precision_score,
        average="macro",
        response_method="predict_proba",
    )
    model = RandomForestClassifier(
        n_jobs=-1,
        random_state=42,
        n_estimators=1000,
        max_depth=10,
        min_samples_leaf=15,
        min_samples_split=30,
    )
    rus = RandomUnderSampler(random_state=42)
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
    x = x.drop(columns=["Stress_Level_Biosensor", "Student_ID", "Health_Risk_Level"])
    x, y = rus.fit_resample(x, y)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for score in [
        "accuracy",
        "recall_macro",
        "precision_macro",
        "f1_macro",
        "roc_auc_ovr",
        "neg_log_loss",
        "average_precision_score_macro",
    ]:
        if score == "average_precision_score_macro":
            scores = cross_val_score(model, x, y, cv=kf, scoring=macro_ap_scorer)
        else:
            scores = cross_val_score(model, x, y, cv=kf, scoring=score)
        print(f"MEAN {score.upper()}: {scores.mean():.3f} (+/- {scores.std():.3f})")
    model.fit(x, y)
    return {"model": model, "enc": oe}


trainHealth()
