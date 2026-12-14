def trainDepression():
    print("TRAINING DEPRESSION MODEL")
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.preprocessing import OrdinalEncoder

    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        scoring="average_precision",
        random_state=42,
    )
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
    print(x.columns)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for score in [
        "accuracy",
        "recall",
        "precision",
        "f1",
        "roc_auc_ovr",
        "neg_log_loss",
        "average_precision",
    ]:
        scores = cross_val_score(model, x, y, cv=kf, scoring=score)
        print(f"MEAN {score.upper()}: {scores.mean():.3f} (+/- {scores.std():.3f})")
    model.fit(x, y)
    return {"model": model, "enc": oe}


trainDepression()
