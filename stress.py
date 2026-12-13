def trainStress():
    print("TRAINING STRESS MODEL")
    import pandas as pd
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.metrics import make_scorer, average_precision_score
    macro_ap_scorer = make_scorer(
        average_precision_score,
        average="macro",
        response_method="predict_proba", 
    )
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
        random_state=42
    )
    data = pd.read_csv("StressLevelDataset.csv",index_col=False)
    x,y = data, data['stress_level']
    x = x.drop(columns=['depression','stress_level','blood_pressure'])
    kf = KFold(n_splits=5,shuffle=True,random_state=42)
    for score in ['accuracy','recall_macro','precision_macro','f1_macro','roc_auc_ovr','neg_log_loss','average_precision_score_macro']:
        if score == 'average_precision_score_macro':
            scores = cross_val_score(model,x,y,cv=kf,scoring=macro_ap_scorer)
        else:
            scores = cross_val_score(model,x,y,cv=kf,scoring=score)
        #print(f'FOLD {score.upper()}: {scores}')
        print(f'MEAN {score.upper()}: {scores.mean():.3f} (+/- {scores.std():.3f})')
    model.fit(x,y)
    return {'model':model}
trainStress()