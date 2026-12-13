# CareCompass: Machine Learning for Early Detection of Student Depression, Health Issues, and Stress

## 1. Problem Statement

Student depression, health issues, and stress are major factors affecting many students worldwide. They can be caused by many factors and are becoming increasingly common due to rising academic pressure and competition. These issues can significantly impact students' learning and may lead to more undesirable outcomes later on, such as self-harm or mental illness. It is therefore imperative that such cases receive extra care and attention. However, counsellors, friends, and family may not be able to accurately notice that someone is experiencing these issues, and such cases often go unnoticed until later on.

## 2. Solution Overview

CareCompass aims to mitigate this widespread issue and increase awareness by using machine learning to identify students at risk of depression, health issues, or stress. Data obtained via surveys or questionnaires is input into the machine learning models to obtain risk predictions for the student. Counsellors and others can then provide earlier help and pay more attention to those in need, instead of allowing matters to worsen or slip by unnoticed.

## 3. Data and Features

CareCompass uses three Kaggle datasets, each corresponding to a specific use case: depression, health issues, and stress. The features used by each model are summarised below.

- **Depression model (`depression.pkl`)**: daily study hours, sleep hours, screen time, and more are used to predict whether a student is at risk of depression. Trained on 502 rows of data using a HistGradientBoostingClassifier.
- **Health issue model (`health.pkl`)**: heart rate, BMI, water intake, and more are used to predict one's health condition. Trained on 414 rows of data after undergoing undersampling using a RandomForestClassifier.
- **Stress model (`stress.pkl`)**: daily study hours, sleep hours, screen time, and more are used to predict stress level. Trained on 1100 rows of data using a HistGradientBoostingClassifier.

Each classifier had its hyperparameters carefully tuned to maximise performance and minimise overfitting as well as underfitting.

## 4. Model Development and Evaluation

Before tuning models, we compared the performance of many different untuned classification models, such as HistGradientBoostingClassifier, LogisticRegression, and RandomForestClassifier, to determine which achieved the strongest results. A Python script was written to do so whilst also creating informative matplotlib charts for us to analyse and examine. In the end, we settled on using HistGradientBoostingClassifiers for our stress and depression models while using a RandomForestClassifier for our health model.

Each model was trained and evaluated using stratified 5-fold cross-validation with a fixed random seed. Metrics are reported as the mean ± standard deviation across folds. Because missing at-risk students is costlier than false positives, recall was prioritised through hyperparameter tuning and, where applicable, class weighting. The models output a class prediction directly via `.predict()`.

**Metric terminology.** For the health and stress models, recall, precision, and F1 are macro-averaged. For the depression model, these metrics are non-macro (binary). Negative log loss is reported using `sklearn.metrics.neg_log_loss`, where values closer to 0 are better (e.g., -0.212 is better than -0.295). 

## 5. Results

The cross-validated performance of the three saved models is summarised in the table below.

Updated overall table with the `stress.pkl` row replaced by the new values:

| Model | Accuracy | Recall | Precision | F1 | ROC-AUC OvR | Neg. log loss | Average Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| `depression.pkl` | 0.898 ± 0.047 | 0.919 ± 0.052 | 0.885 ± 0.041 | 0.901 ± 0.042 | 0.967 ± 0.024 | -0.261 ± 0.069 | 0.971 ± 0.018 |
| `health.pkl` | 0.751 ± 0.027 | 0.749 ± 0.033 | 0.772 ± 0.042 | 0.709 ± 0.038 | 0.833 ± 0.007 | -0.744 ± 0.013 | 0.721 ± 0.018 |
| `stress.pkl` | 0.885 ± 0.023 | 0.886 ± 0.023 | 0.886 ± 0.022 | 0.885 ± 0.023 | 0.985 ± 0.004 | -0.256 ± 0.023 | 0.974 ± 0.007 |

\* Macro-averaged. For `depression.pkl`, recall, precision, and F1 are non-macro (binary). Negative log loss is from `sklearn.metrics.neg_log_loss`; values closer to 0 are better.

These results represent stratified 5-fold cross-validation estimates and are more reliable than a single holdout split. Recall was considered alongside precision to ensure at-risk students are not missed without producing an excessive number of false positives.

## 6. Explainability with SHAP

This project utilised SHAP to improve the transparency and explainability of the models by providing insights into why a model made a specific decision. This fosters trust between users and the machine learning model and allows counsellors to check whether the model's response is valid, both of which are crucial for high-stakes predictions. SHAP explains model behaviour but does not prove causal relationships.

## 7. Streamlit Frontend

The Streamlit frontend allows users to interact easily with the models without feeling overwhelmed. Its simple, easy-to-navigate UI is designed to be accessible to non-technical users, allowing anyone to use it without confusion. The Streamlit app also features a dark/light mode toggle to reduce eye strain as well as the ability to download results as a clean PDF file.

## 8. Limitations and Responsible Use

CareCompass is intended to support, not replace, counsellors and other professionals. Key limitations include:

- The depression, health, and stress models are trained on self-reported/Kaggle survey data and may not generalise to other populations.
- Predictions are **not diagnoses** and should be used only as a screening aid.
- Dataset bias, privacy, consent, and secure handling of student data must be addressed before deployment.
- Human-in-the-loop review and clear disclaimers should be included in the UI.
- SHAP explanations improve transparency but do not establish causality.

## 9. Technologies and Tools

This project used Python as the main programming language and libraries such as sklearn, SHAP, pandas, joblib, weasyprint, and streamlit. sklearn, SHAP, pandas, matplotlib, and joblib were used to read data, train models, save models, and provide explanations for model decisions, while Streamlit served as the frontend of the entire project. The trained models are saved as `depression.pkl`, `health.pkl`, and `stress.pkl`. A fixed random seed and stratified 5-fold cross-validation were used to make the reported results reproducible. weasyprint was used to create the PDF files. matploblib was used to create charts while comparing classification models

## 10. Conclusion and Future Work

CareCompass demonstrates how machine learning can help identify students at risk of depression, health issues, and stress, enabling earlier support. Future work includes external validation on local student data, multilingual UI support, a counsellor feedback loop, and monitoring for drift and fairness. With responsible deployment and human oversight, CareCompass can contribute to earlier and more effective student support.
