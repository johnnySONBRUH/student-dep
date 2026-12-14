from collections import defaultdict

import pandas as pd
import streamlit as st
from weasyprint import HTML

from utils import get_shap, load_models

themes = {
    "light": {
        "theme.base": "light",
        "theme.backgroundColor": "#FFFFFF",
        "theme.secondaryBackgroundColor": "#F0F2F6",
        "theme.textColor": "#31333F",
        "theme.primaryColor": "#FF4B4B",
    },
    "dark": {
        "theme.base": "dark",
        "theme.backgroundColor": "#0E1117",
        "theme.secondaryBackgroundColor": "#262730",
        "theme.textColor": "#FAFAFA",
        "theme.primaryColor": "#FF4B4B",
    },
}
if "theme" not in st.session_state:
    st.session_state.theme = "dark"


def updateTheme(cur):
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"
    for option, value in themes[st.session_state.theme].items():
        st._config.set_option(option, value)
    st.rerun()


def get_model(loaded_obj):
    """Helper to extract model from dict if present."""
    if isinstance(loaded_obj, dict) and "model" in loaded_obj:
        return loaded_obj["model"]
    return loaded_obj


def predict_depression(df: pd.DataFrame) -> dict:
    """Predict depression status using the loaded depression model."""
    models = load_models()
    if models is None or len(models) == 0:
        raise RuntimeError("Models not loaded. Please train the models first.")

    depression_model = get_model(models[0])

    df_pred = df.copy()
    for col in df_pred.columns:
        df_pred[col] = pd.to_numeric(df_pred[col], errors="coerce").fillna(0.0)

    if hasattr(depression_model, "feature_names_in_"):
        feature_names = depression_model.feature_names_in_
        df_pred = df_pred[feature_names]
    else:
        feature_names = list(df_pred.columns)

    prediction = depression_model.predict(df_pred)
    probabilities = depression_model.predict_proba(df_pred)

    return {
        "model_name": "Depression",
        "prediction": prediction,
        "probabilities": probabilities,
        "classes": list(depression_model.classes_),
        "class_names": {0: "No", 1: "Yes"},
        "feature_names": list(df_pred.columns),
    }


def predict_health(df: pd.DataFrame) -> dict:
    """Predict health status using the loaded health model."""
    models = load_models()
    if models is None or len(models) < 2:
        raise RuntimeError("Models not loaded. Please train the models first.")

    health_model = get_model(models[1])

    df_pred = df.copy()
    for col in df_pred.columns:
        df_pred[col] = pd.to_numeric(df_pred[col], errors="coerce").fillna(0.0)

    if hasattr(health_model, "feature_names_in_"):
        feature_names = health_model.feature_names_in_
        for f in feature_names:
            if f not in df_pred.columns:
                df_pred[f] = 0.0
        df_pred = df_pred[feature_names]
    else:
        feature_names = list(df_pred.columns)

    prediction = health_model.predict(df_pred)
    probabilities = health_model.predict_proba(df_pred)

    return {
        "model_name": "Health",
        "prediction": prediction,
        "probabilities": probabilities,
        "classes": list(health_model.classes_),
        "class_names": {0: "Low", 1: "Moderate", 2: "High"},
        "feature_names": list(df_pred.columns),
    }


def predict_stress(df: pd.DataFrame) -> dict:
    """Predict stress level using the loaded stress model."""
    models = load_models()
    if models is None or len(models) < 3:
        raise RuntimeError("Models not loaded. Please train the models first.")

    stress_model = get_model(models[2])

    df_pred = df.copy()
    for col in df_pred.columns:
        df_pred[col] = pd.to_numeric(df_pred[col], errors="coerce").fillna(0.0)

    if hasattr(stress_model, "feature_names_in_"):
        feature_names = stress_model.feature_names_in_
        for f in feature_names:
            if f not in df_pred.columns:
                df_pred[f] = 0.0
        df_pred = df_pred[feature_names]
    else:
        feature_names = list(df_pred.columns)

    prediction = stress_model.predict(df_pred)
    probabilities = stress_model.predict_proba(df_pred)

    return {
        "model_name": "Stress",
        "prediction": prediction,
        "probabilities": probabilities,
        "classes": list(stress_model.classes_),
        "class_names": {0: "Low", 1: "Medium", 2: "High"},
        "feature_names": list(df_pred.columns),
    }


def classify_all(df: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Run all three classification models on the same input data."""
    depression_result = predict_depression(df)
    health_result = predict_health(df)
    stress_result = predict_stress(df)

    return depression_result, health_result, stress_result


def get_model_shap(model_name: str, model, x, pred):
    """Wrapper for get_shap function."""
    return get_shap(model_name, model, x, pred)


def get_feature_importance(model_obj, top_n=10) -> pd.DataFrame:
    """Get feature importance for a model."""
    importances = model_obj.feature_importances_
    features = getattr(
        model_obj,
        "feature_names_in_",
        [f"feature_{i}" for i in range(len(importances))],
    )

    importance_df = (
        pd.DataFrame({"feature": features, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    return importance_df


def create_prediction_summary(
    df: pd.DataFrame, depression_result: dict, health_result: dict, stress_result: dict
) -> pd.DataFrame:
    """Create a summary DataFrame with all predictions and probabilities."""
    summary_df = pd.DataFrame(
        {
            "depression_status": depression_result["prediction"],
            "health_status": health_result["prediction"],
            "stress_level": stress_result["prediction"],
        },
        index=df.index,
    )

    for model_name, result in [
        ("Depression", depression_result),
        ("Health", health_result),
        ("Stress", stress_result),
    ]:
        probs = result["probabilities"]
        classes = result["classes"]

        for i, cls in enumerate(classes):
            summary_df[f"{model_name}_prob_{cls}"] = probs[:, i]

    return summary_df


def reset():
    for key in list(st.session_state.keys()):
        if key.startswith("form_"):
            del st.session_state[key]


def getHTML(inputs, totalRisks, categories):
    def readDict(d):
        res = []
        for x in d.keys():
            if x != "result":
                res.append(f"<h4>{x} : {d[x]}%</h4>")
        return "\n".join(res)

    keys = totalRisks.keys()
    cat = defaultdict(list)
    for feature in inputs:
        cat[categories[feature][2]].append(
            f"<h3>{feature.replace('_', ' ').title() + ': ' + str(inputs[feature])}</h3>"
        )
    html = f'''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>CareCompass Student Report</title>
    <style>
        @page {{
            size: A4 portrait;
            margin: 12mm;
            background-color: #f3f4f6;
        }}

        * {{
            box-sizing: border-box;
            -webkit-print-color-adjust: exact;
            print-color-adjust: exact;
        }}

        body {{
            font-family: 'Liberation Sans', Arial, Helvetica, sans-serif;
            background-color: #f3f4f6;
            color: #1f2937;
            margin: 0;
            padding: 0;
            font-size: 9.5pt;
            line-height: 1.35;
        }}

        h1 {{
            text-align: center;
            color: #2563eb;
            margin: 0 0 12px 0;
            font-size: 18pt;
            font-weight: 800;
        }}

        h2 {{
            margin: 0 0 8px 0;
            border-bottom: 2px solid #f3f4f6;
            padding-bottom: 4px;
            color: #2563eb;
            font-size: 10.5pt;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}

        .section-title {{
            margin: 14px 0 8px 0;
            border-bottom: 2px solid #d1d5db;
            padding-bottom: 4px;
            color: #2563eb;
            font-size: 11.5pt;
            text-transform: uppercase;
        }}

        table.layout-table {{
            width: 100%;
            border-collapse: separate;
            border-spacing: 10px;
            margin: -10px;
        }}

        td.card {{
            background: #ffffff;
            border-radius: 8px;
            padding: 12px;
            border: 1px solid #d1d5db;
            vertical-align: top;
        }}

        td.half {{
            width: 50%;
        }}

        td.third {{
            width: 33.33%;
        }}

        .item, .item h3 {{
            margin: 3px 0;
            font-size: 9pt;
            font-weight: 500;
        }}

        .result-box {{
            background-color: #f8fafc;
            border-left: 4px solid #2563eb;
            padding: 8px;
            font-family: monospace;
            font-size: 9pt;
            margin: 4px 0 8px 0;
        }}

        .result-box h4 {{
            margin: 2px 0;
            font-weight: normal;
            font-size: 9pt;
        }}

        .label {{
            font-weight: 600;
            color: #6b7280;
            margin-bottom: 2px;
            display: block;
            text-transform: uppercase;
            font-size: 7.5pt;
            letter-spacing: 0.8px;
        }}

        .final-val {{
            font-size: 12pt;
            font-weight: bold;
            color: #059669;
        }}
    </style>
</head>
<body>

    <h1>Student Analysis Report</h1>

    <table class="layout-table">
        {
        "".join(
            [
                f"""
            <tr>
                {
                    ''.join(
                        [
                            f'''
                    <td class="card half">
                        <h2>{k}</h2>
                        {''.join([f'<div class="item">{item}</div>' for item in items])}
                    </td>
                '''
                            for k, items in list(cat.items())[i : i + 2]
                        ]
                    )
                }
            </tr>
        """
                for i in range(0, len(cat), 2)
            ]
        )
    }
    </table>

    <h2 class="section-title">Analysis Results</h2>
    <table class="layout-table">
        <tr>
            {
        "".join(
            [
                f"""
                <td class="card third">
                    <h2>{k}</h2>
                    <span class="label">Risk Assessment:</span>
                    <div class="result-box">{readDict(totalRisks[k])}</div>
                    <span class="label">Final Result:</span>
                    <span class="final-val">{totalRisks[k]['result']}</span>
                </td>
            """
                for k in totalRisks.keys()
            ]
        )
    }
        </tr>
    </table>

</body>
</html>
'''
    return html


def getPDF(html):
    return HTML(string=html).write_pdf()


def render_prediction_form():
    st.set_page_config(
        page_title="Student Wellbeing Classifier", page_icon="🎓", layout="wide"
    )
    st.title("🎓 Student Mental Health & Wellbeing Predictor")
    st.markdown(
        "Fill out the assessment form below to analyze risk factors across **Depression**, **General Health**, and **Stress Levels**."
    )
    top_bar = st.empty()
    with top_bar.container(horizontal=True, horizontal_alignment="right"):
        toggle = st.button(
            f"{('light' if st.session_state.theme == 'light' else 'dark').title()} Mode",
            on_click=updateTheme,
            args=[st.session_state.theme],
            key="toggle",
        )
        res = st.button("Reset", on_click=reset, key="reset")
    MODEL_CONFIG = {
        "Depression": {
            "features": [
                "Gender",
                "Age",
                "Academic Pressure",
                "Study Satisfaction",
                "Sleep Duration",
                "Dietary Habits",
                "Have you ever had suicidal thoughts ?",
                "Study_Hours",
                "Financial Stress",
                "Family History of Mental Illness",
            ],
            "mappings": {
                "Gender": {"Female": 0, "Male": 1},
                "Sleep Duration": {
                    "5-6 hours": 0,
                    "Less than 5 hours": 1,
                    "More than 8 hours": 2,
                    "7-8 hours": 3,
                },
                "Dietary Habits": {"Unhealthy": 0, "Moderate": 1, "Healthy": 2},
                "Have you ever had suicidal thoughts ?": {"Yes": 1, "No": 0},
                "Family History of Mental Illness": {"Yes": 1, "No": 0},
            },
        },
        "Health": {
            "features": [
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
            "mappings": {
                "Gender": {"Female": 0, "Male": 1},
                "Physical_Activity": {"Low": 0, "Moderate": 1, "High": 2},
                "Sleep_Quality": {"Poor": 0, "Moderate": 1, "Good": 2},
                "Mood": {"Stressed": 0, "Neutral": 1, "Happy": 2},
            },
        },
        "Stress": {
            "features": [
                "anxiety_level",
                "self_esteem",
                "mental_health_history",
                "depression",
                "headache",
                "Sleep_Quality",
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
            "mappings": {
                "Sleep_Quality": {"Poor": 0, "Moderate": 1, "Good": 2},
                "mental_health_history": {"Yes": 1, "No": 0},
            },
        },
    }
    FEATURE_SPECS = {
        "Age": ("number", (15, 60, 21), "Demographics & Academics"),
        "Gender": ("selectbox", ["Female", "Male"], "Demographics & Academics"),
        "Heart_Rate": ("number", (40, 120, 70), "Lifestyle & Health Habits"),
        "Blood_Pressure_Systolic": (
            "number",
            (80, 200, 120),
            "Lifestyle & Health Habits",
        ),
        "Blood_Pressure_Diastolic": (
            "number",
            (50, 120, 80),
            "Lifestyle & Health Habits",
        ),
        "Stress_Level_Self_Report": (
            "slider",
            (1, 10, 5),
            "Psychological & Well-being",
        ),
        "Physical_Activity": (
            "selectbox",
            ["Low", "Moderate", "High"],
            "Lifestyle & Health Habits",
        ),
        "Sleep_Quality": (
            "selectbox",
            ["Poor", "Moderate", "Good"],
            "Lifestyle & Health Habits",
        ),
        "Mood": (
            "selectbox",
            ["Stressed", "Neutral", "Happy"],
            "Psychological & Well-being",
        ),
        "Study_Hours": ("number", (0, 168, 4), "Demographics & Academics"),
        "Project_Hours": ("number", (0, 40, 15), "Demographics & Academics"),
        "Academic Pressure": ("slider", (1, 5, 3), "Demographics & Academics"),
        "Study Satisfaction": ("slider", (1, 5, 3), "Demographics & Academics"),
        "Financial Stress": ("slider", (1, 5, 2), "Demographics & Academics"),
        "academic_performance": ("slider", (0, 5, 3), "Demographics & Academics"),
        "study_load": ("slider", (0, 5, 3), "Demographics & Academics"),
        "teacher_student_relationship": (
            "slider",
            (0, 5, 3),
            "Demographics & Academics",
        ),
        "future_career_concerns": ("slider", (0, 5, 3), "Demographics & Academics"),
        "Dietary Habits": (
            "selectbox",
            ["Healthy", "Moderate", "Unhealthy"],
            "Lifestyle & Health Habits",
        ),
        "Sleep Duration": (
            "selectbox",
            ["7-8 hours", "5-6 hours", "Less than 5 hours", "More than 8 hours"],
            "Lifestyle & Health Habits",
        ),
        "anxiety_level": ("slider", (0, 21, 5), "Psychological & Well-being"),
        "self_esteem": ("slider", (0, 30, 18), "Psychological & Well-being"),
        "depression": ("slider", (0, 27, 4), "Psychological & Well-being"),
        "mental_health_status": (
            "selectbox",
            ["stable", "moderate", "poor"],
            "Psychological & Well-being",
        ),
        "mental_health_history": (
            "selectbox",
            ["No", "Yes"],
            "Psychological & Well-being",
        ),
        "Family History of Mental Illness": (
            "selectbox",
            ["No", "Yes"],
            "Psychological & Well-being",
        ),
        "Have you ever had suicidal thoughts ?": (
            "selectbox",
            ["No", "Yes"],
            "Psychological & Well-being",
        ),
        "headache": ("slider", (0, 5, 1), "Psychological & Well-being"),
        "breathing_problem": ("slider", (0, 5, 0), "Psychological & Well-being"),
        "social_relationships": (
            "selectbox",
            ["good", "average", "poor"],
            "Environment & Social Factors",
        ),
        "social_support": ("slider", (0, 3, 2), "Environment & Social Factors"),
        "peer_pressure": ("slider", (0, 5, 2), "Environment & Social Factors"),
        "noise_level": ("slider", (0, 5, 2), "Environment & Social Factors"),
        "living_conditions": ("slider", (0, 5, 3), "Environment & Social Factors"),
        "safety": ("slider", (0, 5, 4), "Environment & Social Factors"),
        "basic_needs": ("slider", (0, 5, 4), "Environment & Social Factors"),
        "extracurricular_activities": (
            "slider",
            (0, 5, 2),
            "Environment & Social Factors",
        ),
        "bullying": ("slider", (0, 5, 0), "Environment & Social Factors"),
    }

    all_req_features = []
    for cfg in MODEL_CONFIG.values():
        for f in cfg["features"]:
            if f not in all_req_features:
                all_req_features.append(f)

    predictors = {
        "Depression": predict_depression,
        "Health": predict_health,
        "Stress": predict_stress,
    }
    col1, col2 = st.columns([1.1, 1], gap="large")
    with col1:
        with st.form("unified_prediction_form"):
            st.subheader("📝 Student Assessment Questionnaire")
            st.caption(
                "Please answer the following questions to assess health, stress, and depression risk."
            )

            inputs = {}

            categories = {
                "Demographics & Academics": [],
                "Lifestyle & Health Habits": [],
                "Psychological & Well-being": [],
                "Environment & Social Factors": [],
            }

            for feature in all_req_features:
                spec = FEATURE_SPECS.get(
                    feature, ("number", (0, 10, 0), "Demographics & Academics")
                )
                cat = spec[2]
                categories[cat].append((feature, spec))

            for cat_name, cat_features in categories.items():
                if not cat_features:
                    continue
                st.markdown(f"#### {cat_name}")
                f_cols = st.columns(2)
                for idx, (feature, spec) in enumerate(cat_features):
                    target_col = f_cols[idx % 2]
                    w_type, w_config, _ = spec
                    label = feature.replace("_", " ").title()

                    if w_type == "selectbox":
                        inputs[feature] = target_col.selectbox(
                            label, w_config, key=f"inp_{feature}"
                        )
                    elif w_type == "slider":
                        min_v, max_v, def_v = w_config
                        inputs[feature] = target_col.slider(
                            label,
                            min_value=min_v,
                            max_value=max_v,
                            value=def_v,
                            key=f"inp_{feature}",
                        )
                    else:
                        min_v, max_v, def_v = w_config
                        inputs[feature] = target_col.number_input(
                            label,
                            min_value=float(min_v),
                            max_value=float(max_v),
                            value=float(def_v),
                            key=f"inp_{feature}",
                        )
                st.divider()
            submitted = st.form_submit_button(
                "🚀 Run Assessment Across All Models", use_container_width=True
            )

    if submitted:
        label = feature.replace("_", " ").title()
        with col2:
            res_col1, res_col2 = st.columns([1, 1])
            with res_col1:
                st.subheader("📊 Assessment Results")
            models_raw = load_models()
            model_objects = [get_model(m) for m in models_raw]
            totalRisks = defaultdict(dict)
            for i, (model_name, config) in enumerate(MODEL_CONFIG.items()):
                with st.expander(f"🔍 {model_name} Risk Evaluation", expanded=True):
                    model_inputs = {}
                    for feature in config["features"]:
                        val = inputs.get(feature, 0.0)
                        if feature in config.get("mappings", {}):
                            try:
                                mapping = config["mappings"][feature]
                                if val in mapping:
                                    model_inputs[feature] = mapping[val]
                                elif str(val) in mapping:
                                    model_inputs[feature] = mapping[str(val)]
                                else:
                                    model_inputs[feature] = val
                            except KeyError:
                                st.error(
                                    f"Mapping error for model '{model_name}', feature '{feature}' with value '{val}'. Available keys: {list(mapping.keys())}"
                                )
                                raise
                        else:
                            model_inputs[feature] = val

                    model_obj = model_objects[i]
                    if hasattr(model_obj, "feature_names_in_"):
                        expected_features = model_obj.feature_names_in_
                        ordered_inputs = {
                            f: model_inputs.get(f, 0.0) for f in expected_features
                        }
                        df = pd.DataFrame([ordered_inputs])
                    else:
                        df = pd.DataFrame([model_inputs])

                    try:
                        result = predictors[model_name](df)
                        prediction = result["prediction"][0]
                        label = result.get("class_names", {}).get(
                            prediction, prediction
                        )
                        probs = result["probabilities"][0]
                        classes = result["classes"]

                        is_concerning = any(
                            x in str(label).lower()
                            for x in ["unhealthy", "high", "yes", "at-risk"]
                        )

                        m_col1, m_col2 = st.columns([1, 1.5])
                        with m_col1:
                            if is_concerning:
                                st.error(f"**Predicted Result:**\n### ⚠️ {label}")
                            else:
                                st.success(f"**Predicted Result:**\n### ✅ {label}")

                        with m_col2:
                            st.write("**Confidence Probabilities:**")
                            for cls, prob in zip(classes, probs):
                                cls_name = result.get("class_names", {}).get(cls, cls)
                                st.write(f"- {cls_name}: `{prob * 100:.1f}%`")
                                st.progress(float(prob))
                                totalRisks[model_name][cls_name] = f"{prob * 100:.1f}"
                                totalRisks[model_name]["result"] = label
                        st.markdown("---")
                        st.write("#### 🧠 Feature Impact (SHAP Explanation)")
                        shap_df, _, _ = get_model_shap(
                            model_name.lower(), model_obj, df, prediction
                        )

                        impact_display = shap_df.T
                        impact_display.columns = ["SHAP Impact Value"]
                        impact_display = impact_display[
                            impact_display["SHAP Impact Value"] != 0
                        ].sort_values("SHAP Impact Value", ascending=True)

                        st.caption("📊 Feature Impact Table")
                        st.dataframe(
                            impact_display.sort_values(
                                "SHAP Impact Value", ascending=False
                            ),
                            use_container_width=True,
                        )

                        st.caption("📈 Impact Visualization Graph")
                        st.bar_chart(
                            impact_display["SHAP Impact Value"],
                            use_container_width=True,
                        )

                    except Exception as e:
                        st.error(f"Error evaluating {model_name}: {e}")
        top_bar.empty()
        with top_bar.container(horizontal=True, horizontal_alignment="right"):
            toggle = st.button(
                f"{('light' if st.session_state.theme == 'light' else 'dark').title()} Mode",
                on_click=updateTheme,
                args=[st.session_state.theme],
                key="toggle2",
            )
            res = st.button("Reset", on_click=reset, key="reset2")
            st.download_button(
                label="📥 Download PDF Report",
                data=getPDF(getHTML(inputs, totalRisks, FEATURE_SPECS)),
                file_name="CareCompass Student Report.pdf",
                mime="application/pdf",
                on_click="ignore",
            )
    else:
        with col2:
            st.info(
                "👈 Fill out the assessment form on the left and click **'Run Assessment Across All Models'** to generate comprehensive prediction results and SHAP insights."
            )
    st.markdown("---")
    st.markdown(
        """
<div style="text-align: center; padding: 20px;">
    <h4>This tool is a screening aid, not a medical diagnosis. The probabilities and risk scores displayed above are generated by AI models designed to highlight patterns from
past data. They cannot replace the expertise of a human counselor or doctor.</h4>
    <p>Made by bruzz-bruzz</p>
    <div style="display: flex; justify-content: center; gap: 20px;">
        <a href="https://github.com/bruzz-bruzz" target="_blank">GitHub Profile</a>
        <a href="https://github.com/bruzz-bruzz/" target="_blank">GitHub Repository</a>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render_prediction_form()
