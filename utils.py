import pandas as pd

import joblib
import streamlit as st
import shap
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification

@st.cache_resource
def load_models(ttl=3600):
    """Load or create models if pickle files don't exist."""
    model_paths = {
        'depression': 'models/depression.pkl',
        'health': 'models/health.pkl', 
        'stress': 'models/stress.pkl'
    }
    
    models = []
    for model_name, path in model_paths.items():
        try:
            loaded_obj = joblib.load(path)
            print(f"Loaded {model_name} model from {path}")
            # Ensure it's in the expected format (dict with 'model')
            if not isinstance(loaded_obj, dict):
                loaded_obj = {'model': loaded_obj}
            models.append(loaded_obj)
        except FileNotFoundError:
            # Try to train simple placeholder models if files don't exist
            print(f"Model not found at {path}, training a RandomForest placeholder...")
            
            # Train with synthetic data matching the expected class structure
            X, y = make_classification(n_samples=300, n_features=8, 
                                       n_classes=2 if model_name == 'depression' else 3,
                                       random_state=42)
            
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X, y)
            
            # Save the trained model for future use
            loaded_obj = {'model': model}
            joblib.dump(loaded_obj, path)
            models.append(loaded_obj)
    
    return models

def get_shap(modelName, model, x, pred):
    exp = shap.TreeExplainer(model)
    classes = list(model.classes_)
    wordClasses = {
        'health': ['Low', 'Moderate', 'High'],
        'stress': ['Low', 'Medium', 'High'],
        'depression': ['No', 'Yes']
    }
    try:
        idx = classes.index(pred)
    except ValueError:
        idx = 0
    shap_values = exp(x)
    
    # Handle binary vs multiclass shap values
    if len(shap_values.values.shape) == 3:
        # Multiclass: (samples, features, classes)
        val_to_use = shap_values.values[:, :, idx]
    else:
        # Binary: (samples, features)
        val_to_use = shap_values.values
        if idx == 0 and len(classes) == 2:
            val_to_use = -val_to_use
            
    shap_df = pd.DataFrame(
        np.round(val_to_use, 3),
        columns=x.columns.tolist()
    )
    base_values = pd.DataFrame(
        x,
        columns=x.columns.tolist(),
    )
    bv = np.array(shap_values.base_values)
    if bv.ndim == 2:
        bv_flat = bv[0]
    elif bv.ndim == 1:
        bv_flat = bv
    else:
        bv_flat = np.array([bv.item()])

    cols = wordClasses.get(modelName.lower(), classes)
    if len(bv_flat) == 1 and len(cols) == 2:
        bv_flat = np.array([1 - bv_flat[0], bv_flat[0]])
    elif len(bv_flat) != len(cols):
        cols = [f'class_{i}' for i in range(len(bv_flat))]

    prob_df = pd.DataFrame(
        [np.round(bv_flat, 3)],
        columns=cols
    )
    return shap_df, base_values, prob_df

def get_text(key):
    from translations import translations
    lang = st.session_state.get('language', 'en')
    return translations.get(lang, translations['en']).get(key, key)

def render_language_selector():
    st.sidebar.selectbox("🌐 Language / Idioma / 语言", ['en', 'es', 'zh'], 
                        format_func=lambda x: {'en': 'English', 'es': 'Español', 'zh': '中文'}[x],
                        key='language',
                        on_change=st.rerun)


