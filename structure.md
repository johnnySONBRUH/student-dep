# Student Mental Health & Wellbeing Predictor - Project Structure

## 📁 Directory Overview

```
student-depression-etc-model/
├── 📄 README.md                    # Quick start guide and instructions
├── 📄 WRITE_UP.md                  # Technical documentation and analysis notes
├── 📄 requirements.txt             # Python dependencies
├── 📄 packages.txt                 # Additional package specifications
├── 📄 streamlit_app.py            # Main entry point (alias)
│
├── 📄 utils.py                    # Shared utilities: model loading, SHAP computation
├── 📄 trainAll.py                 # Script to train and save all models together
├── 📄 compare.py                  # Model comparison and analysis utility
│
├── 📄 depression.py               # Train Depression prediction model
├── 📄 health.py                   # Train Health risk prediction model
├── 📄 stress.py                   # Train Stress level prediction model
│
├── models/                       # Pickled trained models
│   ├── depression.pkl            # Trained depression classifier
│   ├── health.pkl                # Trained health risk classifier
│   └── stress.pkl                # Trained stress level classifier
│
├── pages/                        # Streamlit app pages
│   ├── home.py                   # Welcome/Home page for the app
│   ├── classifier.py             # Main prediction interface with forms
│   │
├── charts/                       # Generated model evaluation plots
│   ├── depression/              # Depression model metrics charts
│   ├── health/                  # Health model metrics charts
│   └── stress/                  # Stress model metrics charts
│
├── .gitignore                    # Git ignore rules
│
├── [Datasets]                   # Training datasets
│   ├── Depression Student Dataset.csv
│   ├── StressLevelDataset.csv
│   └── student_health_data.csv
│
└── __pycache__/                 # Python bytecode cache (auto-generated)
```

## 🎯 Key Components

### **Core Model Files** (`*.py`)
| File | Purpose |
|------|---------|
| `depression.py` | Trains XGBoost classifier for depression risk prediction |
| `health.py` | Trains Random Forest/Gradient Boosting for health risk assessment |
| `stress.py` | Trains model for stress level classification (Low/Medium/High) |
| `trainAll.py` | Batch training script for all three models |

### **Streamlit App** (`pages/`)
- **`home.py`**: Welcome page with app introduction and navigation links
- **`classifier.py`**: Main assessment interface featuring:
  - Interactive forms organized by category
  - Real-time predictions across all three models
  - SHAP value visualizations (bar charts & tables)
  - PDF report generation button

### **Utility Files**
- **`utils.py`**: Shared functions including:
  - `load_models()`: Loads pickle files safely
  - `get_shap()`: Computes SHAP explanations with binary/multiclass handling
- **`compare.py`**: Model performance comparison and analysis tool
- **`streamlit_app.py`**: Legacy entry point (redirects to pages/)

### **Output Storage** (`charts/`)
Organized by model, each containing:
- Accuracy, F1-score, Precision, Recall comparisons
- ROC AUC curves
- Negative log loss comparisons

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (optional, if not pre-trained)
python trainAll.py

# 3. Run the Streamlit app
cd pages
streamlit run classifier.py
```

## 🔗 File Relationships

```
trainAll.py ──┬──> depression.py ──> models/depression.pkl
               ├──> health.py ───> models/health.pkl
               └──> stress.py ───> models/stress.pkl

utils.py ─────────────> load_models(), get_shap() (used by classifier.py)

classifier.py ──> loads from models/*.pkl and utils.py functions
                 └── generates PDF reports via weasyprint
```

## 📊 Model Types

| Model | Type | Classes | Features Used |
|-------|------|---------|---------------|
| **Depression** | Binary Classifier (XGBoost/RandomForest) | No/Yes | Gender, Age, Sleep, Diet, Suicidal thoughts, Family history, etc. |
| **Health** | Multiclass Classifier (Random Forest/Gradient Boosting) | Low/Moderate/High | Vital signs, physical activity, mood, sleep quality, academic load |
| **Stress** | Multiclass Classifier (XGBoost) | Low/Medium/High | 20+ psychological & environmental factors including anxiety, self-esteem, social support, bullying |

---

*Last updated: December 2026*
