# Student Mental Health & Wellbeing Predictor - Project Structure

## 📁 Directory Overview

```
student-depression-etc-model/
├── 📄 README.md                    # Project overview, tech stack, and model metrics
├── 📄 WRITE_UP.md                  # Technical documentation and detailed analysis
├── 📄 pitch.md                     # Project proposal/pitch documentation
├── 📄 pre.md                       # Preliminary analysis notes
├── 📄 requirements.txt             # Python dependencies
├── 📄 packages.txt                 # Additional package specifications
├── 📄 streamlit_app.py            # Main entry point for the Streamlit app
│
├── 📄 utils.py                    # Shared utilities: model loading, SHAP computation
├── 📄 trainAll.py                 # Script to train and save all models
├── 📄 compare.py                  # Model performance comparison utility
├── 📄 inspectData.py              # Data exploration and inspection utility
│
├── 📄 depression.py               # Train/Load Depression prediction model
├── 📄 health.py                   # Train/Load Health risk prediction model
├── 📄 stress.py                   # Train/Load Stress level prediction model
│
├── models/                       # Pickled trained models
│   ├── depression.pkl            # Trained depression classifier
│   ├── health.pkl                # Trained health risk classifier
│   └── stress.pkl                # Trained stress level classifier
│
├── pages/                        # Streamlit app interface pages
│   ├── home.py                   # Welcome page
│   └── classifier.py             # Main prediction interface
│
├── charts/                       # Generated model evaluation plots
│   ├── health/                   # Performance charts for Health model
│   └── stress/                   # Performance charts for Stress model
│
├── demo/                         # Demo images/screenshots
├── .gitignore                    # Git ignore rules
│
├── [Datasets]                    # Raw training data
│   ├── Depression Student Dataset.csv
│   ├── StressLevelDataset.csv
│   └── student_health_data.csv
│
└── __pycache__/                  # Python bytecode cache (auto-generated)
```

## 🎯 Key Components

### **Core Model Files** (`*.py`)
| File | Purpose |
| :--- | :--- |
| `depression.py` | Trains/manages depression risk prediction model |
| `health.py` | Trains/manages health risk assessment model |
| `stress.py` | Trains/manages stress level classification model |
| `trainAll.py` | Batch training and serialization for all models |

### **Streamlit App** (`pages/`)
- **`home.py`**: Introduction to the project and user navigation.
- **`classifier.py`**: Primary interface for user data input and model inference, featuring SHAP-based interpretability.

### **Utility Files**
- **`utils.py`**: Core helper functions (model loading, SHAP calculation).
- **`compare.py`**: Analysis script comparing model metrics.
- **`inspectData.py`**: Exploratory data analysis tool.

### **Output Storage** (`charts/`)
Contains visual metrics (accuracy, F1-macro, ROC-AUC, Log Loss) for the trained models.

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (if not already present in /models)
python trainAll.py

# 3. Run the Streamlit app
streamlit run streamlit_app.py
```

## 📊 Model Overview

| Model | Type | Classes | Features Key |
| :--- | :--- | :--- | :--- |
| **Depression** | Binary Classifier | Yes/No | Demographics, Lifestyle, History |
| **Health** | Multiclass Classifier | Low/Moderate/High | Vital signs, Activity, Sleep |
| **Stress** | Multiclass Classifier | Low/Medium/High | Psych/Environmental Factors |

---
*Last updated: December 2026*
