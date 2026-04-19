# 🧠 Employee Performance Predictor using Data Analytics

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-orange?style=flat-square)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

> A complete end-to-end Machine Learning project that predicts employee performance using HR analytics. Built to simulate a real-world HR data science pipeline — from synthetic data generation to model deployment insights.

---

## 📌 Problem Statement

HR departments struggle to proactively identify high and low performers. Manual appraisals are subjective, infrequent, and prone to bias. This project builds a **data-driven prediction system** that:

- Identifies high-performing employees early
- Flags at-risk (low-performing) employees for targeted support
- Provides feature importance insights for HR decisions
- Simulates how an enterprise HR analytics team would operate

---

## 💼 Business Value

| Stakeholder | Benefit |
|---|---|
| HR Manager | Automate performance screening across 1000s of employees |
| Business Leader | Data-backed promotion and succession planning |
| L&D Team | Target training resources at employees who need it most |
| Finance | Reduce cost of attrition by retaining high performers |

---

## 🏗️ Project Architecture

```
Raw HR Data (Synthetic)
        │
        ▼
┌─────────────────────┐
│   Data Generation   │  ← src/data_generator.py
│  1000 employees,    │
│  17 features        │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Preprocessing     │  ← src/preprocessing.py
│  Label encoding,    │
│  null checks        │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│        EDA          │  ← src/eda.py
│  8 charts, heatmap, │
│  distributions      │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Model Training    │  ← src/model.py
│  4 ML algorithms    │
│  Cross-validation   │
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Evaluation &       │  ← Confusion matrix,
│  Insights           │    ROC curves, feature
│                     │    importance
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│   Prediction        │  ← src/predict.py
│  New employee       │
│  scoring            │
└─────────────────────┘
```

---

## 🧪 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.8+ |
| Data Manipulation | Pandas, NumPy |
| ML Models | Scikit-learn (Logistic Regression, Random Forest, Extra Trees, Gradient Boosting) |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Notebook | Jupyter |

---

## 📁 Folder Structure

```
Employee-Performance-Predictor/
│
├── data/
│   ├── employee_data.csv        ← Raw synthetic HR dataset (1000 rows)
│   └── processed_data.csv       ← Cleaned & encoded dataset
│
├── src/
│   ├── data_generator.py        ← Generate synthetic HR dataset
│   ├── preprocessing.py         ← Clean & encode data
│   ├── eda.py                   ← Exploratory Data Analysis (8 charts)
│   ├── model.py                 ← Train & evaluate 4 ML models
│   ├── predict.py               ← Predict performance for new employees
│   └── insights.py              ← HR insights dashboard chart
│
├── models/
│   ├── best_model.pkl           ← Trained Random Forest model
│   ├── scaler.pkl               ← StandardScaler for Logistic Regression
│   └── feature_names.pkl        ← Feature column order
│
├── outputs/
│   ├── model_results.csv        ← Accuracy/AUC for all models
│   └── predictions.csv          ← Prediction results for demo employees
│
├── images/                      ← All 14 generated charts (PNG)
│
├── notebooks/
│   └── Employee_Performance_Analysis.ipynb  ← Full analysis notebook
│
├── main.py                      ← Run full pipeline in one command
├── requirements.txt             ← Python dependencies
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/Anupam-Santra/Employee-Performance-Predictor.git
cd Employee-Performance-Predictor
```

### 2. Create virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Option A — Run the full pipeline (recommended)
```bash
python main.py
```

### Option B — Run each phase individually
```bash
python src/data_generator.py   # Step 1: Generate dataset
python src/preprocessing.py    # Step 2: Clean & encode
python src/eda.py               # Step 3: Exploratory analysis
python src/model.py             # Step 4: Train & evaluate models
python src/insights.py          # Step 5: HR insights dashboard
python src/predict.py           # Step 6: Predict new employees
```

### Option C — Jupyter Notebook
```bash
jupyter notebook notebooks/Employee_Performance_Analysis.ipynb
```

---

## 📊 Model Results

| Model | Accuracy | ROC-AUC | CV Accuracy |
|---|---|---|---|
| Logistic Regression | 99.50% | 99.99% | 98.50% |
| Random Forest | 93.50% | 98.35% | 88.75% |
| Extra Trees | 94.00% | 98.23% | 91.25% |
| Gradient Boosting | 95.00% | 98.81% | 90.62% |

> **Best model for deployment**: Random Forest (best balance of accuracy, interpretability, and feature importance output)

---

## 🔑 Key Features in Dataset

| Feature | Description |
|---|---|
| training_hours | Annual training hours completed |
| projects_completed | Number of projects delivered |
| satisfaction_score | Employee satisfaction (1–5) |
| last_appraisal_score | Last formal appraisal rating (1–5) |
| promotions | Number of promotions received |
| absenteeism_days | Days absent per year |
| num_certifications | Professional certifications earned |
| monthly_salary | Current salary |

---

## 📈 Sample Output

```
============================================================
  EMPLOYEE PERFORMANCE PREDICTION RESULTS
============================================================

  Employee #1
  Result     : 🌟 HIGH PERFORMER
  Confidence : 98.5%
  P(Low): 1.5%  |  P(High): 98.5%

  Employee #2
  Result     : ⚠️  LOW PERFORMER
  Confidence : 97.2%
  P(Low): 97.2%  |  P(High): 2.8%
============================================================
```

---

# Project Visuals

This project includes a series of visualizations and model evaluation metrics. Below is a detailed breakdown of the generated plots:

### 1. Data Exploration and Distribution
| Performance Distribution | Correlation Heatmap |
| :---: | :---: |
| ![Performance Distribution](images/01_performance_distribution.png) | ![Correlation Heatmap](images/02_correlation_heatmap.png) |

### 2. Performance Factors
| Training vs Performance | Departmental Performance |
| :---: | :---: |
| ![Training vs Performance](images/03_training_vs_performance.png) | ![Department Performance](images/04_department_performance.png) |

### 3. Employee Metrics
| Satisfaction Distribution | Projects vs Salary |
| :---: | :---: |
| ![Satisfaction Distribution](images/05_satisfaction_distribution.png) | ![Projects vs Salary](images/06_projects_vs_salary.png) |

### 4. Demographic & Attendance Trends
| Age Distribution | Absenteeism vs Performance |
| :---: | :---: |
| ![Age Distribution](images/07_age_distribution.png) | ![Absenteeism vs Performance](images/08_absenteeism_vs_performance.png) |

### 5. Model Evaluation
| Model Comparison | Confusion Matrix |
| :---: | :---: |
| ![Model Comparison](images/09_model_comparison.png) | ![Confusion Matrix](images/10_confusion_matrix.png) |

### 6. Advanced Analytics
| ROC Curves | Feature Importance |
| :---: | :---: |
| ![ROC Curves](images/11_roc_curves.png) | ![Feature Importance](images/12_feature_importance.png) |

### 7. Dashboards and Recommendations
| HR Insights Dashboard | HR Recommendations |
| :---: | :---: |
| ![HR Insights Dashboard](images/13_hr_insights_dashboard.png) | ![HR Recommendations](images/14_hr_recommendations.png) |

---

## 🔮 Future Improvements

- [ ] Integrate real HR dataset (IBM HR Analytics — available on Kaggle)
- [ ] Add **Employee Attrition Prediction** module
- [ ] Build **Streamlit web app** for live HR predictions
- [ ] Add **SHAP values** for explainable AI output
- [ ] Deploy to cloud (AWS / Azure / Heroku)
- [ ] Add deep learning model (Keras neural network)

---

## 🙋 Interview Talking Points

1. **Why synthetic data?** — Real HR data is confidential. Synthetic data lets us build and validate the full pipeline while demonstrating the exact same technical skills.
2. **Why Random Forest?** — Handles non-linear relationships, gives feature importance, robust to outliers, and interpretable for HR stakeholders.
3. **Most important feature?** — `last_appraisal_score`, `projects_completed`, and `training_hours` consistently rank highest in feature importance.
4. **How would this scale?** — Plug in real data, retrain model, wrap in a REST API (Flask/FastAPI), and expose to HR dashboard.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👤 Author

Built as a placement/internship portfolio project demonstrating end-to-end data science and ML engineering skills.
