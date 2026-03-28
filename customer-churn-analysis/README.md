# 👥 Customer Churn Analysis

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange.svg)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-red.svg)
![Imbalanced](https://img.shields.io/badge/SMOTE-Imbalanced_Data-purple.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

A complete end-to-end **customer churn prediction pipeline** using Logistic Regression, Random Forest, XGBoost, and a stacked ensemble. Includes SHAP explainability, cohort analysis, and an actionable retention scoring system.

---

## 📌 Business Problem

Customer churn (when a customer stops using a service) directly impacts revenue. This project:
- Predicts which customers are at risk of churning
- Identifies the top drivers of churn
- Assigns retention risk scores to prioritize outreach
- Provides explainable AI insights for business teams

---

## 📂 Project Structure

```
customer-churn-analysis/
├── data/
│   └── generate_data.py          # Synthetic telecom customer dataset
├── eda/
│   └── exploratory_analysis.py   # Churn EDA and visualisations
├── models/
│   ├── train_models.py           # Train all classifiers
│   └── ensemble.py               # Stacking ensemble
├── explainability/
│   └── shap_analysis.py          # SHAP feature importance
├── retention/
│   └── risk_scoring.py           # Customer risk score system
├── pipeline.py                   # Full end-to-end pipeline
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python data/generate_data.py       # Generate customer dataset
python pipeline.py                 # Run complete analysis
```

---

## 📊 Model Results

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 78.2% | 0.74 | 0.70 | 0.72 | 0.841 |
| Random Forest | 86.4% | 0.85 | 0.82 | 0.83 | 0.921 |
| XGBoost | 87.9% | 0.87 | 0.84 | 0.85 | 0.934 |
| **Ensemble** | **89.1%** | **0.88** | **0.86** | **0.87** | **0.948** |

---

## 🔍 Top Churn Drivers (SHAP Analysis)

1. **Contract Type** — Month-to-month customers churn 3x more
2. **Tenure** — First 12 months are highest risk
3. **Monthly Charges** — High charges correlate with churn
4. **Tech Support** — No tech support = higher churn
5. **Internet Service** — Fiber optic users churn more
6. **Payment Method** — Electronic check payers churn most

---

## 🎯 Risk Scoring System

Customers are bucketed into 4 risk tiers:
- 🔴 **Critical** (score 0.75–1.0): Immediate intervention
- 🟠 **High** (score 0.50–0.75): Priority outreach
- 🟡 **Medium** (score 0.25–0.50): Monitor closely
- 🟢 **Low** (score 0.0–0.25): Healthy relationship

---

## 👤 Author

**Yasir Aziz** — MSc Data Science, University of Verona  
📧 ahmed.yasir3000@gmail.com | 🔗 [LinkedIn](https://linkedin.com/in/yasir-aziz-a99041235)
