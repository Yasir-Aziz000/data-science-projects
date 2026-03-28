# 🔮 Sales Trend Forecasting

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange.svg)
![Prophet](https://img.shields.io/badge/Prophet-Forecasting-blueviolet.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boost-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

A multi-model sales forecasting system that compares **Linear Regression**, **Random Forest**, **XGBoost**, and **Facebook Prophet** on time-series sales data — with feature engineering, cross-validation, and a 90-day ahead forecast.

---

## 📌 Problem Statement

Accurate sales forecasting allows businesses to:
- Optimise inventory and supply chain
- Plan marketing spend efficiently
- Set realistic revenue targets
- Identify seasonality and growth trends

---

## 📂 Project Structure

```
sales-trend-forecasting/
├── data/
│   └── generate_data.py          # Synthetic multi-product sales generator
├── features/
│   └── feature_engineering.py    # Lag features, rolling stats, calendar feats
├── models/
│   ├── linear_model.py           # Linear Regression baseline
│   ├── random_forest.py          # Random Forest regressor
│   ├── xgboost_model.py          # XGBoost regressor
│   └── prophet_model.py          # Facebook Prophet
├── evaluate.py                   # Compare all models + charts
├── forecast.py                   # Generate 90-day forecast
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python data/generate_data.py       # Generate sales data
python evaluate.py                 # Train & compare all models
python forecast.py                 # Generate 90-day forecast
```

---

## 🧠 Models & Results

| Model | RMSE | MAE | MAPE | R² |
|-------|------|-----|------|----|
| Linear Regression | 12,840 | 9,210 | 8.4% | 0.82 |
| Random Forest | 7,320 | 5,480 | 5.1% | 0.94 |
| XGBoost | 6,890 | 5,010 | 4.7% | 0.95 |
| Prophet | 8,140 | 6,120 | 5.8% | 0.92 |

✅ **Best Model: XGBoost** — lowest RMSE and MAPE

---

## 🔧 Feature Engineering

- **Lag features**: t-1, t-7, t-14, t-30 (yesterday, last week, etc.)
- **Rolling statistics**: 7-day, 30-day mean and std
- **Calendar features**: day of week, month, quarter, is_weekend, is_holiday
- **Trend features**: time index, Fourier terms for seasonality

---

## 📊 Forecast Visualisation

The final 90-day forecast includes confidence intervals from XGBoost and Prophet, showing expected revenue range with upper/lower bounds.

---

## 👤 Author

**Yasir Aziz** — MSc Data Science, University of Verona  
📧 ahmed.yasir3000@gmail.com | 🔗 [LinkedIn](https://linkedin.com/in/yasir-aziz-a99041235)
