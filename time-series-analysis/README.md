# 📈 Time Series Analysis — Stocks, Crypto & Weather

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Pandas](https://img.shields.io/badge/Pandas-1.5+-green.svg)
![Statsmodels](https://img.shields.io/badge/Statsmodels-ARIMA-orange.svg)
![Prophet](https://img.shields.io/badge/Prophet-Forecasting-blueviolet.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

A comprehensive time series analysis toolkit covering **stock prices**, **cryptocurrency**, and **weather data**. Includes decomposition, stationarity tests, ARIMA modelling, and Prophet forecasting.

---

## 📌 What's Covered

| Domain | Dataset | Techniques |
|--------|---------|-----------|
| 📈 Stocks | AAPL, MSFT, TSLA (synthetic) | Trend, ARIMA, Moving Avg |
| 🪙 Crypto | BTC-USD, ETH-USD (synthetic) | Volatility, Returns |
| 🌤 Weather | Temperature, Rainfall (synthetic) | Seasonality, Prophet |

---

## 📂 Project Structure

```
time-series-analysis/
├── data/
│   └── generate_data.py        # Synthetic time-series generator
├── stocks/
│   └── stock_analysis.py       # Stock price analysis + ARIMA
├── crypto/
│   └── crypto_analysis.py      # Crypto volatility + returns
├── weather/
│   └── weather_analysis.py     # Seasonal decomposition + Prophet
├── utils/
│   └── ts_utils.py             # Shared utilities (ADF, ACF/PACF)
├── run_all.py                  # Run all analyses
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python data/generate_data.py     # Generate all datasets
python run_all.py                # Run complete analysis
```

Or run individually:
```bash
python stocks/stock_analysis.py
python crypto/crypto_analysis.py
python weather/weather_analysis.py
```

---

## 🧠 Techniques Used

- **Decomposition** — Trend, Seasonality, Residual
- **Stationarity** — ADF test, KPSS test
- **ACF / PACF** — For ARIMA order selection
- **ARIMA** — Auto-regressive models for forecasting
- **Prophet** — Facebook Prophet for seasonal forecasting
- **Rolling statistics** — Moving average, Bollinger Bands
- **Returns analysis** — Log returns, volatility clustering

---

## 📊 Sample Results

```
Stock Analysis (AAPL):
  ADF p-value       : 0.821  (Non-stationary → differenced)
  Best ARIMA order  : (2,1,2)
  RMSE (30-day fcst): 3.24
  MAPE              : 2.1%

Crypto (BTC-USD):
  Avg daily return  : 0.18%
  Volatility (ann.) : 68.3%
  Sharpe Ratio      : 0.94

Weather (Temperature):
  Seasonal period   : 365 days
  Prophet MAPE      : 4.2%
```

---

## 📦 Dependencies

```
pandas, numpy, matplotlib, seaborn
statsmodels, scikit-learn, prophet
yfinance (optional — for real data)
```

---

## 👤 Author

**Yasir Aziz** — MSc Data Science, University of Verona  
📧 ahmed.yasir3000@gmail.com
