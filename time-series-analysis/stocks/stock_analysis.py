"""
stocks/stock_analysis.py
========================
Author: Yasir Aziz
Performs full time-series analysis on stock price data:
  - Trend & decomposition
  - ADF stationarity test
  - ACF / PACF plots
  - ARIMA model + 30-day forecast
  - Bollinger Bands
"""

import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from pathlib import Path

try:
    from statsmodels.tsa.stattools import adfuller, acf, pacf
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.arima.model import ARIMA
    from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
except ImportError:
    print("[ERROR] pip install statsmodels scikit-learn")
    sys.exit(1)

sns.set_theme(style="whitegrid")
BASE      = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "stocks.csv"
OUT_DIR   = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    print("[INFO] Data missing. Run: python data/generate_data.py")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, parse_dates=["date"], index_col="date")

# Use AAPL for deep analysis
ticker = "AAPL"
series = df[ticker].dropna()

print(f"\n{'='*55}")
print(f"  STOCK TIME-SERIES ANALYSIS — {ticker}")
print(f"{'='*55}")
print(f"  Period : {series.index[0].date()} → {series.index[-1].date()}")
print(f"  Points : {len(series)}")
print(f"  Min    : ${series.min():.2f}")
print(f"  Max    : ${series.max():.2f}")
print(f"  Mean   : ${series.mean():.2f}\n")

# ── ADF Test ──────────────────────────────────────────────────────────────────
adf_result = adfuller(series)
print("─ ADF Stationarity Test ─")
print(f"  ADF Statistic : {adf_result[0]:.4f}")
print(f"  p-value       : {adf_result[1]:.4f}")
print(f"  Result        : {'Stationary ✅' if adf_result[1] < 0.05 else 'Non-stationary ⚠️  (differencing required)'}\n")

# ── Differencing ─────────────────────────────────────────────────────────────
series_diff = series.diff().dropna()
adf2 = adfuller(series_diff)
print("─ ADF after 1st Differencing ─")
print(f"  p-value: {adf2[1]:.4f} → {'Stationary ✅' if adf2[1] < 0.05 else 'Still non-stationary'}\n")

# ── ARIMA Model ───────────────────────────────────────────────────────────────
print("─ Fitting ARIMA(2,1,2) ─")
train = series[:-30]
test  = series[-30:]

try:
    model  = ARIMA(train, order=(2, 1, 2))
    fitted = model.fit()
    forecast = fitted.forecast(steps=30)

    rmse = np.sqrt(mean_squared_error(test, forecast))
    mape = mean_absolute_percentage_error(test, forecast) * 100
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAPE : {mape:.2f}%")
    ARIMA_OK = True
except Exception as e:
    print(f"  ARIMA fitting failed: {e}")
    ARIMA_OK = False

# ── Bollinger Bands ───────────────────────────────────────────────────────────
window = 20
rolling_mean = series.rolling(window).mean()
rolling_std  = series.rolling(window).std()
upper_band   = rolling_mean + 2 * rolling_std
lower_band   = rolling_mean - 2 * rolling_std

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle(f"Stock Time-Series Analysis — {ticker}", fontsize=16, fontweight="bold")

# 1. Price + Bollinger Bands
ax = axes[0, 0]
ax.plot(series, color="#2563EB", lw=1.2, label="Price")
ax.plot(rolling_mean, color="orange", lw=1.5, label="20-day MA")
ax.fill_between(series.index, lower_band, upper_band, alpha=0.15, color="orange",
                label="Bollinger Bands")
ax.set_title(f"{ticker} Price + Bollinger Bands")
ax.legend(fontsize=8)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.0f}"))

# 2. Multi-stock comparison (normalised)
ax = axes[0, 1]
for col, clr in zip(["AAPL","MSFT","TSLA"], ["#2563EB","#16A34A","#DC2626"]):
    norm = df[col] / df[col].iloc[0] * 100
    ax.plot(norm, color=clr, lw=1.2, label=col)
ax.set_title("Normalised Price Comparison (Base 100)")
ax.legend()
ax.set_ylabel("Index")

# 3. Decomposition
try:
    decomp = seasonal_decompose(series, model="multiplicative", period=252)
    axes[1, 0].plot(decomp.trend, color="#7C3AED", lw=1.5)
    axes[1, 0].set_title("Trend Component")
    axes[1, 1].plot(decomp.seasonal[:252], color="#D97706", lw=1.5)
    axes[1, 1].set_title("Seasonal Component (1 Year)")
except Exception:
    axes[1, 0].plot(rolling_mean, color="#7C3AED", lw=1.5)
    axes[1, 0].set_title("30-day Moving Average (Trend)")

# 4. Daily log returns
log_ret = np.log(series / series.shift(1)).dropna()
axes[2, 0].hist(log_ret, bins=60, color="#2563EB", alpha=0.75, edgecolor="white")
axes[2, 0].axvline(log_ret.mean(), color="red", lw=2, label=f"Mean: {log_ret.mean():.4f}")
axes[2, 0].set_title("Distribution of Daily Log Returns")
axes[2, 0].legend()

# 5. ARIMA forecast
ax = axes[2, 1]
if ARIMA_OK:
    ax.plot(train[-90:], color="#2563EB", lw=1.5, label="Train")
    ax.plot(test,        color="#16A34A", lw=1.5, label="Actual")
    ax.plot(test.index,  forecast,        color="#DC2626", lw=1.5,
            linestyle="--", label="ARIMA Forecast")
    ax.set_title(f"ARIMA(2,1,2) 30-Day Forecast\nRMSE={rmse:.2f}, MAPE={mape:.1f}%")
    ax.legend()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:.0f}"))
else:
    ax.plot(series[-90:], color="#2563EB", lw=1.5)
    ax.set_title("Price (last 90 days)")

plt.tight_layout()
out = OUT_DIR / f"{ticker}_analysis.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ Chart saved → {out}")
