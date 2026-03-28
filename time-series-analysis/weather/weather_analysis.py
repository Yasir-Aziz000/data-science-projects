"""
weather/weather_analysis.py
============================
Author: Yasir Aziz
Time-series analysis of weather data:
  - Seasonal decomposition
  - Prophet forecasting
  - Temperature trend detection
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import adfuller
except ImportError:
    print("[ERROR] pip install statsmodels")
    sys.exit(1)

sns.set_theme(style="whitegrid")
BASE      = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "weather.csv"
OUT_DIR   = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    print("[INFO] Data missing. Run: python data/generate_data.py")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, parse_dates=["date"], index_col="date")
temp     = df["temperature_c"]
rainfall = df["rainfall_mm"]

# ── Stats ─────────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  WEATHER TIME-SERIES ANALYSIS")
print(f"{'='*55}")
print(f"  Period        : {df.index[0].date()} → {df.index[-1].date()}")
print(f"  Avg Temp      : {temp.mean():.1f}°C")
print(f"  Min / Max Temp: {temp.min():.1f}°C / {temp.max():.1f}°C")
print(f"  Annual Rainfall: {rainfall.resample('Y').sum().mean():.0f} mm")

# ── Decomposition ─────────────────────────────────────────────────────────────
decomp = seasonal_decompose(temp, model="additive", period=365, extrapolate_trend="freq")

# ── Prophet forecast ──────────────────────────────────────────────────────────
PROPHET_OK = False
try:
    from prophet import Prophet
    prophet_df = df.reset_index().rename(columns={"date": "ds", "temperature_c": "y"})
    prophet_df = prophet_df[["ds", "y"]]

    m = Prophet(yearly_seasonality=True, weekly_seasonality=False,
                daily_seasonality=False, uncertainty_samples=200)
    m.fit(prophet_df[:-90])

    future   = m.make_future_dataframe(periods=180)
    forecast = m.predict(future)
    PROPHET_OK = True
    print("  Prophet model fitted successfully ✅")
except ImportError:
    print("  [INFO] Prophet not installed — skipping. pip install prophet")
except Exception as e:
    print(f"  [WARN] Prophet error: {e}")

# ── Plot ──────────────────────────────────────────────────────────────────────
n_rows = 4 if PROPHET_OK else 3
fig, axes = plt.subplots(n_rows, 2, figsize=(16, 4 * n_rows))
fig.suptitle("Weather Time-Series Analysis", fontsize=16, fontweight="bold")

# 1. Raw temperature
axes[0, 0].plot(temp, color="#EF4444", lw=0.8, alpha=0.7)
axes[0, 0].plot(temp.rolling(30).mean(), color="#B91C1C", lw=2, label="30-day MA")
axes[0, 0].set_title("Daily Temperature (°C)")
axes[0, 0].legend()
axes[0, 0].set_ylabel("°C")

# 2. Rainfall
axes[0, 1].bar(rainfall.index, rainfall.values, color="#3B82F6", alpha=0.5, width=1)
axes[0, 1].plot(rainfall.rolling(30).mean(), color="#1D4ED8", lw=2, label="30-day MA")
axes[0, 1].set_title("Daily Rainfall (mm)")
axes[0, 1].legend()

# 3. Trend component
axes[1, 0].plot(decomp.trend, color="#7C3AED", lw=1.5)
axes[1, 0].set_title("Trend Component")
axes[1, 0].set_ylabel("°C")

# 4. Seasonal component
axes[1, 1].plot(decomp.seasonal[:365], color="#D97706", lw=1.5)
axes[1, 1].set_title("Seasonal Component (1 Year)")
axes[1, 1].set_ylabel("°C")

# 5. Monthly average temperature (heatmap)
monthly_avg = temp.resample("M").mean().to_frame()
monthly_avg["year"]  = monthly_avg.index.year
monthly_avg["month"] = monthly_avg.index.month
pivot = monthly_avg.pivot_table(values="temperature_c", index="year", columns="month")
sns.heatmap(pivot, ax=axes[2, 0], cmap="RdYlBu_r", annot=True, fmt=".1f",
            cbar_kws={"label": "°C"})
axes[2, 0].set_title("Monthly Avg Temperature Heatmap")
axes[2, 0].set_xlabel("Month")

# 6. Residuals
axes[2, 1].plot(decomp.resid, color="#6B7280", lw=0.8, alpha=0.7)
axes[2, 1].axhline(0, color="red", lw=1)
axes[2, 1].set_title("Residuals")

# 7 & 8. Prophet forecast
if PROPHET_OK:
    axes[3, 0].plot(prophet_df["ds"], prophet_df["y"], color="#EF4444",
                    lw=0.8, alpha=0.6, label="Actual")
    axes[3, 0].plot(forecast["ds"], forecast["yhat"], color="#1D4ED8",
                    lw=1.5, linestyle="--", label="Prophet Forecast")
    axes[3, 0].fill_between(forecast["ds"],
                             forecast["yhat_lower"],
                             forecast["yhat_upper"],
                             alpha=0.2, color="#3B82F6", label="95% CI")
    axes[3, 0].set_title("Prophet Forecast (180 days ahead)")
    axes[3, 0].legend(fontsize=8)

    # Components
    axes[3, 1].plot(forecast["ds"], forecast["yearly"], color="#D97706", lw=1.5)
    axes[3, 1].set_title("Prophet Yearly Seasonality Component")

plt.tight_layout()
out = OUT_DIR / "weather_analysis.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ Chart saved → {out}")
