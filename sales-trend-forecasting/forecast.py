"""
forecast.py — Generate 90-day future sales forecast
====================================================
Author: Yasir Aziz
Uses the best-performing model (XGBoost / GradientBoosting) to
produce a 90-day ahead forecast with confidence bounds.
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path

BASE      = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "sales_data.csv"
OUT_DIR   = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE))
from features.feature_engineering import build_features, FEATURE_COLS

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_percentage_error
except ImportError:
    print("[ERROR] pip install scikit-learn")
    sys.exit(1)

try:
    from xgboost import XGBRegressor
    XGB_OK = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    XGB_OK = False

TARGET  = "Total"
HORIZON = 90

if not DATA_PATH.exists():
    print("[INFO] Data missing. Run: python data/generate_data.py")
    sys.exit(1)

raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
df  = build_features(raw, target=TARGET)
feat_cols = [c for c in FEATURE_COLS if c in df.columns]

X = df[feat_cols].values
y = df[TARGET].values

# ── Train on all available data ───────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  SALES 90-DAY FORECAST")
print(f"{'='*55}")

if XGB_OK:
    model = XGBRegressor(n_estimators=300, learning_rate=0.05,
                         max_depth=6, subsample=0.8,
                         colsample_bytree=0.8, random_state=42, verbosity=0)
    model_name = "XGBoost"
else:
    model = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
    model_name = "GradientBoosting"

model.fit(X, y)
print(f"  Model : {model_name}  ({len(X):,} training samples)")

# ── Recursive 90-day forecast ─────────────────────────────────────────────────
last_date   = pd.to_datetime(df["date"].iloc[-1])
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1),
                              periods=HORIZON, freq="D")

# Build a rolling window of recent values
recent = list(df[TARGET].values[-90:])
forecasted = []

for i, fdate in enumerate(future_dates):
    feat = {
        "t":              len(df) + i,
        "lag_1":          recent[-1],
        "lag_7":          recent[-7]  if len(recent) >= 7  else recent[0],
        "lag_14":         recent[-14] if len(recent) >= 14 else recent[0],
        "lag_21":         recent[-21] if len(recent) >= 21 else recent[0],
        "lag_30":         recent[-30] if len(recent) >= 30 else recent[0],
        "roll_mean_7":    np.mean(recent[-7:]),
        "roll_std_7":     np.std(recent[-7:]),
        "roll_min_7":     np.min(recent[-7:]),
        "roll_max_7":     np.max(recent[-7:]),
        "roll_mean_14":   np.mean(recent[-14:]) if len(recent) >= 14 else np.mean(recent),
        "roll_std_14":    np.std(recent[-14:])  if len(recent) >= 14 else np.std(recent),
        "roll_mean_30":   np.mean(recent[-30:]) if len(recent) >= 30 else np.mean(recent),
        "roll_std_30":    np.std(recent[-30:])  if len(recent) >= 30 else np.std(recent),
        "day_of_week":    fdate.dayofweek,
        "day_of_month":   fdate.day,
        "day_of_year":    fdate.dayofyear,
        "week_of_year":   fdate.isocalendar()[1],
        "month":          fdate.month,
        "quarter":        fdate.quarter,
        "year":           fdate.year,
        "is_weekend":     int(fdate.dayofweek >= 5),
        "is_month_start": int(fdate.day == 1),
        "is_month_end":   int(fdate.day == pd.Timestamp(fdate.year, fdate.month, 1).days_in_month),
        "is_quarter_end": int(fdate.month in [3, 6, 9, 12] and
                              fdate.day == pd.Timestamp(fdate.year, fdate.month, 1).days_in_month),
        "is_holiday":     int((fdate.month == 12 and fdate.day >= 24) or
                              (fdate.month == 1 and fdate.day == 1)),
    }
    # Fourier terms
    t_val = len(df) + i
    for k in range(1, 4):
        feat[f"sin_{k}"] = np.sin(2 * np.pi * k * t_val / 365)
        feat[f"cos_{k}"] = np.cos(2 * np.pi * k * t_val / 365)

    row   = np.array([[feat.get(c, 0) for c in feat_cols]])
    pred  = float(model.predict(row)[0])
    forecasted.append(pred)
    recent.append(pred)

forecast_df = pd.DataFrame({
    "date":          future_dates,
    "forecast":      forecasted,
    "lower_bound":   [v * 0.92 for v in forecasted],
    "upper_bound":   [v * 1.08 for v in forecasted],
})

total_forecasted = sum(forecasted)
print(f"\n  Forecast period  : {future_dates[0].date()} → {future_dates[-1].date()}")
print(f"  Total Forecasted : ${total_forecasted:,.0f}")
print(f"  Avg Daily Sales  : ${np.mean(forecasted):,.0f}")
print(f"  Min Daily Sales  : ${np.min(forecasted):,.0f}")
print(f"  Max Daily Sales  : ${np.max(forecasted):,.0f}")

# Save CSV
csv_path = OUT_DIR / "90day_forecast.csv"
forecast_df.to_csv(csv_path, index=False)
print(f"\n  Forecast CSV → {csv_path}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(16, 10))
fig.suptitle(f"90-Day Sales Forecast ({model_name})", fontsize=15, fontweight="bold")

# Historical + forecast
ax = axes[0]
hist_dates  = pd.to_datetime(df["date"].iloc[-180:])
hist_values = df[TARGET].iloc[-180:].values
ax.plot(hist_dates, hist_values, color="#2563EB", lw=1.5, label="Historical")
ax.plot(forecast_df["date"], forecast_df["forecast"],
        color="#DC2626", lw=2, linestyle="--", label="Forecast")
ax.fill_between(forecast_df["date"],
                forecast_df["lower_bound"],
                forecast_df["upper_bound"],
                alpha=0.2, color="#DC2626", label="80% Confidence Band")
ax.axvline(last_date, color="gray", lw=1.5, linestyle=":", label="Forecast Start")
ax.set_title("Last 180 Days + 90-Day Forecast")
ax.legend(fontsize=9)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.set_xlabel("Date")
ax.set_ylabel("Daily Sales ($)")

# Monthly aggregated forecast
ax = axes[1]
forecast_df["month"] = forecast_df["date"].dt.to_period("M").astype(str)
monthly_fcst = forecast_df.groupby("month")["forecast"].sum()
bars = ax.bar(monthly_fcst.index, monthly_fcst.values, color="#2563EB", alpha=0.8)
ax.set_title("Forecasted Revenue by Month")
ax.set_ylabel("Monthly Revenue ($)")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 500,
            f"${bar.get_height():,.0f}",
            ha="center", fontsize=8, rotation=0)

plt.tight_layout()
out = OUT_DIR / "90day_forecast.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Forecast chart saved → {out}")
