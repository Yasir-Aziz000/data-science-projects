"""
evaluate.py — Train & compare all forecasting models
=====================================================
Author: Yasir Aziz
Trains LinearRegression, RandomForest, XGBoost on the same train/test
split, prints a comparison table, and saves charts.
"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE      = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "sales_data.csv"
OUT_DIR   = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(BASE))
from features.feature_engineering import build_features, FEATURE_COLS

# ── Sklearn imports ───────────────────────────────────────────────────────────
try:
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                                 mean_absolute_percentage_error, r2_score)
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score
except ImportError:
    print("[ERROR] pip install scikit-learn")
    sys.exit(1)

try:
    from xgboost import XGBRegressor
    XGB_OK = True
except ImportError:
    XGB_OK = False
    print("[INFO] XGBoost not installed — using GradientBoosting. pip install xgboost")

TARGET = "Total"

# ── Load & feature-engineer ───────────────────────────────────────────────────
if not DATA_PATH.exists():
    print("[INFO] Data missing. Run: python data/generate_data.py")
    sys.exit(1)

raw = pd.read_csv(DATA_PATH, parse_dates=["date"])
df  = build_features(raw, target=TARGET)

# Available feature cols (subset to those actually present)
feat_cols = [c for c in FEATURE_COLS if c in df.columns]
X = df[feat_cols].values
y = df[TARGET].values

# ── Train / Test split (last 90 days = test) ──────────────────────────────────
HORIZON  = 90
X_train, X_test = X[:-HORIZON], X[-HORIZON:]
y_train, y_test = y[:-HORIZON], y[-HORIZON:]
dates_test = df["date"].iloc[-HORIZON:] if "date" in df.columns else None

# Scale for linear model
scaler  = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train)
X_te_sc = scaler.transform(X_test)

print(f"\n{'='*60}")
print(f"  SALES TREND FORECASTING — MODEL COMPARISON")
print(f"{'='*60}")
print(f"  Training samples : {len(X_train):,}")
print(f"  Test samples     : {len(X_test):,}  (last {HORIZON} days)")
print(f"  Features used    : {len(feat_cols)}")
print()

# ── Models ────────────────────────────────────────────────────────────────────
models = {
    "Ridge Regression": Ridge(alpha=10.0),
    "Random Forest":    RandomForestRegressor(n_estimators=200, max_depth=8,
                                              random_state=42, n_jobs=-1),
}
if XGB_OK:
    models["XGBoost"] = XGBRegressor(n_estimators=300, learning_rate=0.05,
                                     max_depth=6, subsample=0.8,
                                     colsample_bytree=0.8, random_state=42,
                                     verbosity=0)
else:
    models["GradientBoosting"] = GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)

results  = {}
preds    = {}

for name, model in models.items():
    if name == "Ridge Regression":
        model.fit(X_tr_sc, y_train)
        pred = model.predict(X_te_sc)
    else:
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae  = mean_absolute_error(y_test, pred)
    mape = mean_absolute_percentage_error(y_test, pred) * 100
    r2   = r2_score(y_test, pred)

    results[name] = {"RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R²": r2}
    preds[name]   = pred

    print(f"  {name:<22} RMSE={rmse:>8,.0f}  MAE={mae:>8,.0f}  "
          f"MAPE={mape:>5.2f}%  R²={r2:.4f}")

# ── Results table ─────────────────────────────────────────────────────────────
res_df = pd.DataFrame(results).T.sort_values("RMSE")
best   = res_df.index[0]
print(f"\n  🏆 Best model: {best} (lowest RMSE)\n")
print(res_df.round(2).to_string())

# ── Plots ─────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(3, 2, figsize=(18, 15))
fig.suptitle("Sales Trend Forecasting — Model Comparison", fontsize=16, fontweight="bold")

pal   = ["#2563EB", "#16A34A", "#D97706", "#DC2626"]
names = list(preds.keys())

# 1. Full training series
ax = axes[0, 0]
ax.plot(df["date"] if "date" in df.columns else np.arange(len(df)),
        df[TARGET], color="#2563EB", lw=0.8, alpha=0.7)
ax.plot(df["date"].iloc[:-HORIZON] if "date" in df.columns else np.arange(len(df)-HORIZON),
        y_train, color="#2563EB", lw=1.2)
ax.set_title("Full Sales Series (Training Data)")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.set_xlabel("Date")

# 2. All model forecasts vs actual
ax = axes[0, 1]
x_idx = dates_test if dates_test is not None else np.arange(HORIZON)
ax.plot(x_idx, y_test, color="black", lw=2, label="Actual", zorder=5)
for (name, pred), clr in zip(preds.items(), pal):
    ax.plot(x_idx, pred, lw=1.5, linestyle="--", label=name, color=clr)
ax.set_title(f"All Models vs Actual (Last {HORIZON} Days)")
ax.legend(fontsize=8)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))

# 3 & 4. Individual best two models
for i, (name, clr) in enumerate(zip(names[:2], pal[:2])):
    ax = axes[1, i]
    ax.plot(x_idx, y_test,    color="black", lw=2,   label="Actual", zorder=5)
    ax.plot(x_idx, preds[name], color=clr, lw=2, linestyle="--", label=name)
    ax.fill_between(x_idx,
                    preds[name] * 0.93,
                    preds[name] * 1.07,
                    alpha=0.15, color=clr, label="±7% Band")
    r2 = results[name]["R²"]
    mape = results[name]["MAPE (%)"]
    ax.set_title(f"{name}\nR²={r2:.3f}  MAPE={mape:.1f}%")
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))

# 5. Metrics bar chart
ax = axes[2, 0]
metric_df = res_df[["RMSE"]].copy()
bars = ax.bar(metric_df.index, metric_df["RMSE"],
              color=[pal[i] for i in range(len(metric_df))])
ax.set_title("RMSE Comparison (lower = better)")
ax.set_ylabel("RMSE ($)")
ax.tick_params(axis="x", rotation=15)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"${bar.get_height():,.0f}",
            ha="center", fontsize=9)

# 6. Feature importance (Random Forest)
ax = axes[2, 1]
rf = models.get("Random Forest")
if rf and hasattr(rf, "feature_importances_"):
    imp = pd.Series(rf.feature_importances_, index=feat_cols).nlargest(15).sort_values()
    ax.barh(imp.index, imp.values, color="#2563EB", alpha=0.8)
    ax.set_title("Top 15 Feature Importances (Random Forest)")
    ax.set_xlabel("Importance")
else:
    ax.text(0.5, 0.5, "Feature importance\nnot available",
            ha="center", va="center", transform=ax.transAxes)

plt.tight_layout()
out = OUT_DIR / "model_comparison.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ Chart saved → {out}")

# Save metrics CSV
res_df.to_csv(OUT_DIR / "model_metrics.csv")
print(f"✅ Metrics saved → {OUT_DIR / 'model_metrics.csv'}")
