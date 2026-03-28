"""
data/generate_data.py
=====================
Generates 3 years of daily multi-product sales data with:
  - Weekly seasonality (weekend peaks)
  - Yearly seasonality (holiday season)
  - Upward growth trend
  - Random promotional spikes
  - Occasional anomalies
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng  = np.random.default_rng(SEED)
OUT  = Path(__file__).parent

# ── Parameters ────────────────────────────────────────────────────────────────
N_DAYS    = 3 * 365          # 3 years
START     = "2021-01-01"
PRODUCTS  = ["Product_A", "Product_B", "Product_C", "Total"]

PROMO_DAYS = [30, 60, 120, 180, 210, 270, 360, 400, 450, 540,
              600, 650, 730, 800, 900, 950, 1000]


def make_sales_series(base: float, trend: float, noise_std: float,
                      weekend_boost: float, xmas_boost: float,
                      dates: pd.DatetimeIndex) -> np.ndarray:
    t       = np.arange(N_DAYS)
    # Trend
    series  = base + trend * t
    # Weekly seasonality
    dow     = dates.dayofweek.values
    series += weekend_boost * (dow >= 5)
    # Yearly seasonality (peak in Dec)
    series += xmas_boost * np.sin(2 * np.pi * dates.dayofyear.values / 365 - np.pi / 2 + np.pi)
    series += (xmas_boost * 0.5) * (dates.month.values == 12)
    # Promotions
    for d in PROMO_DAYS:
        if d < N_DAYS:
            series[d:d+7] *= 1.25 + rng.random() * 0.3
    # Noise
    series += rng.normal(0, noise_std, N_DAYS)
    # Clip negatives
    return np.maximum(series, 0).round(2)


def generate():
    dates = pd.date_range(start=START, periods=N_DAYS, freq="D")

    prod_a = make_sales_series(8_000, 4.0, 600, 1_500, 3_000, dates)
    prod_b = make_sales_series(5_000, 2.5, 400, 800,   2_000, dates)
    prod_c = make_sales_series(3_000, 1.5, 300, 500,   1_000, dates)
    total  = prod_a + prod_b + prod_c

    df = pd.DataFrame({
        "date":      dates,
        "Product_A": prod_a,
        "Product_B": prod_b,
        "Product_C": prod_c,
        "Total":     total,
        "day_of_week": dates.dayofweek,
        "month":       dates.month,
        "quarter":     dates.quarter,
        "year":        dates.year,
        "day_of_year": dates.dayofyear,
        "is_weekend":  (dates.dayofweek >= 5).astype(int),
    })

    out = OUT / "sales_data.csv"
    df.to_csv(out, index=False)
    print(f"✅ Generated {N_DAYS} days of sales data → {out}")
    print(f"\n   Total revenue range: ${total.min():,.0f} – ${total.max():,.0f}")
    print(f"   Mean daily total  : ${total.mean():,.0f}")
    return df


if __name__ == "__main__":
    generate()
