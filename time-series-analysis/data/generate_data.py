"""
data/generate_data.py
=====================
Generates synthetic time-series data for stocks, crypto, and weather.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng  = np.random.default_rng(SEED)
OUT  = Path(__file__).parent

def gen_dates(start="2020-01-01", periods=1095, freq="D"):
    return pd.date_range(start=start, periods=periods, freq=freq)

# ── Stock prices (GBM) ────────────────────────────────────────────────────────
def geometric_brownian(s0, mu, sigma, n, dt=1/252):
    prices = [s0]
    for _ in range(n - 1):
        ret = mu * dt + sigma * np.sqrt(dt) * float(rng.standard_normal())
        prices.append(prices[-1] * np.exp(ret))
    return np.array(prices)

def gen_stocks():
    dates = gen_dates("2020-01-01", 1095)
    data = {
        "AAPL": geometric_brownian(150, 0.25, 0.30, 1095),
        "MSFT": geometric_brownian(220, 0.22, 0.28, 1095),
        "TSLA": geometric_brownian(800, 0.40, 0.70, 1095),
    }
    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    # Add volume
    for col in df.columns:
        df[f"{col}_vol"] = rng.integers(10_000_000, 100_000_000, size=1095)
    path = OUT / "stocks.csv"
    df.to_csv(path)
    print(f"✅ Stocks saved → {path}")
    return df

# ── Crypto prices ─────────────────────────────────────────────────────────────
def gen_crypto():
    dates = gen_dates("2020-01-01", 1095)
    data = {
        "BTC-USD": geometric_brownian(9_000, 0.80, 1.10, 1095),
        "ETH-USD": geometric_brownian(180,   0.90, 1.20, 1095),
    }
    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    path = OUT / "crypto.csv"
    df.to_csv(path)
    print(f"✅ Crypto saved → {path}")
    return df

# ── Weather ───────────────────────────────────────────────────────────────────
def gen_weather():
    dates = gen_dates("2020-01-01", 1095)
    t = np.arange(1095)
    # Temperature: sinusoidal + trend + noise
    temp = (15
            + 15 * np.sin(2 * np.pi * t / 365 - np.pi/2)   # seasonal
            + 0.003 * t                                       # trend
            + rng.normal(0, 2, 1095))                         # noise
    # Rainfall: Poisson-based
    rainfall = rng.poisson(3, 1095) * (0.5 + 0.5 * np.abs(np.sin(2*np.pi*t/365)))

    df = pd.DataFrame({"temperature_c": temp.round(1),
                        "rainfall_mm":   rainfall.round(1)},
                       index=dates)
    df.index.name = "date"
    path = OUT / "weather.csv"
    df.to_csv(path)
    print(f"✅ Weather saved → {path}")
    return df

if __name__ == "__main__":
    print("Generating time-series datasets…\n")
    gen_stocks()
    gen_crypto()
    gen_weather()
    print("\nDone! All files saved to data/")
