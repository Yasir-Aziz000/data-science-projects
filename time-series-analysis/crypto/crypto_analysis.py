"""
crypto/crypto_analysis.py
=========================
Author: Yasir Aziz
Analyzes cryptocurrency price data:
  - Price trends and log returns
  - Volatility clustering (GARCH-style)
  - Rolling Sharpe Ratio
  - Correlation between BTC and ETH
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

sns.set_theme(style="darkgrid")
BASE      = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "crypto.csv"
OUT_DIR   = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    print("[INFO] Data missing. Run: python data/generate_data.py")
    sys.exit(1)

df = pd.read_csv(DATA_PATH, parse_dates=["date"], index_col="date")

print(f"\n{'='*55}")
print(f"  CRYPTOCURRENCY TIME-SERIES ANALYSIS")
print(f"{'='*55}")

for col in ["BTC-USD", "ETH-USD"]:
    s = df[col]
    log_ret = np.log(s / s.shift(1)).dropna()
    ann_vol = log_ret.std() * np.sqrt(365) * 100
    total_ret = (s.iloc[-1] / s.iloc[0] - 1) * 100
    sharpe = (log_ret.mean() / log_ret.std()) * np.sqrt(365)
    print(f"\n  {col}:")
    print(f"    Start price       : ${s.iloc[0]:>12,.2f}")
    print(f"    End price         : ${s.iloc[-1]:>12,.2f}")
    print(f"    Total Return      : {total_ret:>11.1f}%")
    print(f"    Annual Volatility : {ann_vol:>11.1f}%")
    print(f"    Sharpe Ratio      : {sharpe:>12.2f}")
    print(f"    Max Drawdown      : {_max_drawdown(s)*100:>11.1f}%")


def _max_drawdown(prices):
    roll_max = prices.cummax()
    drawdown = (prices - roll_max) / roll_max
    return drawdown.min()


fig, axes = plt.subplots(3, 2, figsize=(16, 13))
fig.suptitle("Cryptocurrency Analysis — BTC & ETH", fontsize=16, fontweight="bold")

colors = {"BTC-USD": "#F59E0B", "ETH-USD": "#6366F1"}

# 1. Price trends
ax = axes[0, 0]
for col, clr in colors.items():
    ax.plot(df[col], color=clr, lw=1.5, label=col)
ax.set_title("Price History")
ax.legend()
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))

# 2. Normalised (base 100)
ax = axes[0, 1]
for col, clr in colors.items():
    norm = df[col] / df[col].iloc[0] * 100
    ax.plot(norm, color=clr, lw=1.5, label=col)
ax.set_title("Normalised Returns (Base 100)")
ax.legend()
ax.set_ylabel("Index")

# 3 & 4. Log return distributions
for i, (col, clr) in enumerate(colors.items()):
    log_ret = np.log(df[col] / df[col].shift(1)).dropna()
    ax = axes[1, i]
    ax.hist(log_ret, bins=80, color=clr, alpha=0.8, edgecolor="white")
    ax.axvline(log_ret.mean(), color="red", lw=2, label=f"μ={log_ret.mean():.4f}")
    ax.set_title(f"{col} Daily Log Returns")
    ax.legend()

# 5. 30-day rolling volatility
ax = axes[2, 0]
for col, clr in colors.items():
    log_ret = np.log(df[col] / df[col].shift(1)).dropna()
    roll_vol = log_ret.rolling(30).std() * np.sqrt(365) * 100
    ax.plot(roll_vol, color=clr, lw=1.5, label=col)
ax.set_title("30-Day Rolling Annualised Volatility")
ax.yaxis.set_major_formatter(mtick.PercentFormatter())
ax.legend()

# 6. BTC vs ETH correlation scatter
ax = axes[2, 1]
btc_ret = np.log(df["BTC-USD"] / df["BTC-USD"].shift(1)).dropna()
eth_ret = np.log(df["ETH-USD"] / df["ETH-USD"].shift(1)).dropna()
corr = btc_ret.corr(eth_ret)
ax.scatter(btc_ret, eth_ret, alpha=0.3, s=8, color="#6366F1")
ax.set_xlabel("BTC Daily Returns")
ax.set_ylabel("ETH Daily Returns")
ax.set_title(f"BTC vs ETH Returns Correlation (r={corr:.3f})")

plt.tight_layout()
out = OUT_DIR / "crypto_analysis.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ Chart saved → {out}")
