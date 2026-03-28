"""
analysis/eda.py — Exploratory Data Analysis
============================================
Author: Yasir Aziz
Generates 8 publication-quality charts and prints a business summary.
"""

import os, sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

# ── Load ──────────────────────────────────────────────────────────────────────
BASE    = Path(__file__).resolve().parent.parent
DATA    = BASE / "data" / "sales_data.csv"
OUT_DIR = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

if not DATA.exists():
    print("[INFO] Data missing. Run: python data/generate_data.py")
    sys.exit(1)

df = pd.read_csv(DATA, parse_dates=["date"])
df["month"]    = df["date"].dt.to_period("M").dt.to_timestamp()
df["month_str"]= df["date"].dt.strftime("%b %Y")
df["year"]     = df["date"].dt.year
df["quarter"]  = df["date"].dt.quarter
df["week_day"] = df["date"].dt.day_name()

sns.set_theme(style="whitegrid", palette="muted")
PALETTE = sns.color_palette("Blues_r", 8)

fig, axes = plt.subplots(3, 3, figsize=(20, 16))
fig.suptitle("E-commerce Sales Analysis 2022–2023", fontsize=18,
             fontweight="bold", y=0.98)

# ── 1. Monthly revenue ────────────────────────────────────────────────────────
monthly = df.groupby("month")["revenue"].sum()
ax = axes[0, 0]
ax.fill_between(monthly.index, monthly.values, alpha=0.3, color="#2563EB")
ax.plot(monthly.index, monthly.values, color="#2563EB", lw=2.5)
ax.set_title("Monthly Revenue", fontweight="bold")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
ax.tick_params(axis="x", rotation=45)

# ── 2. Revenue by category ────────────────────────────────────────────────────
cat_rev = df.groupby("category")["revenue"].sum().sort_values()
ax = axes[0, 1]
bars = ax.barh(cat_rev.index, cat_rev.values, color=sns.color_palette("Blues_d", len(cat_rev)))
ax.set_title("Revenue by Category", fontweight="bold")
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
for bar, val in zip(bars, cat_rev.values):
    ax.text(bar.get_width() + 1000, bar.get_y() + bar.get_height()/2,
            f"${val:,.0f}", va="center", fontsize=9)

# ── 3. Orders by weekday ──────────────────────────────────────────────────────
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
wday = df["week_day"].value_counts().reindex(day_order)
ax = axes[0, 2]
ax.bar(wday.index, wday.values, color=PALETTE)
ax.set_title("Orders by Day of Week", fontweight="bold")
ax.tick_params(axis="x", rotation=45)

# ── 4. Quarterly profit ───────────────────────────────────────────────────────
qp = df.groupby(["year","quarter"])[["revenue","profit"]].sum().reset_index()
qp["label"] = qp["year"].astype(str) + " Q" + qp["quarter"].astype(str)
ax = axes[1, 0]
x = range(len(qp))
width = 0.35
ax.bar([i - width/2 for i in x], qp["revenue"], width, label="Revenue", color="#2563EB", alpha=0.8)
ax.bar([i + width/2 for i in x], qp["profit"],  width, label="Profit",  color="#16A34A", alpha=0.8)
ax.set_xticks(list(x))
ax.set_xticklabels(qp["label"], rotation=45, fontsize=8)
ax.set_title("Revenue vs Profit by Quarter", fontweight="bold")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
ax.legend()

# ── 5. Top 10 products ────────────────────────────────────────────────────────
top10 = df.groupby("product")["revenue"].sum().nlargest(10).sort_values()
ax = axes[1, 1]
ax.barh(top10.index, top10.values, color=sns.color_palette("viridis", 10))
ax.set_title("Top 10 Products by Revenue", fontweight="bold")
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))

# ── 6. Payment method distribution ───────────────────────────────────────────
pay = df["payment"].value_counts()
ax = axes[1, 2]
ax.pie(pay.values, labels=pay.index, autopct="%1.1f%%",
       colors=sns.color_palette("pastel"), startangle=140)
ax.set_title("Payment Methods", fontweight="bold")

# ── 7. Margin % by category (boxplot) ────────────────────────────────────────
ax = axes[2, 0]
sns.boxplot(data=df, x="category", y="margin_pct", ax=ax,
            palette="Blues")
ax.set_title("Profit Margin Distribution by Category", fontweight="bold")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=30)
ax.set_ylabel("Margin %")

# ── 8. Channel performance ────────────────────────────────────────────────────
ch = df.groupby("channel")[["revenue","profit"]].sum()
ax = axes[2, 1]
ch.plot(kind="bar", ax=ax, color=["#2563EB","#16A34A"], alpha=0.85)
ax.set_title("Revenue & Profit by Channel", fontweight="bold")
ax.tick_params(axis="x", rotation=30)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x/1000:.0f}k"))
ax.legend()

# ── 9. Return rate by category ────────────────────────────────────────────────
ret = df.groupby("category")["returned"].mean().sort_values() * 100
ax = axes[2, 2]
ax.bar(ret.index, ret.values,
       color=["#DC2626" if v > ret.mean() else "#16A34A" for v in ret.values])
ax.axhline(ret.mean(), color="orange", lw=1.5, linestyle="--", label=f"Avg {ret.mean():.1f}%")
ax.set_title("Return Rate by Category", fontweight="bold")
ax.set_ylabel("Return Rate %")
ax.tick_params(axis="x", rotation=30)
ax.legend()

plt.tight_layout(rect=[0, 0, 1, 0.96])
out = OUT_DIR / "eda_full_analysis.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ EDA chart saved → {out}")

# ── Business summary ──────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  📊 BUSINESS SUMMARY")
print("="*55)
print(f"  Total Revenue   : ${df['revenue'].sum():>12,.2f}")
print(f"  Total Profit    : ${df['profit'].sum():>12,.2f}")
print(f"  Avg Margin      : {df['margin_pct'].mean():>11.1f}%")
print(f"  Total Orders    : {len(df):>12,}")
print(f"  Unique Customers: {df['customer_id'].nunique():>12,}")
print(f"  Avg Order Value : ${df['revenue'].mean():>12.2f}")
print(f"  Return Rate     : {df['returned'].mean()*100:>11.1f}%")
print(f"\n  Best Category   : {df.groupby('category')['revenue'].sum().idxmax()}")
print(f"  Best Product    : {df.groupby('product')['revenue'].sum().idxmax()}")
print(f"  Best Channel    : {df.groupby('channel')['revenue'].sum().idxmax()}")
print(f"  Best Region     : {df.groupby('region')['revenue'].sum().idxmax()}")
print("="*55)
