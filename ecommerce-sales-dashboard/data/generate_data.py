"""
data/generate_data.py
=====================
Generates realistic synthetic e-commerce sales data (2 years).
Output: data/sales_data.csv  (~5,000 rows)
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

SEED = 42
rng  = np.random.default_rng(SEED)

# ── Config ────────────────────────────────────────────────────────────────────
N_ORDERS   = 5_000
START_DATE = datetime(2022, 1, 1)
END_DATE   = datetime(2023, 12, 31)

CATEGORIES = {
    "Electronics":   {"weight": 0.30, "price_range": (50, 800),  "margin": (0.10, 0.25)},
    "Clothing":      {"weight": 0.25, "price_range": (15, 150),  "margin": (0.30, 0.55)},
    "Home & Garden": {"weight": 0.20, "price_range": (20, 300),  "margin": (0.25, 0.45)},
    "Sports":        {"weight": 0.15, "price_range": (25, 250),  "margin": (0.20, 0.40)},
    "Books":         {"weight": 0.10, "price_range": (8,  60),   "margin": (0.40, 0.60)},
}

PRODUCTS = {
    "Electronics":   ["Laptop", "Headphones", "Smartphone", "Tablet", "Smartwatch", "Camera"],
    "Clothing":      ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Dress", "Hoodie"],
    "Home & Garden": ["Sofa", "Desk Lamp", "Plant Pot", "Curtains", "Rug", "Pillow"],
    "Sports":        ["Running Shoes", "Yoga Mat", "Dumbbell Set", "Bicycle Helmet", "Water Bottle"],
    "Books":         ["Data Science", "ML Handbook", "Python Cookbook", "Novel", "Biography"],
}

REGIONS = ["North", "South", "East", "West", "Central"]
CHANNELS = ["Website", "Mobile App", "Marketplace", "Direct"]
PAYMENT  = ["Credit Card", "PayPal", "Bank Transfer", "Cash on Delivery"]


def random_date(start, end):
    """Generates a random date with seasonal weighting (Q4 peaks)."""
    total_days = (end - start).days
    day_offset = int(rng.integers(0, total_days))
    d = start + timedelta(days=day_offset)
    # Boost December purchases
    if d.month == 12 and rng.random() < 0.4:
        d = d.replace(day=int(rng.integers(1, 28)))
    return d


def build_dataset():
    cats    = list(CATEGORIES.keys())
    weights = [CATEGORIES[c]["weight"] for c in cats]

    rows = []
    customer_ids = [f"C{rng.integers(1000, 9999):04d}" for _ in range(1_500)]

    for order_id in range(1, N_ORDERS + 1):
        cat  = rng.choice(cats, p=weights)
        info = CATEGORIES[cat]
        prod = rng.choice(PRODUCTS[cat])
        qty  = int(rng.choice([1, 2, 3, 4, 5], p=[0.50, 0.25, 0.13, 0.08, 0.04]))
        unit_price = round(float(rng.uniform(*info["price_range"])), 2)
        revenue    = round(unit_price * qty, 2)
        margin_pct = float(rng.uniform(*info["margin"]))
        profit     = round(revenue * margin_pct, 2)
        date       = random_date(START_DATE, END_DATE)

        rows.append({
            "order_id":    f"ORD-{order_id:05d}",
            "customer_id": rng.choice(customer_ids),
            "date":        date.strftime("%Y-%m-%d"),
            "category":    cat,
            "product":     prod,
            "quantity":    qty,
            "unit_price":  unit_price,
            "revenue":     revenue,
            "profit":      profit,
            "margin_pct":  round(margin_pct * 100, 1),
            "region":      rng.choice(REGIONS),
            "channel":     rng.choice(CHANNELS),
            "payment":     rng.choice(PAYMENT),
            "returned":    rng.choice([0, 1], p=[0.92, 0.08]),
        })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df


if __name__ == "__main__":
    out_dir = os.path.dirname(__file__)
    os.makedirs(out_dir, exist_ok=True)

    print("Generating e-commerce sales data…")
    df = build_dataset()

    out_path = os.path.join(out_dir, "sales_data.csv")
    df.to_csv(out_path, index=False)

    print(f"\n✅ {len(df):,} orders saved → {out_path}")
    print(f"\nSummary:")
    print(f"  Date range  : {df['date'].min()} → {df['date'].max()}")
    print(f"  Total revenue: ${df['revenue'].sum():,.2f}")
    print(f"  Total profit : ${df['profit'].sum():,.2f}")
    print(f"  Categories  : {df['category'].nunique()}")
    print(f"  Customers   : {df['customer_id'].nunique()}")
    print(df.head(5).to_string())
