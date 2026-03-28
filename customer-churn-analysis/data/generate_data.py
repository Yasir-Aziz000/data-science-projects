"""
data/generate_data.py
=====================
Generates a realistic synthetic telecom customer churn dataset.
~7,000 customers with 20 features. Churn rate ≈ 26%.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
rng  = np.random.default_rng(SEED)
OUT  = Path(__file__).parent
N    = 7_000


def generate():
    # ── Demographics & account ─────────────────────────────────────────────────
    senior      = rng.choice([0, 1], size=N, p=[0.84, 0.16])
    gender      = rng.choice(["Male", "Female"], size=N)
    partner     = rng.choice([0, 1], size=N, p=[0.52, 0.48])
    dependents  = rng.choice([0, 1], size=N, p=[0.70, 0.30])
    tenure      = rng.integers(1, 72, size=N)               # months

    # ── Services ───────────────────────────────────────────────────────────────
    phone_svc   = rng.choice([0, 1], size=N, p=[0.10, 0.90])
    multi_lines = np.where(phone_svc == 1,
                           rng.choice(["No", "Yes"], size=N),
                           "No phone service")
    internet    = rng.choice(["DSL", "Fiber optic", "No"],
                              size=N, p=[0.35, 0.44, 0.21])
    online_sec  = np.where(internet != "No",
                            rng.choice(["No", "Yes", "No internet service"], N, p=[0.50, 0.28, 0.22]),
                            "No internet service")
    online_bk   = np.where(internet != "No",
                            rng.choice(["No", "Yes", "No internet service"], N, p=[0.56, 0.22, 0.22]),
                            "No internet service")
    device_prot = np.where(internet != "No",
                            rng.choice(["No", "Yes", "No internet service"], N, p=[0.52, 0.26, 0.22]),
                            "No internet service")
    tech_spt    = np.where(internet != "No",
                            rng.choice(["No", "Yes", "No internet service"], N, p=[0.49, 0.29, 0.22]),
                            "No internet service")
    streaming_tv= np.where(internet != "No",
                            rng.choice(["No", "Yes", "No internet service"], N, p=[0.45, 0.33, 0.22]),
                            "No internet service")
    streaming_mv= np.where(internet != "No",
                            rng.choice(["No", "Yes", "No internet service"], N, p=[0.47, 0.31, 0.22]),
                            "No internet service")

    # ── Contract & billing ─────────────────────────────────────────────────────
    contract    = rng.choice(["Month-to-month", "One year", "Two year"],
                              size=N, p=[0.55, 0.21, 0.24])
    paperless   = rng.choice([0, 1], size=N, p=[0.41, 0.59])
    payment     = rng.choice(["Electronic check", "Mailed check",
                               "Bank transfer (auto)", "Credit card (auto)"],
                              size=N, p=[0.34, 0.23, 0.22, 0.21])

    # ── Charges ────────────────────────────────────────────────────────────────
    base_charge = (
        20 +
        (internet == "Fiber optic").astype(float) * 30 +
        (internet == "DSL").astype(float) * 15 +
        (online_sec == "Yes").astype(float) * 5 +
        (tech_spt == "Yes").astype(float) * 5 +
        (streaming_tv == "Yes").astype(float) * 5 +
        (streaming_mv == "Yes").astype(float) * 5 +
        rng.normal(0, 3, N)
    )
    monthly_charges = np.clip(base_charge.round(2), 18, 120)
    total_charges   = (monthly_charges * tenure + rng.normal(0, 20, N)).clip(18).round(2)

    # ── Churn label (logistic-ish) ─────────────────────────────────────────────
    logit = (
        -1.5
        + 1.8 * (contract == "Month-to-month").astype(float)
        - 0.5 * (contract == "Two year").astype(float)
        - 0.04 * tenure
        + 0.02 * monthly_charges
        + 0.6 * (internet == "Fiber optic").astype(float)
        + 0.5 * (payment == "Electronic check").astype(float)
        - 0.4 * (tech_spt == "Yes").astype(float)
        - 0.3 * (online_sec == "Yes").astype(float)
        + 0.3 * (paperless == 1).astype(float)
        + 0.4 * (senior == 1).astype(float)
        - 0.3 * (partner == 1).astype(float)
        + rng.normal(0, 0.5, N)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn      = (rng.random(N) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id":      [f"CUST-{i:05d}" for i in range(N)],
        "gender":           gender,
        "senior_citizen":   senior,
        "partner":          partner,
        "dependents":       dependents,
        "tenure":           tenure,
        "phone_service":    phone_svc,
        "multiple_lines":   multi_lines,
        "internet_service": internet,
        "online_security":  online_sec,
        "online_backup":    online_bk,
        "device_protection":device_prot,
        "tech_support":     tech_spt,
        "streaming_tv":     streaming_tv,
        "streaming_movies": streaming_mv,
        "contract":         contract,
        "paperless_billing":paperless,
        "payment_method":   payment,
        "monthly_charges":  monthly_charges,
        "total_charges":    total_charges,
        "churn":            churn,
    })

    out = OUT / "churn_data.csv"
    df.to_csv(out, index=False)
    print(f"✅ Generated {N:,} customer records → {out}")
    print(f"\n   Churn rate : {churn.mean()*100:.1f}%")
    print(f"   Churned    : {churn.sum():,}")
    print(f"   Retained   : {(churn == 0).sum():,}")
    print(f"\n   Contract split:")
    for c in ["Month-to-month", "One year", "Two year"]:
        print(f"     {c:<20}: {(contract==c).sum():,}")
    return df


if __name__ == "__main__":
    generate()
