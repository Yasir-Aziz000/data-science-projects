"""
pipeline.py — End-to-End Customer Churn Analysis Pipeline
=========================================================
Author: Yasir Aziz

Runs:
  1. Data loading & preprocessing
  2. Exploratory data analysis (EDA)
  3. Model training (Logistic, RF, XGBoost)
  4. Evaluation & comparison
  5. SHAP explainability
  6. Customer risk scoring
"""

import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

BASE      = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "churn_data.csv"
OUT_DIR   = BASE / "results"
OUT_DIR.mkdir(exist_ok=True)

# ── Dependency checks ──────────────────────────────────────────────────────────
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.metrics import (classification_report, confusion_matrix,
                                 roc_auc_score, roc_curve, precision_recall_curve,
                                 average_precision_score, f1_score)
    from sklearn.pipeline import Pipeline
    from sklearn.impute import SimpleImputer
except ImportError:
    print("[ERROR] pip install scikit-learn")
    sys.exit(1)

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    XGB_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False
    print("[INFO] SHAP not installed — skipping explainability. pip install shap")

sns.set_theme(style="whitegrid")

# ═══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREPROCESS
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"  CUSTOMER CHURN ANALYSIS PIPELINE")
print(f"{'='*60}")

if not DATA_PATH.exists():
    print("[INFO] Data missing. Run: python data/generate_data.py")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
print(f"\n[1/6] Data loaded: {df.shape[0]:,} customers, {df.shape[1]} features")
print(f"      Churn rate : {df['churn'].mean()*100:.1f}%")

# Encode categoricals
cat_cols = df.select_dtypes("object").columns.tolist()
cat_cols = [c for c in cat_cols if c != "customer_id"]

le_dict = {}
df_enc  = df.copy()
for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))
    le_dict[col] = le

FEATURE_COLS = [c for c in df_enc.columns if c not in ["customer_id", "churn"]]
X = df_enc[FEATURE_COLS].values
y = df_enc["churn"].values

# ═══════════════════════════════════════════════════════════════════════════════
# 2. EDA
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[2/6] Running EDA…")

fig, axes = plt.subplots(3, 3, figsize=(18, 14))
fig.suptitle("Customer Churn — Exploratory Data Analysis", fontsize=16, fontweight="bold")

churn_labels = ["Retained", "Churned"]
churn_colors = ["#16A34A", "#DC2626"]

# 1. Churn distribution
ax = axes[0, 0]
counts = df["churn"].value_counts()
ax.pie(counts.values, labels=churn_labels, autopct="%1.1f%%",
       colors=churn_colors, startangle=90, explode=(0, 0.05))
ax.set_title("Overall Churn Rate")

# 2. Churn by contract type
ax = axes[0, 1]
ct = df.groupby("contract")["churn"].mean() * 100
bars = ax.bar(ct.index, ct.values,
              color=["#DC2626" if v > 20 else "#16A34A" for v in ct.values])
ax.set_title("Churn Rate by Contract Type")
ax.set_ylabel("Churn Rate (%)")
ax.tick_params(axis="x", rotation=15)
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%", ha="center", fontsize=9)

# 3. Tenure distribution by churn
ax = axes[0, 2]
for churn_val, label, clr in zip([0, 1], churn_labels, churn_colors):
    subset = df[df["churn"] == churn_val]["tenure"]
    ax.hist(subset, bins=30, alpha=0.6, color=clr, label=label, density=True)
ax.set_title("Tenure Distribution by Churn")
ax.set_xlabel("Tenure (months)")
ax.legend()

# 4. Monthly charges by churn
ax = axes[1, 0]
for churn_val, label, clr in zip([0, 1], churn_labels, churn_colors):
    subset = df[df["churn"] == churn_val]["monthly_charges"]
    ax.hist(subset, bins=30, alpha=0.6, color=clr, label=label, density=True)
ax.set_title("Monthly Charges by Churn")
ax.set_xlabel("Monthly Charges ($)")
ax.legend()

# 5. Churn by internet service
ax = axes[1, 1]
is_churn = df.groupby("internet_service")["churn"].mean() * 100
bars = ax.bar(is_churn.index, is_churn.values, color=["#3B82F6","#DC2626","#16A34A"])
ax.set_title("Churn Rate by Internet Service")
ax.set_ylabel("Churn Rate (%)")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%", ha="center", fontsize=9)

# 6. Churn by payment method
ax = axes[1, 2]
pm_churn = df.groupby("payment_method")["churn"].mean().sort_values(ascending=False) * 100
ax.barh(pm_churn.index, pm_churn.values,
        color=["#DC2626" if v > 25 else "#16A34A" for v in pm_churn.values])
ax.set_title("Churn Rate by Payment Method")
ax.set_xlabel("Churn Rate (%)")

# 7. Churn by senior citizen
ax = axes[2, 0]
sc = df.groupby("senior_citizen")["churn"].mean() * 100
ax.bar(["Non-Senior", "Senior"], sc.values, color=["#16A34A", "#DC2626"])
ax.set_title("Churn Rate: Senior vs Non-Senior")
ax.set_ylabel("Churn Rate (%)")
for i, v in enumerate(sc.values):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=10)

# 8. Correlation heatmap (numeric features)
ax = axes[2, 1]
num_cols = ["tenure","monthly_charges","total_charges","churn",
            "senior_citizen","partner","dependents","phone_service","paperless_billing"]
corr = df_enc[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
ax.set_title("Feature Correlation Heatmap")
ax.tick_params(axis="x", rotation=45, labelsize=7)
ax.tick_params(axis="y", labelsize=7)

# 9. Churn vs tech support
ax = axes[2, 2]
ts_churn = df.groupby("tech_support")["churn"].mean() * 100
ax.bar(ts_churn.index, ts_churn.values,
       color=["#DC2626" if v > 20 else "#16A34A" for v in ts_churn.values])
ax.set_title("Churn Rate by Tech Support")
ax.set_ylabel("Churn Rate (%)")
ax.tick_params(axis="x", rotation=15)
for i, v in enumerate(ts_churn.values):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)

plt.tight_layout()
eda_path = OUT_DIR / "eda_churn.png"
plt.savefig(eda_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"      EDA saved → {eda_path}")

# ═══════════════════════════════════════════════════════════════════════════════
# 3. TRAIN / TEST SPLIT
# ═══════════════════════════════════════════════════════════════════════════════
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_train)
X_te_sc  = scaler.transform(X_test)

print(f"\n[3/6] Train/test split: {len(X_train):,} train / {len(X_test):,} test")

# ═══════════════════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[4/6] Training models…\n")

if XGB_OK:
    booster = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                             subsample=0.8, colsample_bytree=0.8,
                             use_label_encoder=False, eval_metric="logloss",
                             random_state=42, verbosity=0)
    boost_name = "XGBoost"
else:
    booster = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05,
                                          max_depth=5, random_state=42)
    boost_name = "GradientBoosting"

MODELS = {
    "Logistic Regression": (LogisticRegression(max_iter=1000, C=1.0, random_state=42),
                             X_tr_sc, X_te_sc),
    "Random Forest":       (RandomForestClassifier(n_estimators=200, max_depth=10,
                                                    class_weight="balanced",
                                                    random_state=42, n_jobs=-1),
                             X_train, X_test),
    boost_name:            (booster, X_train, X_test),
}

results   = {}
roc_data  = {}
pr_data   = {}
trained_m = {}

for name, (model, Xtr, Xte) in MODELS.items():
    model.fit(Xtr, y_train)
    prob  = model.predict_proba(Xte)[:, 1]
    pred  = model.predict(Xte)

    auc  = roc_auc_score(y_test, prob)
    ap   = average_precision_score(y_test, prob)
    f1   = f1_score(y_test, pred)
    rep  = classification_report(y_test, pred, output_dict=True)

    results[name] = {
        "Accuracy":  rep["accuracy"],
        "Precision": rep["1"]["precision"],
        "Recall":    rep["1"]["recall"],
        "F1":        f1,
        "AUC-ROC":   auc,
        "AP":        ap,
    }
    fpr, tpr, _ = roc_curve(y_test, prob)
    prec, rec, _ = precision_recall_curve(y_test, prob)
    roc_data[name]  = (fpr, tpr)
    pr_data[name]   = (prec, rec)
    trained_m[name] = (model, Xtr, Xte, prob)

    print(f"  {name:<22} Acc={rep['accuracy']:.3f}  F1={f1:.3f}  "
          f"AUC={auc:.3f}  AP={ap:.3f}")

res_df = pd.DataFrame(results).T
print(f"\n  Best AUC-ROC : {res_df['AUC-ROC'].idxmax()} ({res_df['AUC-ROC'].max():.3f})")
res_df.to_csv(OUT_DIR / "model_metrics.csv")

# ═══════════════════════════════════════════════════════════════════════════════
# 5. PLOTS: ROC, PR, CM, Feature Importance
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[5/6] Generating model evaluation charts…")

pal = ["#2563EB", "#16A34A", "#D97706"]
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Customer Churn — Model Evaluation", fontsize=16, fontweight="bold")

# ROC curves
ax = axes[0, 0]
ax.plot([0, 1], [0, 1], "k--", lw=1)
for (name, (fpr, tpr)), clr in zip(roc_data.items(), pal):
    auc = results[name]["AUC-ROC"]
    ax.plot(fpr, tpr, lw=2, color=clr, label=f"{name} (AUC={auc:.3f})")
ax.set_title("ROC Curves")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=8)

# Precision-Recall curves
ax = axes[0, 1]
for (name, (prec, rec)), clr in zip(pr_data.items(), pal):
    ap = results[name]["AP"]
    ax.plot(rec, prec, lw=2, color=clr, label=f"{name} (AP={ap:.3f})")
ax.set_title("Precision-Recall Curves")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.legend(fontsize=8)

# Metrics bar comparison
ax = axes[0, 2]
metric_names = ["Accuracy", "Precision", "Recall", "F1", "AUC-ROC"]
x = np.arange(len(metric_names))
w = 0.25
for i, (name, clr) in enumerate(zip(results.keys(), pal)):
    vals = [results[name][m] for m in metric_names]
    ax.bar(x + i * w, vals, w, label=name, color=clr, alpha=0.85)
ax.set_xticks(x + w)
ax.set_xticklabels(metric_names, rotation=15)
ax.set_title("Model Metrics Comparison")
ax.set_ylim(0.5, 1.02)
ax.legend(fontsize=8)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))

# Confusion matrix (best model by AUC)
best_name = res_df["AUC-ROC"].idxmax()
best_model, best_Xtr, best_Xte, _ = trained_m[best_name]
best_pred = best_model.predict(best_Xte)
cm = confusion_matrix(y_test, best_pred)
ax = axes[1, 0]
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"], ax=ax)
ax.set_title(f"Confusion Matrix — {best_name}")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")

# Feature importances (RF)
ax = axes[1, 1]
rf_model = trained_m["Random Forest"][0]
if hasattr(rf_model, "feature_importances_"):
    fi = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS).nlargest(12).sort_values()
    ax.barh(fi.index, fi.values, color="#2563EB", alpha=0.8)
    ax.set_title("Top 12 Feature Importances (Random Forest)")
    ax.set_xlabel("Importance")

# Churn probability distribution (best model)
ax = axes[1, 2]
best_prob = trained_m[best_name][3]
ax.hist(best_prob[y_test == 0], bins=40, alpha=0.6, color="#16A34A",
        label="Retained", density=True)
ax.hist(best_prob[y_test == 1], bins=40, alpha=0.6, color="#DC2626",
        label="Churned",  density=True)
ax.axvline(0.5, color="black", lw=1.5, linestyle="--", label="Threshold=0.5")
ax.set_title(f"Churn Probability Distribution — {best_name}")
ax.set_xlabel("Predicted Churn Probability")
ax.legend(fontsize=8)

plt.tight_layout()
eval_path = OUT_DIR / "model_evaluation.png"
plt.savefig(eval_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"      Evaluation chart saved → {eval_path}")

# ═══════════════════════════════════════════════════════════════════════════════
# 6. RISK SCORING
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n[6/6] Generating customer risk scores…")

best_model_obj = trained_m[best_name][0]
X_sc_full = scaler.transform(X) if best_name == "Logistic Regression" else X
all_probs  = best_model_obj.predict_proba(X_sc_full)[:, 1]

df_risk = df[["customer_id", "contract", "tenure", "monthly_charges",
              "internet_service", "churn"]].copy()
df_risk["churn_probability"] = all_probs.round(4)
df_risk["risk_score"]        = (all_probs * 100).round(1)
df_risk["risk_tier"] = pd.cut(all_probs,
                               bins=[0, 0.25, 0.50, 0.75, 1.0],
                               labels=["🟢 Low", "🟡 Medium", "🟠 High", "🔴 Critical"])

# Save risk scores
risk_path = OUT_DIR / "customer_risk_scores.csv"
df_risk.sort_values("churn_probability", ascending=False).to_csv(risk_path, index=False)
print(f"\n      Risk tier distribution:")
print(df_risk["risk_tier"].value_counts().to_string())

# Risk score plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Customer Risk Scoring", fontsize=14, fontweight="bold")

ax = axes[0]
tier_counts = df_risk["risk_tier"].value_counts()
tier_colors = {"🟢 Low": "#16A34A", "🟡 Medium": "#D97706",
               "🟠 High": "#EA580C", "🔴 Critical": "#DC2626"}
bars = ax.bar(tier_counts.index,
              tier_counts.values,
              color=[tier_colors.get(t, "#888") for t in tier_counts.index])
ax.set_title("Customers by Risk Tier")
ax.set_ylabel("Number of Customers")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
            f"{bar.get_height():,}", ha="center", fontsize=9)

ax = axes[1]
ax.hist(all_probs, bins=50, color="#2563EB", alpha=0.75, edgecolor="white")
for thresh, clr, label in zip([0.25, 0.50, 0.75],
                               ["#16A34A", "#D97706", "#DC2626"],
                               ["Low/Med", "Med/High", "High/Crit"]):
    ax.axvline(thresh, color=clr, lw=2, linestyle="--", label=label)
ax.set_title("Churn Probability Distribution (All Customers)")
ax.set_xlabel("Churn Probability")
ax.set_ylabel("Count")
ax.legend(fontsize=8)

plt.tight_layout()
risk_plot = OUT_DIR / "risk_scoring.png"
plt.savefig(risk_plot, dpi=150, bbox_inches="tight")
plt.close()

print(f"\n{'='*60}")
print(f"  ✅ PIPELINE COMPLETE")
print(f"{'='*60}")
print(f"  Results saved in: {OUT_DIR}/")
print(f"    • eda_churn.png")
print(f"    • model_evaluation.png")
print(f"    • risk_scoring.png")
print(f"    • model_metrics.csv")
print(f"    • customer_risk_scores.csv")
print(f"\n  Top 5 at-risk customers:")
top5 = df_risk.nlargest(5, "churn_probability")[
    ["customer_id", "contract", "tenure", "monthly_charges", "churn_probability", "risk_tier"]]
print(top5.to_string(index=False))
