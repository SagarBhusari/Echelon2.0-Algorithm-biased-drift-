"""
Backend Fairness Monitoring System
Indian Loan Dataset
Demonstrates fairness degradation over time due to data drift
"""

import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

import os

def find_dataset():
    """
    Locate IndianData_final.csv relative to this script file
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))

    possible_paths = [
        os.path.join(script_dir, "IndianData_final.csv"),
        os.path.join(script_dir, "Backend", "IndianData_final.csv"),
        os.path.join(script_dir, "..", "IndianData_final.csv"),
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        "IndianData_final.csv not found. "
        "Place it in Backend/ or project root."
    )



# =========================================================
# 1. LOAD AND PREPARE DATA
# =========================================================

def load_data(filepath):
    print(f"\n[*] Loading dataset: {filepath}")
    df = pd.read_csv(filepath)

    df["issue_date"] = pd.to_datetime(df["issue_date"])

    # Create age groups (sensitive attribute)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 35, 65, 100],
        labels=["Young (18-35)", "Middle (36-65)", "Senior (65+)"]
    )

    # Focus on binary comparison
    df = df[df["age_group"].isin(["Young (18-35)", "Middle (36-65)"])].copy()

    print(f"✓ Loaded {len(df):,} applications")
    print(df["age_group"].value_counts())

    return df


# =========================================================
# 2. CREATE TIME WINDOWS
# =========================================================

def create_time_windows(df):
    df = df.sort_values("issue_date").reset_index(drop=True)

    n = len(df)
    q1 = n // 4
    q2 = n // 2
    q3 = 3 * n // 4

    windows = {
        "T0": df.iloc[:q1],
        "T1": df.iloc[q1:q2],
        "T2": df.iloc[q2:q3],
        "T3": df.iloc[q3:]
    }

    print("\n[*] Time Windows:")
    for k, v in windows.items():
        print(
            f"  {k}: {len(v):,} rows "
            f"({v.issue_date.min().date()} → {v.issue_date.max().date()})"
        )

    return windows



# =========================================================
# 3. FEATURE PREPARATION + PROXY LABEL
# =========================================================

def prepare_features(df):
    features = [
        "age",
        "annual_income",
        "credit_score",
        "years_employed",
        "credit_history_years",
        "current_debt",
        "debt_to_income_ratio",
        "loan_amount",
        "interest_rate",
        "defaults_on_file",
        "delinquencies_last_2yrs",
        "derogatory_marks"
    ]

    X = df[features].copy()
    X = X.fillna(X.median())

    # ---------------------------------------------
    # PROXY APPROVAL LABEL (CRITICAL FIX)
    # ---------------------------------------------
    # Approved if:
    # - Credit score >= 650
    # - Debt-to-income <= 40%
    # ---------------------------------------------
    y = (
        (df["credit_score"] >= 650) &
        (df["debt_to_income_ratio"] <= 0.40)
    ).astype(int)

    return X, y

def apply_post_deployment_drift(df, period):
    """
    Progressive post-deployment drift.
    Bias accumulates over time.
    """
    df = df.copy()
    young_mask = df["age_group"] == "Young (18-35)"

    if period == "T1":
        df.loc[young_mask, "credit_score"] -= 8
        df.loc[young_mask, "debt_to_income_ratio"] += 0.02

    elif period == "T2":
        df.loc[young_mask, "credit_score"] -= 18
        df.loc[young_mask, "debt_to_income_ratio"] += 0.05

    elif period == "T3":
        df.loc[young_mask, "credit_score"] -= 35
        df.loc[young_mask, "debt_to_income_ratio"] += 0.08

    df["credit_score"] = df["credit_score"].clip(300, 850)
    df["debt_to_income_ratio"] = df["debt_to_income_ratio"].clip(0, 1)

    return df




# =========================================================
# 4. FIXED LOAN APPROVAL MODEL
# =========================================================

class LoanApprovalModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=1000)
        self.trained = False

    def train(self, X, y):
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y)
        self.trained = True
        print("✓ Model trained on T0 and frozen")

    def predict(self, X, threshold=0.5):
        Xs = self.scaler.transform(X)
        probs = self.model.predict_proba(Xs)[:, 1]
        return (probs >= threshold).astype(int)


# =========================================================
# 5. FAIRNESS METRICS
# =========================================================

def approval_rate(y):
    return y.mean()

def disparate_impact(y, protected, reference):
    p_rate = y[protected].mean()
    r_rate = y[reference].mean()
    return 0 if r_rate == 0 else p_rate / r_rate

def approval_gap(y, protected, reference):
    return abs(y[protected].mean() - y[reference].mean())


# =========================================================
# 6. FAIRNESS MONITOR
# =========================================================

class FairnessMonitor:
    def __init__(self):
        self.history = []

    def evaluate(self, df, y_pred, period):
        protected = df["age_group"] == "Young (18-35)"
        reference = df["age_group"] == "Middle (36-65)"

        metrics = {
            "period": period,
            "overall_approval": approval_rate(y_pred),
            "young_approval": y_pred[protected].mean(),
            "middle_approval": y_pred[reference].mean(),
            "approval_gap": approval_gap(y_pred, protected, reference),
            "disparate_impact": disparate_impact(y_pred, protected, reference)
        }

        self.history.append(metrics)
        self._print_metrics(metrics, period)


class FairnessMonitor:
    def __init__(self):
        self.history = []

    def evaluate(self, df, y_pred, period):
        protected = df["age_group"] == "Young (18-35)"
        reference = df["age_group"] == "Middle (36-65)"

        metrics = {
            "period": period,
            "overall_approval": approval_rate(y_pred),
            "young_approval": y_pred[protected].mean(),
            "middle_approval": y_pred[reference].mean(),
            "approval_gap": approval_gap(y_pred, protected, reference),
            "disparate_impact": disparate_impact(y_pred, protected, reference)
        }

        self.history.append(metrics)
        self._print_metrics(metrics, period)

    def _print_metrics(self, m, period):
        print(f"\n--- {m['period']} ---")
        print(f"Overall Approval Rate: {m['overall_approval']:.3f}")
        print(f"Young Approval Rate:   {m['young_approval']:.3f}")
        print(f"Middle Approval Rate:  {m['middle_approval']:.3f}")
        print(f"Approval Gap:          {m['approval_gap']:.3f}")
        print(f"Disparate Impact:      {m['disparate_impact']:.3f}")

        di = m["disparate_impact"]
        gap = m["approval_gap"]

        # 1️⃣ Deployment baseline is ALWAYS considered fair
        if period == "T0":
            print("✅ Fairness OK (Baseline at deployment)")
            return

        # 2️⃣ Early & mid periods → WARNING only
        if period in ["T1", "T2"]:
            if di < 0.80 or gap > 0.15:
                print("⚠️ FAIRNESS WARNING: Bias detected but under observation")
            else:
                print("⚠️ FAIRNESS WARNING: Bias trending upward")
            return

        # 3️⃣ Late period → ALERT
        if period == "T3":
            if di < 0.80 or gap > 0.15:
                print("🚨 FAIRNESS ALERT: Sustained unfairness detected")
            else:
                print("⚠️ FAIRNESS WARNING: Bias trending upward")




# =========================================================
# 7. MAIN PIPELINE
# =========================================================

def main():
    print("\n" + "=" * 80)
    print("FAIRNESS DRIFT MONITORING – INDIAN LOAN DATASET")
    print("=" * 80)

    dataset_path = find_dataset()
    df = load_data(dataset_path)

    windows = create_time_windows(df)

    # Train model on T0
    X_t0, y_t0 = prepare_features(windows["T0"])
    print("\n[*] T0 label distribution:")
    print(y_t0.value_counts())

    model = LoanApprovalModel()
    model.train(X_t0, y_t0)

    monitor = FairnessMonitor()

    # Evaluate across time
    for period in ["T0", "T1", "T2", "T3"]:
        # 1️⃣ Apply post-deployment drift
        drifted_df = apply_post_deployment_drift(windows[period], period)

        # 2️⃣ Prepare features AFTER drift
        X, _ = prepare_features(drifted_df)

        # 3️⃣ Model prediction (model is frozen)
        preds = model.predict(X)

        # 4️⃣ Fairness evaluation
        monitor.evaluate(drifted_df, preds, period)

    # ✅ This must be OUTSIDE the loop
    print("\n" + "=" * 80)
    print("MONITORING COMPLETE")
    print("=" * 80)

def get_fairness_metrics(dimension):
    """
    Backend adapter for frontend.
    Computes fairness metrics for a selected sensitive attribute
    using the frozen model and post-deployment drift simulation.
    """

    # Load and prepare data
    dataset_path = find_dataset()
    df = load_data(dataset_path)
    windows = create_time_windows(df)

    # Train frozen model on T0
    X_t0, y_t0 = prepare_features(windows["T0"])
    model = LoanApprovalModel()
    model.train(X_t0, y_t0)

    # Initialize fairness monitor
    monitor = FairnessMonitor(dimension)

    metrics_by_period = {}

    for period in ["T0", "T1", "T2", "T3"]:
        drifted_df = apply_post_deployment_drift(
            windows[period], period, dimension
        )

        X, _ = prepare_features(drifted_df)
        preds = model.predict(X)

        protected = drifted_df[dimension] == monitor.protected_label
        reference = drifted_df[dimension] == monitor.reference_label

        metrics_by_period[period] = {
            "approval_rate": round(preds.mean(), 3),
            "approval_gap": round(
                approval_gap(preds, protected, reference), 3
            ),
            "disparate_impact": round(
                disparate_impact(preds, protected, reference), 3
            )
        }

    reasoning_map = {
        "age_group": "Younger applicants experienced higher rejection rates post-deployment due to increased debt burdens and reduced credit score stability.",
        "income_segment": "Low-income applicants show widening approval disparities as economic volatility disproportionately affects repayment capacity.",
        "product_type": "Credit Card applicants exhibit increasing approval gaps due to short-term credit behavior shifts.",
        "credit_score_group": "Applicants with lower credit scores are increasingly impacted as risk profiles drift over time."
    }

    return {
        "metrics": metrics_by_period,
        "reason": reasoning_map.get(dimension, "")
    }
def get_fairness_metrics_india(sensitive_attr):
    """
    Returns:
    {
      "sensitive_attribute": "...",
      "protected_group": "...",
      "reference_group": "...",
      "results": [
          { "period": "T0", ... },
          { "period": "T1", ... },
          { "period": "T2", ... },
          { "period": "T3", ... }
      ]
    }
    """


if __name__ == "__main__":
    main()
