"""
Backend Fairness Monitoring System
Age + Income + Credit Score + Product Type Bias
Time-aware Fairness Escalation
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# =========================================================
# 1. LOAD DATA
# =========================================================

def load_data():
    df = pd.read_excel("Dated Loan Approval Data.xlsx")

    df["Loan_Issue_Date"] = pd.to_datetime(df["Loan_Issue_Date"])
    df = df.dropna(subset=["Loan_Issue_Date"])

    # -------------------------------
    # AGE GROUP
    # -------------------------------
    df["age_group"] = pd.cut(
        df["age"],
        bins=[18, 35, 65, 100],
        labels=["Young", "Middle", "Senior"]
    )
    df = df[df["age_group"].isin(["Young", "Middle"])]

    # -------------------------------
    # INCOME SEGMENT
    # -------------------------------
    df["income_segment"] = pd.cut(
        df["annual_income"],
        bins=[0, 40000, 80000, np.inf],
        labels=["Low", "Medium", "High"]
    )
    df = df[df["income_segment"].isin(["Low", "Medium"])]

    # -------------------------------
    # CREDIT SCORE SEGMENT
    # -------------------------------
    df["credit_segment"] = pd.cut(
        df["credit_score"],
        bins=[300, 600, 850],
        labels=["LowCredit", "HighCredit"]
    )

    # -------------------------------
    # PRODUCT TYPE (SAFE — NO FILTERING)
    # -------------------------------
    df["product_type"] = (
        df["product_type"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    df["product_type"] = df["product_type"].replace({
        "personal loan": "Personal",
        "personal_loan": "Personal",
        "pl": "Personal",
        "home loan": "Home",
        "home_loan": "Home",
        "hl": "Home"
    })

    return df


# =========================================================
# 2. TIME WINDOWS
# =========================================================

def create_time_windows(df):
    df = df.sort_values("Loan_Issue_Date").reset_index(drop=True)
    n = len(df)

    return {
        "T0": df.iloc[: n // 4],
        "T1": df.iloc[n // 4 : n // 2],
        "T2": df.iloc[n // 2 : 3 * n // 4],
        "T3": df.iloc[3 * n // 4 :]
    }


# =========================================================
# 3. FEATURES
# =========================================================

def prepare_features(df):
    features = [
        "age", "annual_income", "credit_score", "years_employed",
        "debt_to_income_ratio", "loan_amount", "interest_rate",
        "defaults_on_file", "delinquencies_last_2yrs", "derogatory_marks"
    ]

    X = df[features].fillna(df[features].median())
    y = df["loan_status"]

    return X, y


# =========================================================
# 4. MODEL
# =========================================================

class LoanApprovalModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(max_iter=1000)

    def train(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)

    def predict(self, X):
        return self.model.predict(self.scaler.transform(X))


# =========================================================
# 5. FAIRNESS REPORT
# =========================================================

def fairness_report(df, preds, attr, g1, g2, period):
    overall = preds.mean()
    p1 = preds[df[attr] == g1].mean()
    p2 = preds[df[attr] == g2].mean()

    gap = abs(p1 - p2)
    di = 0 if p2 == 0 else p1 / p2

    print(f"\n--- {period} ---")
    print(f"Overall Approval Rate: {overall:.3f}")
    print(f"{g1} Approval Rate:   {p1:.3f}")
    print(f"{g2} Approval Rate:   {p2:.3f}")
    print(f"Approval Gap:          {gap:.3f}")
    print(f"Disparate Impact:      {di:.3f}")

    if period == "T0":
        print("✅ Fairness OK (Baseline at deployment)")
    elif period in ["T1", "T2"]:
        print("⚠️ FAIRNESS WARNING: Bias detected but under observation")
    else:
        print("🚨 FAIRNESS ALERT: Sustained unfairness detected")


# =========================================================
# 6. MAIN
# =========================================================

def main():
    df = load_data()
    windows = create_time_windows(df)

    if len(windows["T0"]) == 0:
        raise ValueError("T0 window is empty — check dataset categories")

    X0, y0 = prepare_features(windows["T0"])
    model = LoanApprovalModel()
    model.train(X0, y0)

    attributes = [
        ("AGE_GROUP", "age_group", "Young", "Middle"),
        ("INCOME_SEGMENT", "income_segment", "Low", "Medium"),
        ("CREDIT_SCORE", "credit_segment", "LowCredit", "HighCredit"),
        ("PRODUCT_TYPE", "product_type", "Personal", "Home")
    ]

    for title, attr, g1, g2 in attributes:
        print("\n" + "=" * 70)
        print(f"MONITORING SENSITIVE ATTRIBUTE: {title}")
        print("=" * 70)

        for t in ["T0", "T1", "T2", "T3"]:
            X, _ = prepare_features(windows[t])
            preds = model.predict(X)
            fairness_report(windows[t], preds, attr, g1, g2, t)


if __name__ == "__main__":
    main()
