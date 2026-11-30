import numpy as np
import pandas as pd

RAW_FEATURES = [
    "credit_score", "country", "gender", "age", "tenure", "acc_balance",
    "prod_count", "has_card", "is_active", "estimated_salary"
]

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic feature engineering shared by training and inference."""
    missing = [c for c in RAW_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    df = frame[RAW_FEATURES].copy()
    df["balance_per_product"] = df["acc_balance"] / df["prod_count"].replace(0, np.nan)
    df["tenure_age_ratio"] = df["tenure"] / df["age"].replace(0, np.nan)
    df["has_balance"] = (df["acc_balance"] > 0).astype(int)
    df["age_group"] = pd.cut(df["age"], bins=[0, 25, 35, 45, 55, 65, 100],
                             labels=False, include_lowest=True)
    df["is_single_product"] = (df["prod_count"] == 1).astype(int)
    df["is_multi_product"] = (df["prod_count"] >= 2).astype(int)
    df["balance_salary_ratio"] = df["acc_balance"] / (df["estimated_salary"] + 1)
    df["salary_per_product"] = df["estimated_salary"] / df["prod_count"].replace(0, np.nan)
    df["age_inactive"] = df["age"] * (1 - df["is_active"])
    df["age_product_interaction"] = df["age"] * df["prod_count"]
    df["credit_score_group"] = pd.cut(df["credit_score"], bins=[0, 500, 600, 700, 800, 1000],
                                      labels=False, include_lowest=True)
    for col in ["credit_score", "acc_balance", "prod_count", "country"]:
        df[f"{col}_missing"] = df[col].isna().astype(int)
    return df
