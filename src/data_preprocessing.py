"""Data preprocessing pipeline for Loan Default Stacking Classifier."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


def preprocess_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_names
    """
    df = df.copy()

    # ── Feature Engineering ──────────────────────────────────────────────────
    df["Loan_To_Income"]       = df["Loan_Amount"] / (df["Annual_Income"] + 1)
    df["Installment_To_Income"] = df["Installment"] / (df["Annual_Income"] / 12 + 1)
    df["Risk_Score"]           = df["Interest_Rate"] * df["DTI"] / (df["Credit_Score"] + 1)
    df["Has_Derog"]            = (df["Derog_Marks"] > 0).astype(int)

    # ── Encode ordinal: Loan Grade ────────────────────────────────────────────
    grade_map = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
    df["Loan_Grade"] = df["Loan_Grade"].map(grade_map)

    emp_map = {"< 1 year": 0, "1-3 years": 2, "4-6 years": 5, "7-10 years": 8, "10+ years": 11}
    df["Employment_Length"] = df["Employment_Length"].map(emp_map)

    # ── Encode nominals ───────────────────────────────────────────────────────
    cat_cols = ["Loan_Purpose", "Home_Ownership"]
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    # ── Split features / target ───────────────────────────────────────────────
    target = "Default"
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # ── Scale ─────────────────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    return X_train_sc, X_test_sc, y_train, y_test, list(X.columns)
