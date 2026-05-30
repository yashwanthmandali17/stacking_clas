"""Live inference handler for the Loan Default Stacking Classifier."""

import numpy as np
import pandas as pd


_GRADE_MAP = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5}
_EMP_MAP   = {"< 1 year": 0, "1-3 years": 2, "4-6 years": 5, "7-10 years": 8, "10+ years": 11}
_PURPOSE_CLASSES   = sorted(["Home Improvement", "Debt Consolidation", "Business", "Education", "Medical", "Auto", "Vacation"])
_HOME_CLASSES      = sorted(["MORTGAGE", "OWN", "RENT"])


def _encode(value: str, classes: list) -> int:
    return classes.index(value)


def make_prediction(
    model,
    loan_amount: int,
    loan_term: int,
    interest_rate: float,
    installment: float,
    annual_income: float,
    dti: float,
    credit_score: int,
    open_accounts: int,
    derog_marks: int,
    inquiries_6m: int,
    loan_grade: str,
    loan_purpose: str,
    employment_length: str,
    home_ownership: str,
) -> dict:
    """
    Run one prediction and return probability and label.

    Returns
    -------
    dict with keys: probability (float), label (str), risk_level (str)
    """
    loan_to_income        = loan_amount / (annual_income + 1)
    installment_to_income = installment / (annual_income / 12 + 1)
    risk_score            = interest_rate * dti / (credit_score + 1)
    has_derog             = int(derog_marks > 0)

    row = pd.DataFrame([{
        "Loan_Amount":           loan_amount,
        "Loan_Term":             loan_term,
        "Interest_Rate":         interest_rate,
        "Installment":           installment,
        "Annual_Income":         annual_income,
        "DTI":                   dti,
        "Credit_Score":          credit_score,
        "Open_Accounts":         open_accounts,
        "Derog_Marks":           derog_marks,
        "Inquiries_6m":          inquiries_6m,
        "Loan_Grade":            _GRADE_MAP[loan_grade],
        "Loan_Purpose":          _encode(loan_purpose,    _PURPOSE_CLASSES),
        "Employment_Length":     _EMP_MAP[employment_length],
        "Home_Ownership":        _encode(home_ownership,  _HOME_CLASSES),
        "Loan_To_Income":        loan_to_income,
        "Installment_To_Income": installment_to_income,
        "Risk_Score":            risk_score,
        "Has_Derog":             has_derog,
    }])

    prob  = model.predict_proba(row.values)[0][1]
    label = "Default" if prob >= 0.5 else "No Default"

    if prob < 0.20:
        risk_level = "🟢 Low Risk"
    elif prob < 0.45:
        risk_level = "🟡 Moderate Risk"
    elif prob < 0.65:
        risk_level = "🟠 High Risk"
    else:
        risk_level = "🔴 Very High Risk"

    return {"probability": float(prob), "label": label, "risk_level": risk_level}
