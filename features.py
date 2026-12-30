"""Form fields, validation and feature engineering shared by the web app."""
import math

import numpy as np
import pandas as pd

NUM_FEATURES = [
    "loan_amnt", "term", "emp_length", "dti", "delinq_2yrs", "inq_last_6mths",
    "revol_util", "fico_avg", "credit_history_years", "loan_to_income",
    "annual_inc_log",
]
CAT_FEATURES = [
    "home_ownership", "verification_status", "purpose", "application_type",
    "disbursement_method",
]
FEATURES = NUM_FEATURES + CAT_FEATURES

# name, label, min, max, step, example value
NUMBER_FIELDS = [
    ("loan_amnt", "Loan amount ($)", 1000, 40000, "any", 15000),
    ("annual_inc", "Annual income ($)", 1, 10_000_000, "any", 65000),
    ("fico", "FICO score", 660, 850, 1, 700),
    ("dti", "Debt-to-income ratio (%)", 0, 100, "any", 18),
    ("revol_util", "Credit utilization (%)", 0, 150, "any", 42),
    ("credit_history_years", "Credit history (years)", 0, 80, "any", 14),
    ("delinq_2yrs", "Late payments, last 2 years", 0, 50, 1, 0),
    ("inq_last_6mths", "Credit inquiries, last 6 months", 0, 10, 1, 0),
]

# name, label, {submitted value: text shown}
SELECT_FIELDS = [
    ("term", "Loan term", {"36": "36 months", "60": "60 months"}),
    ("emp_length", "Employment length", {
        "0": "Less than 1 year", "1": "1 year",
        **{str(i): f"{i} years" for i in range(2, 10)}, "10": "10+ years"}),
    ("home_ownership", "Home ownership", {
        "MORTGAGE": "Mortgage", "RENT": "Rent", "OWN": "Own", "ANY": "Other"}),
    ("purpose", "Loan purpose", {
        "debt_consolidation": "Debt consolidation", "credit_card": "Credit card",
        "home_improvement": "Home improvement", "major_purchase": "Major purchase",
        "medical": "Medical", "car": "Car", "house": "House", "moving": "Moving",
        "small_business": "Small business", "vacation": "Vacation",
        "other": "Other"}),
    ("verification_status", "Income verification", {
        "Not Verified": "Not verified", "Source Verified": "Source verified",
        "Verified": "Verified"}),
    ("application_type", "Application type", {
        "Individual": "Individual", "Joint App": "Joint"}),
    ("disbursement_method", "Loan paid to", {
        "Cash": "Borrower (cash)", "DirectPay": "Creditors (DirectPay)"}),
]


def validate(data):
    """Return (clean values, errors by field name)."""
    clean, errors = {}, {}
    for name, label, low, high, step, _ in NUMBER_FIELDS:
        try:
            value = float(data.get(name))
        except (TypeError, ValueError):
            errors[name] = f"{label}: enter a number."
            continue
        if not math.isfinite(value) or not low <= value <= high:
            errors[name] = f"{label}: must be between {low:,} and {high:,}."
        elif step == 1 and not value.is_integer():
            errors[name] = f"{label}: must be a whole number."
        else:
            clean[name] = value
    for name, label, options in SELECT_FIELDS:
        value = str(data.get(name, ""))
        if value in options:
            clean[name] = value
        else:
            errors[name] = f"{label}: choose one of {', '.join(options)}."
    return clean, errors


def build_features(v):
    """Repeat the notebook's feature engineering for one validated application."""
    row = {
        "loan_amnt": v["loan_amnt"],
        "term": int(v["term"]),
        "emp_length": int(v["emp_length"]),
        "dti": v["dti"],
        "delinq_2yrs": v["delinq_2yrs"],
        "inq_last_6mths": v["inq_last_6mths"],
        "revol_util": v["revol_util"],
        "fico_avg": v["fico"],
        "credit_history_years": v["credit_history_years"],
        "loan_to_income": min(v["loan_amnt"] / v["annual_inc"], 2),
        "annual_inc_log": np.log1p(v["annual_inc"]),
        **{name: v[name] for name in CAT_FEATURES},
    }
    return pd.DataFrame([row], columns=FEATURES)
