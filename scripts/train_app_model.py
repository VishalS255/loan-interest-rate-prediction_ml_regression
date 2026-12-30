"""Train the short-form model used by app.py.

Uses the notebook's cleaning steps, split and tuned XGBoost settings, but only
the features a person can fill in. Needs data/loans_2018.pkl (see README).
Run from anywhere: python scripts/train_app_model.py
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from features import CAT_FEATURES, FEATURES, NUM_FEATURES  # noqa: E402

df = pd.read_pickle(ROOT / "data" / "loans_2018.pkl")
issued = pd.to_datetime(df["issue_d"], format="%b-%Y")
first_credit = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y")
emp_map = {"< 1 year": 0, "1 year": 1, "10+ years": 10,
           **{f"{i} years": i for i in range(2, 10)}}

X = df.assign(
    term=df["term"].str.replace("months", "").str.strip().astype(int),
    emp_length=df["emp_length"].map(emp_map),
    dti=df["dti"].clip(upper=100),
    fico_avg=(df["fico_range_low"] + df["fico_range_high"]) / 2,
    credit_history_years=(issued - first_credit).dt.days / 365.25,
    loan_to_income=(df["loan_amnt"] / df["annual_inc"])
    .replace([np.inf, -np.inf], np.nan).clip(upper=2),
    annual_inc_log=np.log1p(df["annual_inc"].replace(0, np.nan)),
    purpose=df["purpose"].replace(["wedding", "renewable_energy"], "other"),
)[FEATURES]
xtrain, xtest, ytrain, ytest = train_test_split(
    X, df["int_rate"], train_size=0.75, random_state=42)

preprocessor = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
     NUM_FEATURES),
    ("cat", make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
     CAT_FEATURES),
]).set_output(transform="pandas")
model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBRegressor(
        n_estimators=800, max_depth=8, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.6, min_child_weight=5, n_jobs=-1, random_state=42)),
])
model.fit(xtrain, ytrain)

preds = model.predict(xtest)
print(f"Test R2 {r2_score(ytest, preds):.4f}, MAE {mean_absolute_error(ytest, preds):.3f}")
joblib.dump(model, ROOT / "models" / "InterestPredAppModel.joblib")
