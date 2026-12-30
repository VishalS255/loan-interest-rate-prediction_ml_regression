# 🏦 Loan Interest Rate Prediction – ML Regression Project

Predicting the **interest rate** of personal loans using real Lending Club data, a **risk-based pricing** problem from the **BFSI (Banking & Lending)** domain.

---

## 📌 Problem Statement

When a borrower applies for a loan, the lender must decide what interest rate to charge. Riskier borrowers should pay a higher rate, and safer borrowers a lower one. This is called **risk-based pricing**.

The goal of this project is to build a machine learning regression model that predicts a loan's **interest rate (`int_rate`)** from the borrower's details (credit score, income, debt-to-income ratio, loan amount, loan term, credit history, etc.).

---

## 📊 Dataset

| Item | Details |
|---|---|
| **Source** | [Lending Club Loan Data – Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |
| **File used** | `accepted_2007_to_2018Q4.csv.gz` (approved loans) |
| **Scope** | Loans issued in **2018** only → **495,242 loans**, **151 columns** |
| **Target** | `int_rate` (interest rate in %, range 5.31% – 30.99%) |

> The dataset is **not included** in this repository (too large for GitHub). See the **How to Run** section below for download steps.

---

## 🔄 Project Workflow

1. **Load Data**: read 2.2M+ loans in chunks, keep 2018 loans
2. **Basic EDA**: shape, data types, missing values, duplicates, target distribution
3. **Data Cleaning**: remove data-leakage, empty, ID and duplicate columns; fix data types
4. **Detailed EDA**: correlations, key drivers, outlier analysis
5. **Feature Engineering**: new features, log transform, rare categories, multicollinearity removal
6. **Train-Test Split & Pipeline**: 75/25 split; imputation, scaling and encoding in an sklearn Pipeline
7. **Model Building**: 6 regression models + XGBoost hyperparameter tuning
8. **Model Evaluation**: actual vs predicted, residual analysis
9. **Feature Importance**: XGBoost and permutation importance; save final model
10. **Conclusion**: results, business use, limitations, improvements

---

## 🧹 Data Cleaning Highlights

- **Avoided data leakage:** removed `grade`, `sub_grade` and `installment` (derived from the interest rate) and all **post-loan** columns (payments, loan status, hardship, settlement).
- Dropped empty, ID, free-text and duplicate columns: **151 → 75 columns**, with **no rows removed**.
- Converted "months since" columns into **yes/no flags** (missing = the event never happened).
- Capped invalid `dti` values (up to 999) at 100 using a fixed business limit.

---

## 🔍 Key EDA Insights

- **FICO score** is the strongest borrower signal: the average rate falls from **15.18%** (FICO 660–680) to **7.55%** (FICO 800+).
- **Loan term:** 60-month loans average **15.19%** vs **11.65%** for 36-month loans.
- **Credit utilization:** borrowers using more of their credit limit pay higher rates.
- **Verification status:** verified borrowers pay *more* (14.61% vs 11.71%). Riskier applicants are asked to verify income (correlation ≠ causation).
- The relationship between features and rate is **non-linear**, which pointed to tree-based models.

---

## 🛠️ Feature Engineering

| Feature | Description |
|---|---|
| `fico_avg` | Average of the FICO low/high range (the two were near-duplicates) |
| `credit_history_years` | Years between first credit account and loan issue date |
| `issue_month` | Month of loan issue (captures rate changes during 2018) |
| `loan_to_income` | Loan amount ÷ annual income (capped at 2) |
| `annual_inc_log` | Log-transformed income (skewness 43.5 → -0.39) |

Also merged rare categories and dropped **7 highly correlated features** (correlation > 0.9).

---

## 🤖 Models & Results

All models use the **same preprocessing Pipeline** (median / most-frequent imputation → scaling → one-hot encoding), fitted on training data only.

| Model | Train R² | Test R² | RMSE | MAE |
|---|---|---|---|---|
| **XGBoost (Tuned)** ⭐ | 0.709 | **0.633** | **3.119** | **2.313** |
| XGBoost (Default) | 0.661 | 0.626 | 3.151 | 2.342 |
| Random Forest | 0.869 | 0.573 | 3.364 | 2.522 |
| Ridge | 0.534 | 0.534 | 3.515 | 2.674 |
| Linear Regression | 0.534 | 0.534 | 3.515 | 2.674 |
| Lasso | 0.532 | 0.532 | 3.521 | 2.678 |
| Decision Tree | 1.000 | 0.105 | 4.871 | 3.551 |

**Final model: Tuned XGBoost** (RandomizedSearchCV, 3-fold CV)
- **Test R² = 0.633**, CV R² = 0.630, so performance is stable.
- Predictions are within **~2.3 percentage points** of the actual rate on average.
- Improved the Linear Regression baseline by **~10 points of R²**.
- Random Forest and Decision Tree **overfit**; linear models could not capture non-linear patterns.

---

## 🎯 Top Drivers of Interest Rate (Permutation Importance)

1. **Loan term**: 60-month loans cost more
2. **FICO score**: higher score → lower rate
3. **Disbursement method**: DirectPay loans are ~3.7 points cheaper
4. **Debt-to-income ratio (DTI)**: higher debt burden → higher rate
5. Credit utilization, loan purpose, issue month, available credit, past delinquencies

---

## 💼 Business Use

Lenders already price loans with internal models, so this model is best used as:
- A **challenger model** to test against the existing pricing system
- A **pricing audit tool** to flag loans whose rate does not match borrower risk
- An **explainability tool** showing which factors drive loan pricing

---

## ⚠️ Limitations

- Lending Club's internal grade inputs are not available, which caps achievable accuracy.
- **High-risk loans (20%+) are under-predicted**, because they are under-represented in the data.
- Only 2018 data was used; lending policies change over time.

## 🚀 Possible Improvements

- Add multiple years of data and economic indicators (e.g. central-bank rates)
- Sample weighting or a log-transformed target for high-risk loans
- Try LightGBM / CatBoost, with deeper tuning using Optuna
- SHAP values to explain individual predictions
- Deploy the saved pipeline with Streamlit or FastAPI

---

## 📁 Project Structure

```
loan-interest-rate-prediction_ml_regression/
│
├── data/                                  # Dataset (not in repo, see How to Run)
├── Notebooks/
│   └── loan_interest_rate_prediction.ipynb  # Full analysis & modelling notebook
├── models/
│   └── InterestPredModel.joblib           # Saved pipeline (preprocessing + tuned XGBoost)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/VishalS255/loan-interest-rate-prediction_ml_regression.git
cd loan-interest-rate-prediction_ml_regression
```

**2. Create a virtual environment and install libraries**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac / Linux
pip install -r requirements.txt
```

**3. Download the dataset**
- Download `accepted_2007_to_2018Q4.csv.gz` from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club).
- Create a `data` folder in the project and place the file inside it (do not unzip).

**4. Run the notebook**
- Open `Notebooks/loan_interest_rate_prediction.ipynb`.
- **First run only:** in Step 1, uncomment the lines that read the raw `.csv.gz` file. This creates `data/loans_2018.pkl` for fast loading afterwards.
- Run all cells (full run takes ~20 minutes, mostly Random Forest and tuning).

---

## 💾 Using the Saved Model

```python
import joblib

model = joblib.load('models/InterestPredModel.joblib')
predicted_rates = model.predict(new_loans_df)
```

> `new_loans_df` must have the **same 74 feature columns** as the training data, after the cleaning and feature-engineering steps in the notebook (e.g. `fico_avg`, `credit_history_years`, `loan_to_income`, `annual_inc_log`). Missing values and categories are handled by the pipeline.

---

## 🌐 Web App (Flask)

```bash
pip install -r requirements-app.txt
python app.py          # open http://127.0.0.1:5000
python -m unittest discover tests
```

The app uses its own model, `models/InterestPredAppModel.joblib`, trained by `scripts/train_app_model.py` on the 16 features a person can fill in. On the same test split it scores **R² 0.539, MAE 2.63**, against R² 0.633, MAE 2.31 for the full 74-feature model.

`POST /api/predict` takes the same fields as JSON and returns the predicted rate. `render.yaml` holds the settings for deploying to [Render](https://render.com).

---

## 🧰 Tech Stack

**Python** · **pandas** · **NumPy** · **Matplotlib** · **Seaborn** · **scikit-learn** (Pipeline, ColumnTransformer, RandomizedSearchCV, permutation importance) · **XGBoost** · **joblib**

---

## 👤 Author

**Vishal Surwase**<br>
Data professional (SQL, Power BI, Python, Machine Learning)<br>
🔗 [LinkedIn](https://www.linkedin.com/in/vishal-surwase-435163170) · 🔗 [GitHub](https://github.com/VishalS255)

---

## 📄 License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.