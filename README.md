# Telco Customer Churn — Dataset Exploration & Leak-Free Preprocessing Pipeline

![SWYNEX Internship](https://img.shields.io/badge/SWYNEX%20Technologies-ML%20Internship%20Task%201-0A66C2?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)

## Problem Statement

Customer churn directly erodes recurring revenue in subscription-based telecommunications businesses. Before training any predictive churn model, raw operational data must be audited for hidden anomalies, explored to uncover key behavioral and contractual drivers, and transformed through a **reproducible, leak-free preprocessing pipeline**.

This repository delivers an end-to-end exploratory data analysis (EDA) and ML-ready preprocessing pipeline on the **Telco Customer Churn** dataset (`7,043` customer records, `21` raw features).

---

## Key EDA Findings

- **Data Quality & Cleaning:**
  - `7,043` rows × `21` columns with **0 duplicate rows** and **0 duplicate `customerID`s**.
  - Discovered **11 hidden blank-string values** (`" "`) in `TotalCharges`—all belonging to `tenure == 0` new signups who had not yet completed a billing cycle. Coerced to `float64` and imputed with the median (`$1,397.47`).
  - Dropped `customerID` (non-predictive identifier) and encoded `Churn` (`Yes` → `1`, `No` → `0`).
- **Class Imbalance:**
  - **73.46%** (`5,174`) retained vs. **26.54%** (`1,869`) churned (~2.77:1 ratio), requiring stratified splitting and F1/ROC-AUC evaluation downstream.
- **Numerical Drivers:**
  - **`tenure`:** Churned customers have a median tenure of **10.0 months** vs. **38.0 months** for retained customers (`r = -0.35` correlation with `Churn`).
  - **`MonthlyCharges`:** Churned customers pay higher median monthly fees (**$79.65**) than retained customers (**$64.43**).
  - **`TotalCharges`:** Lower cumulative spend among churners (median **$703.55** vs. **$1,679.52**), driven by shorter tenure (`tenure` and `TotalCharges` correlate at `r = 0.83`).
- **Top Categorical Churn Drivers:**
  - **Contract:** Month-to-month (**42.7%**) vs. One-year (**11.3%**) vs. Two-year (**2.8%**).
  - **Payment Method:** Electronic check (**45.3%**) vs. Mailed check (**19.1%**) vs. Automatic Bank Transfer (**16.7%**) / Credit Card (**15.2%**).
  - **Internet Service:** Fiber optic (**41.9%**) vs. DSL (**19.0%**) vs. No internet service (**7.4%**).
  - **Tech Support:** No tech support (**41.6%**) vs. Has tech support (**15.2%**).
- **Engineered Features:**
  - `AvgMonthlySpend = TotalCharges / (tenure + 1)`
  - `TenureGroup`: `0-12m` (**47.44%** churn), `13-24m` (**28.71%**), `25-48m` (**20.39%**), `49-72m` (**9.51%**).

---

## Visual Insights

### 1. Target Class Imbalance
![Churn Distribution](outputs/figures/churn_distribution.png)

### 2. Numerical Features vs. Churn
![Numerical Features vs Churn](outputs/figures/numerical_vs_churn.png)

### 3. Key Categorical Churn Drivers
![Categorical Churn Drivers](outputs/figures/categorical_churn_drivers.png)

### 4. Numerical Correlation Heatmap
![Correlation Heatmap](outputs/figures/correlation_heatmap.png)

---

## Leak-Free Preprocessing Pipeline

To guarantee zero data leakage between training and evaluation sets:
1. **Stratified Split First:** 80/20 stratified train-test split (`random_state=42`) yielding **`5,634` training** and **`1,409` test** samples (preserving **26.54%** churn in both splits).
2. **`ColumnTransformer` + `Pipeline`:**
   - **Numerical features (`5`):** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical features (`16`):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
3. **Strict Fit Isolation:** Fitted *exclusively* on `X_train`, then applied to transform both `X_train` and `X_test`.
4. **ML-Ready Exports:** Saved `X_train.csv` (`5,634 × 50`), `X_test.csv` (`1,409 × 50`), `y_train.csv`, and `y_test.csv` to `data/processed/` with **0 missing values**.

---

## Project Structure

```text
SWYNEX-Dataset-Exploration-Preprocessing/
├── data/
│   ├── raw/
│   │   └── telco_churn.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── notebooks/
│   └── 01_eda_and_preprocessing.ipynb
├── outputs/
│   └── figures/
│       ├── churn_distribution.png
│       ├── numerical_vs_churn.png
│       ├── categorical_churn_drivers.png
│       └── correlation_heatmap.png
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Run Instructions

```bash
# 1. Clone the repository
git clone https://github.com/gauswamiashih/SWYNEX-Dataset-Exploration-Preprocessing.git
cd SWYNEX-Dataset-Exploration-Preprocessing

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Execute the notebook end-to-end
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_and_preprocessing.ipynb
```
