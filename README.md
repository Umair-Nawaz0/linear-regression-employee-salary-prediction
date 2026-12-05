# Employee Salary Prediction Using Multiple Linear Regression

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

### The Problem It Solves
Manual salary benchmarking is frequently subjective, leading to pay inequities, hiring budget miscalculations, and employee turnover. HR teams lack objective tools to price offers fairly across diverse candidate profiles. This project solves this by delivering an empirical, data-driven regression model to forecast fair compensation packages accurately.

### How It Solves It
By training an Ordinary Least Squares (OLS) Multiple Linear Regression model on sanitized corporate employee records, encoding educational and categorical variables, and modeling key predictors (years of experience, performance ratings, certifications, and education) to deliver salary predictions with **91.87% explained variance ($R^2 = 0.9187$)**.

---

### Quick Summary: What It Has Done & What It Does
*(Fast overview for users who want the essential takeaways without reading the full report)*

- **What It Has Done**:
  - Processed and cleansed 10,000 employee records, handling missing values down to 5,431 high-integrity rows.
  - Label-encoded `Education_Level` and One-Hot Encoded `City` and `Department`.
  - Isolated primary wage drivers via correlation heatmaps (finding `Experience` as the strongest predictor at $r = 0.87$) and trained on 8 selected features: `Age`, `Experience`, `Performance_Score`, `Certifications`, encoded `Education_Level`, `City_Karachi`, `City_Peshawar` and `Department_IT`.
  - Evaluated performance on unseen test data, achieving an **$R^2$ score of 0.9187** and an RMSE of 19,671.93.
- **What It Does**:
  - Takes candidate parameters (age, experience, performance score, education level, certifications, city, department) and calculates expected salary instantly.
  - Prevents pay disparity and assists recruitment managers in establishing competitive, equitable compensation offers.

---

## Performance & Evaluation

| Metric | Score / Value | Interpretation |
| :--- | :--- | :--- |
| **$R^2$ Score** | **0.9187 (91.87%)** | Over 91.8% of salary variance is explained by the feature set |
| **Root Mean Squared Error (RMSE)** | **19,671.93** | Average prediction deviation in target salary units |
| **Mean Squared Error (MSE)** | 386,984,846.33 | Baseline variance metric |

```mermaid
flowchart LR
    Raw["Raw Employee Data<br/>(10,000 records)"] --> Pre["Data Cleaning &<br/>Categorical Encoding"]
    Pre --> Select["Correlation Analysis<br/>(Isolate Top Predictors)"]
    Select --> Train["Multiple Linear<br/>Regression (OLS)"]
    Train --> Eval["R² = 91.87%<br/>RMSE = 19,671.93"]
```

---

## Dataset Features

| Feature | Type | Impact |
| :--- | :--- | :--- |
| `Experience` | Numerical | Strongest positive predictor ($r = 0.87$) |
| `Performance_Score`| Numerical | Annual appraisal rating |
| `Education_Level` | Categorical | Label-encoded (`LabelEncoder`, alphabetical codes): Bachelor, High School, Master, PhD |
| `Certifications` | Numerical | Technical credentials held |
| `Age` | Numerical | Second-strongest correlation with salary ($r = 0.37$) |
| `City`, `Department` | Categorical | One-Hot Encoded; only `City_Karachi`, `City_Peshawar` and `Department_IT` are kept as model inputs |
| `Hours_per_week` | Numerical | Not used ($r \approx 0$ with salary) |

---

## Known Limitations

The results above are reported exactly as the notebook produced them. Some steps of the analysis can make them an unreliable estimate of performance on new data; these are the changes to make when the notebook is next re-run:

- **Education level is label-encoded alphabetically.** `LabelEncoder` assigns codes in alphabetical order (Bachelor = 0, High School = 1, Master = 2, PhD = 3), so the linear model treats High School as one step above Bachelor. Use `OrdinalEncoder(categories=[["High School", "Bachelor", "Master", "PhD"]])` or One-Hot Encoding instead.
- **Almost half the rows are dropped.** `df.dropna()` removes every row with any missing value, reducing 10,000 records to 5,431, even when only an unused column (such as `Hours_per_week`) is missing. Selecting the model columns first, or imputing values fitted on the training split, would keep more data.
- **Feature selection on all rows.** Features are chosen by their correlation with `Salary` computed on all rows, including the test set. Select features using the training split only (or with cross-validation).

---

## Quick Start

This repository holds the write-up of the analysis: the executed notebook is exported to [`linear_regression_employee_salary_prediction.pdf`](linear_regression_employee_salary_prediction.pdf), with every code cell and its output. The notebook file and the dataset are not included.

```bash
# Clone the repository
git clone https://github.com/Umair-Nawaz0/linear-regression-employee-salary-prediction.git
cd linear-regression-employee-salary-prediction

# Create a virtual environment and install the dependencies (pandas, NumPy, scikit-learn and Plotly)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To reproduce the results, copy the code cells from the PDF into a notebook and point the `pd.read_csv(...)` call (a local `Downloads` path in the original) at your copy of `expanded_employee_dataset_controlled_nulls.csv`. It has 10,000 rows with the columns `Age`, `Experience`, `Education_Level`, `City`, `Hours_per_week`, `Department`, `Performance_Score`, `Certifications` and `Salary`.

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
