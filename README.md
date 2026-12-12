# Linear Regression — Employee Salary Prediction

Multiple linear regression predicting employee `Salary` from experience, age,
education, performance, certifications, city and department. This is a
notebook/script analysis for learning purposes — **there is no deployed app or
instant salary calculator**, and it should not be used to set real pay.

> **History note:** the first version of the notebook/script in this repo was an
> exact transcription of the original PDF report. That transcription is preserved
> in git history. The current code fixes the leakage/methodology issues below;
> the PDF remains in the repo as the original report.

## Overview

The model is a scikit-learn `Pipeline`: missing values are imputed, categorical
features are encoded (education ordinally, city/department one-hot), features are
selected with `SelectKBest`, and an ordinary-least-squares `LinearRegression` is
fitted. The train/test split happens before anything is fitted, and the number
of selected features is chosen by cross-validation on the training set only.

## Dataset — original file unavailable

The original analysis used a local file,
`expanded_employee_dataset_controlled_nulls.csv` (10,000 rows), which is **no
longer available**: it was not found on Kaggle, in the author's Kaggle account,
or in local files, and no public source could be identified. It appears to have
been a custom/synthetic course dataset with deliberately injected null values
(it included Pakistani cities such as Karachi and Peshawar). No substitute data
is committed, because a different file would not reproduce the original results.
See [`data/README.md`](data/README.md).

Known schema — to rerun the analysis, place a CSV with these columns at
`data/expanded_employee_dataset_controlled_nulls.csv`:

| Column | Type | Notes |
| :--- | :--- | :--- |
| `Age` | numeric | |
| `Experience` | numeric | years; strongest correlate of salary in the original run (r ≈ 0.87) |
| `Education_Level` | ordinal | `High School` < `Bachelor` < `Master` < `PhD` |
| `City` | nominal | one-hot encoded (e.g. Karachi, Peshawar) |
| `Hours_per_week` | numeric | kept as a candidate feature; selection decides |
| `Department` | nominal | one-hot encoded (e.g. IT) |
| `Performance_Score` | numeric | appraisal rating |
| `Certifications` | numeric | count of certifications |
| `Salary` | numeric | target |

About 46% of the original rows contained at least one null by design.

## How to run

```bash
git clone https://github.com/Umair-Nawaz0/linear-regression-employee-salary-prediction.git
cd linear-regression-employee-salary-prediction
pip install -r requirements.txt
# place the CSV at data/expanded_employee_dataset_controlled_nulls.csv (see above)
jupyter notebook linear-regression-employee-salary-prediction.ipynb
# or run the script version:
python linear-regression-employee-salary-prediction.py
```

Without the original CSV the code cannot be executed end-to-end; it is
syntax-checked only.

## Methodology (and what was fixed)

1. **Split first.** Train/test split (80/20, `random_state=42`) happens before
   imputation, encoding or feature selection, so nothing is fitted on test rows.
2. **Imputation instead of dropping ~46% of rows.** The original `df.dropna()`
   reduced 10,000 rows to 5,431, discarding rows even when only an unused column
   was missing. Now numeric features are median-imputed and categorical features
   most-frequent-imputed **inside the pipeline** (fitted on training folds only).
   Only rows missing the target `Salary` are dropped.
3. **Correct ordinal encoding of `Education_Level`.** The original `LabelEncoder`
   assigned alphabetical codes (Bachelor=0, High School=1, Master=2, PhD=3), so
   the model treated High School as one step *above* Bachelor. Now
   `OrdinalEncoder(categories=[["High School", "Bachelor", "Master", "PhD"]])`
   encodes the true order; unseen levels encode as -1.
4. **Feature selection inside the pipeline/CV only.** The original hand-picked 8
   features from correlations with `Salary` computed over all rows, test set
   included (leakage). Now `SelectKBest(f_regression)` sits inside the pipeline
   and `k` ∈ {5, 8, 10, all} is chosen by 5-fold cross-validation on the
   training set. The correlation chart is training-only and descriptive.
5. **No inflated product claims.** Earlier README text implied an instant
   salary-calculator tool; this repo is an analysis notebook only.

## Results — honest status

**Original run (from the PDF, before the fixes): R² = 0.9187, RMSE ≈ 19,671.93,
MSE ≈ 386,984,846.** These numbers are **unverified and not reproducible**: the
dataset is lost, and the pipeline that produced them used alphabetical education
encoding, dropped ~46% of rows, and selected features using the test set, all of
which bias the estimate. They are recorded here only as the historical claim —
do not quote them as this model's validated performance.

**After the fixes: no new metrics yet.** With the data unavailable, the fixed
code has been syntax-checked but not executed, so no replacement R²/RMSE is
claimed. If the original CSV (or a documented replacement with the same schema)
is recovered, rerun the notebook and report the cross-validated R², the chosen
`k`/selected features, and the held-out test R²/RMSE here.

## Limitations

- **Not reproducible as-is** until the original dataset is recovered or a
  replacement is generated and documented; any replacement changes the results.
- The dataset appears synthetic/custom, so even a rerun would say little about
  real labour-market salaries.
- Linear regression assumes additive linear effects and equal spacing between
  education levels (ordinal encoding); interactions and non-linear effects are
  not modelled, and no regularisation or residual diagnostics are included.
- Imputation (median/mode) is simple and can distort relationships if missingness
  is systematic rather than random — plausible in a "controlled nulls" dataset.
- Salary prediction from demographics/location raises fairness concerns if ever
  applied to real people; this project is an educational exercise only.

## Files

- `linear-regression-employee-salary-prediction.ipynb` / `.py` — the fixed analysis
  (kept in sync; the `.py` is the same cells as a script).
- `linear_regression_employee_salary_prediction.pdf` — original report (pre-fix).
- `data/README.md` — dataset status and schema. Raw data is git-ignored, never committed.

## License

MIT — see [LICENSE](LICENSE). © 2026 Sardar Umair Nawaz Khan.

## Author

**Sardar Umair Nawaz Khan** — GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
