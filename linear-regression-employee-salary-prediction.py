# %%
# # Linear Regression — Employee Salary Prediction (methodology-fixed version)
#
# Structure follows the original PDF analysis (load → encode → correlation look →
# feature selection → train/test split → Linear Regression → MSE/RMSE/R² →
# actual-vs-predicted plot), with the leakage/methodology fixes below. This is a
# notebook analysis only — there is no deployed app or instant salary calculator.
#
# 1. **Split first.** The train/test split happens before any imputation, encoding
#    or feature selection, so nothing is fitted on test rows.
# 2. **Impute instead of `dropna()`.** The original dropped every row with any
#    missing value (10,000 → 5,431 rows, ~46% lost). Now missing values are imputed
#    inside the pipeline (median for numeric, most-frequent for categorical),
#    fitted on training data only. Only rows missing the target `Salary` itself
#    are dropped, since they can neither train nor evaluate the model.
# 3. **`Education_Level` is ordinal-encoded in true order**
#    (High School < Bachelor < Master < PhD). The original `LabelEncoder` used
#    alphabetical codes (Bachelor=0, High School=1, Master=2, PhD=3), which told
#    the linear model High School sits *above* Bachelor.
# 4. **Feature selection inside the pipeline, chosen by cross-validation on the
#    training set only** (`SelectKBest` + `GridSearchCV`). The original picked
#    features by correlation with `Salary` computed over all rows, test set
#    included — a form of leakage that inflates the test score.
#
# The original exact-PDF transcription is preserved in git history. The original
# dataset file is unavailable (see README), so the original metrics are
# unverified and not reproducible until the data is recovered.

# %%
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline

# %%
df = pd.read_csv("data/expanded_employee_dataset_controlled_nulls.csv")
df

# %%
print("Shape:", df.shape)
print("\nMissing values per column:")
print(df.isnull().sum())

# %%
# ## Define features/target and split before fitting anything
#
# Expected schema (see README): `Age`, `Experience`, `Education_Level`, `City`,
# `Hours_per_week`, `Department`, `Performance_Score`, `Certifications`, target
# `Salary`. Rows missing `Salary` are dropped (nothing to learn from or score
# against); missing *feature* values are kept and imputed later, inside the
# pipeline, using training data only.

# %%
NUMERIC_FEATURES = ["Age", "Experience", "Hours_per_week",
                    "Performance_Score", "Certifications"]
ORDINAL_FEATURES = ["Education_Level"]
# True educational order — NOT alphabetical.
EDUCATION_ORDER = ["High School", "Bachelor", "Master", "PhD"]
NOMINAL_FEATURES = ["City", "Department"]
TARGET = "Salary"

missing_columns = [c for c in NUMERIC_FEATURES + ORDINAL_FEATURES
                   + NOMINAL_FEATURES + [TARGET] if c not in df.columns]
if missing_columns:
    raise ValueError(f"Dataset is missing expected columns: {missing_columns}")

rows_before = len(df)
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
print(f"Dropped {rows_before - len(df):,} rows with missing {TARGET}; "
      f"{len(df):,} rows remain (feature nulls are imputed, not dropped).")

X = df[NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES]
y = df[TARGET]

# Split FIRST: every imputer/encoder/selector below is fitted on train only.
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {len(x_train):,} rows | Test: {len(x_test):,} rows")

# %%
# ## Training-only correlation look (EDA, not feature selection)
#
# The original heatmap correlated features with `Salary` over **all** rows and
# used it to hand-pick the model's inputs — test data influencing model design.
# Here the same look is restricted to numeric training columns and is purely
# descriptive; actual feature selection happens inside the pipeline below.

# %%
train_numeric = x_train[NUMERIC_FEATURES].copy()
train_numeric[TARGET] = y_train.values
corr = train_numeric.corr()[TARGET].drop(TARGET).sort_values()
corr

# %%
fig = px.bar(
    corr,
    title="Correlation with Salary (numeric features, training set only)",
    labels={"value": "Pearson r", "index": "Feature"},
)
fig.show()

# %%
# ## Pipeline: impute → encode → select features → regress
#
# - Numeric: median imputation, then standardisation.
# - `Education_Level`: most-frequent imputation, then ordinal encoding in true
#   educational order; an unseen level encodes as -1 rather than crashing.
# - `City` / `Department`: most-frequent imputation, then one-hot encoding;
#   unseen categories at predict time are ignored.
# - `SelectKBest(f_regression)`: feature selection **inside** the pipeline, so it
#   is refit within each cross-validation fold on training data only. `k` itself
#   is chosen by 5-fold CV on the training set (the original hand-picked 8
#   features from full-data correlations; k=8 is one of the candidates here).

# %%
preprocess = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), NUMERIC_FEATURES),
    ("education", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(
            categories=[EDUCATION_ORDER],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ]), ORDINAL_FEATURES),
    ("nominal", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]), NOMINAL_FEATURES),
])

pipeline = Pipeline([
    ("preprocess", preprocess),
    ("select", SelectKBest(score_func=f_regression)),
    ("model", LinearRegression()),
])

# k is a hyperparameter: choose it by CV on the TRAINING set only.
search = GridSearchCV(
    pipeline,
    param_grid={"select__k": [5, 8, 10, "all"]},
    cv=5,
    scoring="r2",
)
search.fit(x_train, y_train)

print("Best select__k:", search.best_params_["select__k"])
print(f"Best CV R2 (training folds): {search.best_score_:.4f}")

best_model = search.best_estimator_
feature_names = best_model.named_steps["preprocess"].get_feature_names_out()
selected = feature_names[best_model.named_steps["select"].get_support()]
print("\nSelected features:")
for name in selected:
    print(" -", name)

# %%
# ## Evaluate once on the held-out test set

# %%
y_predict = best_model.predict(x_test)

mse = mean_squared_error(y_test, y_predict)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_predict)

print(f"MSE:  {mse:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R2:   {r2:.4f}")

# %%
x = list(range(len(y_test)))

fig = go.Figure()

# Actual values
fig.add_trace(go.Scatter(
    x=x,
    y=y_test,
    mode='markers',
    name='Actual',
))

# Predicted values
fig.add_trace(go.Scatter(
    x=x,
    y=y_predict,
    mode='lines',
    name='Predicted'
))

fig.update_layout(
    title='Actual vs Predicted',
    yaxis_title='Salary',
    xaxis_title='Test-set row (arbitrary order)',
    width=1200,
    height=600
)

fig.show()

# %%
# ## Reading the results honestly
#
# - Report the CV R² (training folds) **and** the single test-set R²/RMSE together;
#   neither alone is the full picture.
# - The original PDF reported R² = 0.9187 / RMSE ≈ 19,672, but that came from
#   alphabetical education encoding, dropping ~46% of rows, and feature selection
#   on all rows including the test set — and the dataset is now unavailable, so
#   those numbers are **unverified and not reproducible**. Do not quote them as
#   this model's performance.
# - A linear model assumes additive, linear effects; salary drivers that interact
#   (e.g. experience × education) or act non-linearly will be missed.
