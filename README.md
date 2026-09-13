# Employee Salary Prediction Using Multiple Linear Regression

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Data%20Viz-3F4F75.svg)](https://plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end machine learning project implementing **Multiple Linear Regression** to accurately predict employee compensation based on individual qualifications, professional experience, performance ratings, and organizational factors.

---

## Table of Contents

- [Overview](#overview)
- [Key Highlights](#key-highlights)
- [Workflow Architecture](#workflow-architecture)
- [Dataset & Feature Engineering](#dataset--feature-engineering)
- [Model Implementation](#model-implementation)
- [Evaluation & Performance](#evaluation--performance)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Author](#author)

---

## Overview

Accurate salary prediction models enable human resources and corporate management to formulate equitable compensation packages, reduce pay disparities, and forecast hiring budgets. This project explores real-world employee demographic and professional records, applies rigorous data preprocessing, evaluates multicollinearity and feature correlation, and trains an optimal **Ordinary Least Squares (OLS) Linear Regression** model.

---

## Key Highlights

- **Data Cleansing**: Handled controlled null values across 10,000 employee records, yielding a clean dataset of 5,431 records.
- **Categorical Encoding**: Implemented One-Hot Encoding for categorical attributes (`Education_Level`, `City`, `Department`).
- **Feature Selection**: Computed correlation matrices and generated Plotly heatmaps to isolate high-impact predictors (`Experience`, `Age`, `Performance_Score`, `Certifications`, `encoded_Education_Level`).
- **High Model Accuracy**: Achieved an **$R^2$ Score of 0.9187 (91.87% explained variance)** and an **RMSE of 19,671.93**.
- **Interactive Visualizations**: Interactive Plotly charts visualizing actual vs. predicted salary distributions.

---

## Workflow Architecture

```mermaid
flowchart TD
    A["Raw Dataset<br/>(10,000 records)"] --> B["Data Cleaning &<br/>Null Handling"]
    B --> C["Feature Encoding<br/>(One-Hot & Label)"]
    C --> D["Correlation Analysis &<br/>Feature Selection"]
    D --> E["80/20 Train-Test Split"]
    E --> F["Multiple Linear<br/>Regression Training"]
    F --> G["Model Evaluation<br/>(R², MSE, RMSE)"]
    G --> H["Plotly Prediction<br/>Visualizations"]
```

---

## Dataset & Feature Engineering

### Feature Overview

| Feature | Type | Description |
| :--- | :--- | :--- |
| `Age` | Numerical | Employee age in years |
| `Experience` | Numerical | Total years of professional experience (Strongest predictor: $r = 0.87$) |
| `Performance_Score` | Numerical | Employee annual performance rating |
| `Certifications` | Numerical | Total number of relevant technical certifications held |
| `Education_Level` | Categorical | Encoded educational attainment (Bachelor, Master, PhD, High School) |
| `City` | Categorical | Geographic location (Islamabad, Karachi, Lahore, Peshawar) |
| `Department` | Categorical | Functional business division (IT, Finance, HR, Sales) |
| **`Salary`** | **Target** | **Annual employee salary (USD / PKR)** |

### Correlation Insights
- **Years of Experience** exhibited the strongest positive linear correlation with salary ($r \approx 0.87$).
- **Age** also demonstrated strong positive alignment with compensation tiers ($r \approx 0.37$).
- **Performance Score** showed consistent positive predictive weight ($r \approx 0.17$).

---

## Model Implementation

- **Algorithm**: Multiple Linear Regression (`sklearn.linear_model.LinearRegression`)
- **Data Splitting**: 80% Training Set, 20% Testing Set (`random_state=42`)
- **Optimization Criterion**: Ordinary Least Squares (OLS) minimizing residual sum of squares:
  
$$\min_{w} ||Xw - y||_2^2$$

---

## Evaluation & Performance

The model demonstrated strong predictive generalization on unseen test data:

| Metric | Score / Value | Interpretation |
| :--- | :--- | :--- |
| **$R^2$ Score** | **0.9187 (91.87%)** | Over 91.8% of salary variance is captured by the model |
| **Mean Squared Error (MSE)** | `386,984,846.33` | Average squared prediction error |
| **Root Mean Squared Error (RMSE)** | `19,671.93` | Average prediction deviation in target units |

---

## Repository Structure

```plaintext
linear-regression-employee-salary-prediction/
├── linear_regression_employee_salary_prediction.pdf   # Complete analysis report & exported notebook
└── README.md                                          # Project documentation
```

---

## Getting Started

### Prerequisites

- Python 3.8+
- Scikit-Learn
- Pandas
- NumPy
- Plotly

### Environment Setup

```bash
pip install pandas numpy scikit-learn plotly
```

### Viewing Project Documentation

Inspect the complete experimental pipeline, code executions, and Plotly charts in [`linear_regression_employee_salary_prediction.pdf`](./linear_regression_employee_salary_prediction.pdf).

---

## Author

**Umair Nawaz**  
- GitHub: [@Umair-Nawaz0](https://github.com/Umair-Nawaz0)
