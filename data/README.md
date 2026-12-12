# Dataset

**Original dataset unavailable.**

This project was built on a local file named
`expanded_employee_dataset_controlled_nulls.csv`, which is no longer available:
it was not found on Kaggle, in the author's Kaggle account, or in the author's
local files, and no public source for it could be identified. It appears to have
been a custom/synthetic course dataset (the name suggests an expanded dataset
with deliberately injected null values; it included Pakistani cities such as
Karachi and Peshawar).

Known schema from the project:

- 10,000 rows, 9 columns
- Features: `Age`, `Experience`, `Education_Level`, `City`, `Hours_per_week`,
  `Department`, `Performance_Score`, `Certifications`
- `Education_Level` categories, in order: `High School`, `Bachelor`, `Master`, `PhD`
- Target: `Salary`
- About 46% of rows contained nulls by design (5,431 rows remained after the
  original `dropna()`; the fixed code imputes feature nulls instead and only
  drops rows missing `Salary`)

No substitute dataset has been committed, because a different file would not
reproduce the reported results. **This project is not reproducible as-is** until
the original CSV is recovered or a replacement dataset with the same schema is
generated and the results are recomputed. To rerun, place a CSV with the schema
above at `data/expanded_employee_dataset_controlled_nulls.csv` (git-ignored;
never commit raw data).
