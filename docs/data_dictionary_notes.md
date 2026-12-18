# Data Dictionary & Audit Notes

These notes record the integration and data-quality checks in the notebook using
the course-provided `Client.csv` and `Record.csv` files (100,000 rows × 100
merged columns). The source data is not included in this repository.

## Unit-scaling check: `change_rev` and `change_mou`

The course data dictionary describes these fields as percentage changes against
the previous three-month average. The notebook's first three raw records instead
show additions that yield the current values, consistent with absolute dollar
and minute differences:

| Row | `rev_Mean` | `change_rev` | Sum | `mou_Mean` | `change_mou` | Sum |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 23.9975 | -18.9975 | 5.0000 | 219.25 | -157.25 | 62.0000 |
| 1 | 57.4925 | 50.9875 | 108.4800 | 482.75 | 532.25 | 1015.0000 |
| 2 | 16.9900 | 0.0000 | 16.9900 | 10.25 | -4.25 | 6.0000 |

Treat thresholds such as `change_rev < -20` and `change_mou < -50` as dollar
and minute changes, respectively, unless the raw-data documentation is
independently confirmed. Inspect local ranges with:

```python
df[["change_rev", "change_mou"]].describe()
```

## Revenue quartile boundary

The direct cutoff `rev_Mean >= 70.75` includes tied values and missing-revenue
rows are excluded from `pd.qcut`. In the notebook results:

- The direct cutoff reports $1,389,943.13 per month ($16,679,317.59 per year).
- `pd.qcut` Tier 4 contains 24,910 accounts, has 48.61% churn, and reports
  $1,389,801.63 per month ($16,677,619.56 per year).
- `pd.qcut` excludes 357 rows with missing `rev_Mean`; its quartiles contain
  24,921, 24,901, 24,911, and 24,910 rows, respectively.

The $141.50 monthly difference is a boundary/tie effect; the direct cutoff and
quartile assignment are not interchangeable.

## Connecting EDA and Strategy B

EDA highlights Tier 4 (approximately the top 25% of spenders) because it
accounts for $1.39 million per month, or 48.4% of the $2.87 million monthly
churn loss across the four revenue tiers. Strategy B expands eligibility to
the top 50% of spenders (Tiers 3 and 4), then selects the top 20% by predicted
churn risk within that group. The notebook scales its 20,000-row holdout
simulation to a 100,000-account base.

## `eqpdays` boundary handling

Negative `eqpdays` values are treated as invalid and changed to missing before
training-only median imputation. The EDA chart uses `pd.cut(...,
include_lowest=True)` so valid day-zero handsets remain in the lowest age band.

## Missing-value audit (43 of 100 columns)

Counts, percentages, and dtypes below are copied from the notebook audit. The
six fields with more than 30% missing values are dropped before modeling;
remaining numeric features use training-set medians and remaining categorical
features use `"Unknown"`.

| # | Column | Missing Count | Missing (%) | Dtype | Action in Pipeline |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | numbcars | 49,366 | 49.37 | float64 | Dropped (>30% missing) |
| 2 | dwllsize | 38,308 | 38.31 | object | Dropped (>30% missing) |
| 3 | HHstatin | 37,923 | 37.92 | object | Dropped (>30% missing) |
| 4 | ownrent | 33,706 | 33.71 | object | Dropped (>30% missing) |
| 5 | dwlltype | 31,909 | 31.91 | object | Dropped (>30% missing) |
| 6 | lor | 30,190 | 30.19 | float64 | Dropped (>30% missing) |
| 7 | income | 25,436 | 25.44 | float64 | Train median |
| 8 | adults | 23,019 | 23.02 | float64 | Train median |
| 9 | infobase | 22,079 | 22.08 | object | Fill "Unknown" |
| 10 | hnd_webcap | 10,189 | 10.19 | object | Fill "Unknown" |
| 11 | prizm_social_one | 7,388 | 7.39 | object | Fill "Unknown" |
| 12 | avg6qty | 2,839 | 2.84 | float64 | Train median |
| 13 | avg6rev | 2,839 | 2.84 | float64 | Train median |
| 14 | avg6mou | 2,839 | 2.84 | float64 | Train median |
| 15 | kid3_5 | 1,732 | 1.73 | object | Fill "Unknown" |
| 16 | ethnic | 1,732 | 1.73 | object | Fill "Unknown" |
| 17 | kid0_2 | 1,732 | 1.73 | object | Fill "Unknown" |
| 18 | marital | 1,732 | 1.73 | object | Fill "Unknown" |
| 19 | forgntvl | 1,732 | 1.73 | float64 | Train median |
| 20 | creditcd | 1,732 | 1.73 | object | Fill "Unknown" |
| 21 | kid16_17 | 1,732 | 1.73 | object | Fill "Unknown" |
| 22 | truck | 1,732 | 1.73 | float64 | Train median |
| 23 | kid6_10 | 1,732 | 1.73 | object | Fill "Unknown" |
| 24 | kid11_15 | 1,732 | 1.73 | object | Fill "Unknown" |
| 25 | rv | 1,732 | 1.73 | float64 | Train median |
| 26 | change_mou | 891 | 0.89 | float64 | Train median |
| 27 | change_rev | 891 | 0.89 | float64 | Train median |
| 28 | hnd_price | 847 | 0.85 | float64 | Train median |
| 29 | datovr_Mean | 357 | 0.36 | float64 | Train median |
| 30 | ovrrev_Mean | 357 | 0.36 | float64 | Train median |
| 31 | vceovr_Mean | 357 | 0.36 | float64 | Train median |
| 32 | ovrmou_Mean | 357 | 0.36 | float64 | Train median |
| 33 | da_Mean | 357 | 0.36 | float64 | Train median |
| 34 | mou_Mean | 357 | 0.36 | float64 | Train median |
| 35 | totmrc_Mean | 357 | 0.36 | float64 | Train median |
| 36 | rev_Mean | 357 | 0.36 | float64 | Train median |
| 37 | roam_Mean | 357 | 0.36 | float64 | Train median |
| 38 | area | 40 | 0.04 | object | Fill "Unknown" |
| 39 | refurb_new | 1 | 0.00 | object | Fill "Unknown" |
| 40 | models | 1 | 0.00 | float64 | Train median |
| 41 | phones | 1 | 0.00 | float64 | Train median |
| 42 | dualband | 1 | 0.00 | object | Fill "Unknown" |
| 43 | eqpdays | 1 | 0.00 | float64 | Train median |
