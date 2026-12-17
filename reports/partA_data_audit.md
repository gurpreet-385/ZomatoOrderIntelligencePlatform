# Part A - Data Foundation and Statistical Audit

## Cleaning, outlier flagging and imputation

| Step | Rows | Missing cells |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| 1. Remove exact duplicates | 12000 | 1200 |
| 2. Standardise strings | 12000 | 1440 |
| 3. Correct data types | 12000 | 1440 |
| 4. Remove impossible values | 11960 | 1437 |
| Training split | 9568 | 1148 |
| Test split | 2392 | 289 |
| Training after outlier flagging | 9568 | 1148 |
| Test after outlier flagging | 2392 | 289 |
| Training after imputation | 9568 | 0 |
| Test after imputation | 2392 | 0 |

## Post-cleaning assertions

All mandatory post-cleaning assertions passed.

Cleaned row count: 11960

## Stratified train-test split

Random seed: 42.

Split ratio: 80 percent training, 20 percent test.

Stratification column: cancelled.

| Dataset | Rows | Cancellation rate |
|---|---:|---:|
| Cleaned | 11960 | 0.065468 |
| Training | 9568 | 0.065426 |
| Test | 2392 | 0.065635 |

## Training-only outlier fences

| Statistic | Value |
|---|---:|
| Q1 | 404.000000 |
| Q3 | 1066.000000 |
| IQR | 662.000000 |
| Lower fence | -589.000000 |
| Upper fence | 2059.000000 |

| Dataset | Flagged orders |
|---|---:|
| Training | 124 |
| Test | 30 |

All flagged orders were retained without capping.

## Training-only imputation

| Column | Method | Learned value |
|---|---|---:|
| distance_km | Median | 3.560000 |
| prep_time_min | Median | 18.200000 |
| rider_load | Median | 2.000000 |
| weather | Mode | clear |

All imputation statistics were learned from the training set only.

Both imputed datasets passed zero-missing-value assertions.

The non-imputed train.csv and test.csv retain their missing values for Part B pipelines.

Merging, aggregation, exploratory analysis and hypothesis testing are pending.
