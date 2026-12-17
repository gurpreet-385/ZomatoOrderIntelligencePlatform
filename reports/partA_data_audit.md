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

## Task 5 - Merging and aggregation

Only the imputed training dataset was used.

- Merged training rows: 9568
- Unmatched restaurant records: 0
- Unmatched customer records: 0
- Merge assertions: PASS

### City and weather aggregation

Cancellation rate is expressed as a proportion.

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

### Percentage of orders exceeding 60 minutes

| city | percentage_above_60 |
| --- | --- |
| Bengaluru | 30.285412 |
| Mumbai | 30.108542 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Pune | 30.020387 |

## Task 6 - NumPy verification

The same merged training dataframe was used for both calculations.

Boolean masks and axis operations were used without Python loops over data rows.

### Mean delivery time matrix (minutes)

| city | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

| Comparison | Maximum absolute difference |
|---|---:|
| Percentage above 60 minutes | 3.552713678801e-15 |
| Mean delivery time matrix | 1.421085471520e-14 |

Both differences are within 1e-6.

NumPy and pandas agreement: PASS

## Task 7 - Exploratory analysis

### Skewness before and after natural log

| feature | original_skewness | log_skewness |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.089204 |
| order_value_inr | 10.577801 | 0.667194 |

### Top three numeric predictor correlations

Ranked by absolute Pearson correlation. Identifiers and post-outcome variables are excluded.

| feature | pearson_r |
| --- | --- |
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |

### Four dimensions of data quality

Historical defects were counted on unique raw orders, before cleaning steps 2-4. Affected rows are union counts within each dimension.

| dimension | defect | affected_rows | cleaning_step |
| --- | --- | --- | --- |
| Accuracy | Zero items: 25; negative distance: 15 | 40 | 4 |
| Completeness | Rows with empty cells: 1165; literal NA weather: 240 | 1382 | 2 identifies NA; Task 4 imputes |
| Consistency | Day-first timestamps: 2400; city variants: 1438; non-numeric value strings: 1200 | 4408 | 2 and 3 |
| Timeliness | Outside window: 0; future timestamps: 0 | 0 | None required |

## Task 8 - Hypothesis tests

### Shapiro-Wilk normality checks

- H0: The sample follows a normal distribution.
- H1: The sample does not follow a normal distribution.
- Significance level: 0.05.

| weather | sample_size | W | p_value | reject_normality |
| --- | --- | --- | --- | --- |
| clear | 500 | 0.965823 | 2.174667e-09 | True |
| rain | 500 | 0.982344 | 9.231738e-06 | True |

- clear: Normality is rejected.
- rain: Normality is rejected.

At least one Shapiro-Wilk test rejected normality, so the Mann-Whitney U test is used.

- Clear mean delivery time: 51.522903
- Rain mean delivery time: 57.468680
- Clear orders: 6759
- Rain orders: 2053

### Weather comparison - Mann-Whitney U

- H0: Clear and rain delivery-time distributions are equal.
- H1: Clear and rain delivery-time distributions differ.
- Test statistic: 5216525
- p-value: 3.269917045e-65
- Significance level: 0.05
- Decision: Delivery-time distributions differ between clear and rain conditions.

Type I error: Concluding that delivery times differ between clear and rain conditions when the null hypothesis is actually true.

Type II error: Failing to detect a real delivery-time difference between clear and rain conditions.

### City comparison - Kruskal-Wallis

- H0: Delivery-time distributions are equal across cities.
- H1: At least one city distribution differs.
- Test statistic: 2.993591576
- p-value: 0.558898407
- Significance level: 0.05
- Decision: There is insufficient evidence of delivery-time differences across cities.

### Payment mode - Chi-square independence test

- H0: Payment mode and cancellation are independent.
- H1: Payment mode and cancellation are associated.
- Test statistic: 182.224912
- p-value: 2.917232518e-39
- Significance level: 0.05
- Decision: Payment mode and cancellation are statistically associated in the training data.

- Degrees of freedom: 3
- Minimum expected frequency: 59.668896

#### Observed frequencies

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

#### Expected frequencies

| payment_mode | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

A significant association would not establish causation because other order characteristics may influence both payment choice and cancellation.

### 95 percent confidence interval

Formula: mean +/- 1.96 * sample SD / sqrt(n).

| n | mean | sample_sd | standard_error | lower_95 | upper_95 |
| --- | --- | --- | --- | --- | --- |
| 9568 | 53.916607 | 14.557477 | 0.148825 | 53.624911 | 54.208304 |

If the sampling procedure were repeated many times under the same assumptions, approximately 95 percent of intervals constructed this way would contain the true population mean.
