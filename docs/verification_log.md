# Verification Log

## Phase 0 — Development environment

### Runtime verification

```text
Python: 3.12.6
PyTorch: 2.15.0+cpu
CUDA available: False
CUDA build: None
CPU threads: 12
```

### Dependency verification

Command:

```powershell
python -m pip check
```

Actual output:

```text
No broken requirements found.
```

### Combined package import verification

```text
numpy: 2.5.5 - PASS
pandas: 3.1.2 - PASS
scipy: 1.18.1 - PASS
scikit-learn: 1.10.0 - PASS
joblib: 1.6.0 - PASS
imbalanced-learn: 0.14.2 - PASS
xgboost: 3.4.1 - PASS
shap: 0.54.1 - PASS
torch: 2.15.0+cpu - PASS
transformers: 5.27.1 - PASS
sentence-transformers: 6.3.0 - PASS
chromadb: 1.5.9 - PASS
rank-bm25: 0.2.2 - PASS
fastapi: 0.168.1 - PASS
uvicorn: 0.57.0 - PASS
pydantic: 2.14.4 - PASS
httpx: 0.29.0 - PASS
httpx2: 2.18.1 - PASS
starlette: 1.10.0 - PASS
```

All 19 listed packages imported successfully.

The original verification command printed a hardcoded total of 18 packages. The actual number of successful imports was 19.

### PyTorch functional test

Actual output:

```text
Input: tensor([1., 2., 3.])
Output: tensor([2., 4., 6.])
Device: cpu
PyTorch functional test: PASS
```

### BM25 functional test

Actual output:

```text
Scores: [0.51082562 0.         0.        ]
BM25 functional test: PASS
```

### Temporary FastAPI functional test

Actual output:

```text
Status code: 200
Response: {'status': 'ok'}
FastAPI functional test: PASS
```

### Verification limitations

- The dependency dry run was performed in the existing virtual environment.
- Installation into a fresh environment has not yet been verified.
- The functional tests used small artificial inputs, not the assignment datasets.
- The temporary FastAPI test is not the completed Part E API.
- Local language model inference and vector database operations have not yet been tested.
- Docker is not currently installed.
- Assignment data generation and model training have not yet commenced.
## Part A1 — Original dataset generation and verification

### Generator integrity

- File: data/generate_data.py
- File size: 11825 bytes
- Random seed: 2026
- SHA256: d094a7e1dbb3fdfbb6a1e34adcb398271ea606f8ffb35316ddfc9845792058f2
- Hash comparison: PASS

### Generator execution

Command:

```powershell
python data/generate_data.py
```

Actual output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

### Independent dataset verification

Actual output:

```text
orders.csv: 12400 records
restaurants.csv: 240 records
customers.csv: 1800 records
anomaly_truth.csv: 120 records
interactions.csv: 19694 records
tickets.csv: 600 records
help_center.json: 18 records
golden_set.json: 16 records

Order columns: 16
Unique order IDs: 12000
Exact duplicate rows: 400

Dataset inventory verification: PASS
```

### Raw missing-value verification

| Column | Missing values |
|---|---:|
| distance_km | 493 |
| prep_time_min | 376 |
| rider_load | 376 |
| Total | 1245 |

The remaining columns reported zero missing values under the specified CSV loading configuration.

The generated record counts and raw missing-cell count match the assignment reference values.

No cleaning, imputation or train-test splitting has been performed at this stage.

## Part A Tasks 2-4 — Cleaning and preprocessing verification

Execution commands:

```powershell
$env:PYTHONPATH = "."
python -m py_compile src/cleaning.py scripts/partA_clean_and_audit.py
python scripts/partA_clean_and_audit.py
```

### Actual cleaning results

| Step | Rows | Missing cells |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| Remove exact duplicates | 12000 | 1200 |
| Standardise strings | 12000 | 1440 |
| Correct data types | 12000 | 1440 |
| Remove impossible values | 11960 | 1437 |

All implemented post-cleaning assertions passed.

### Stratified split

- Random seed: 42
- Stratification column: cancelled
- Training rows: 9568
- Test rows: 2392
- Order ID overlap: 0
- Training cancellation rate: 0.06542642140468227
- Test cancellation rate: 0.06563545150501672

### Training-only IQR statistics

- Q1: 404.0
- Q3: 1066.0
- IQR: 662.0
- Lower fence: -589.0
- Upper fence: 2059.0
- Training outliers: 124
- Test outliers: 30

All flagged records were retained.

### Training-only imputation statistics

- distance_km median: 3.56
- prep_time_min median: 18.2
- rider_load median: 2.0
- weather mode: clear

### Independent saved dataset verification

Actual output:

```text
train | rows: 9568 | columns: 17 | missing: 1148 | outliers: 124
test | rows: 2392 | columns: 17 | missing: 289 | outliers: 30
train_imputed | rows: 9568 | columns: 17 | missing: 0 | outliers: 124
test_imputed | rows: 2392 | columns: 17 | missing: 0 | outliers: 30

Saved dataset verification: PASS
```

The original generator SHA256 hash was rechecked and remained unchanged:

d094a7e1dbb3fdfbb6a1e34adcb398271ea606f8ffb35316ddfc9845792058f2

Merging, aggregation, exploratory analysis and hypothesis testing remain pending.
## Part A Tasks 5-8 — Aggregation and statistical verification

### Merge and aggregation

- Input training rows: 9568
- Merged rows: 9568
- Merged columns: 27
- Unmatched restaurants: 0
- Unmatched customers: 0
- Merge assertions: PASS
- NumPy/pandas maximum late percentage difference: 3.552713678801e-15
- NumPy/pandas maximum mean ETA difference: 1.421085471520e-14
- NumPy and pandas agreement: PASS

### Exploratory analysis

| Feature | Original skewness | Log skewness |
|---|---:|---:|
| delivery_time_min | 0.717260 | -0.089204 |
| order_value_inr | 10.577801 | 0.667194 |

Top three evaluated predictor correlations:

| Feature | Pearson correlation |
|---|---:|
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |

### Hypothesis tests

Significance level: 0.05.

| Test | Statistic | p-value | Decision |
|---|---:|---:|---|
| Shapiro-Wilk clear | 0.965823 | 2.174667e-09 | Reject normality |
| Shapiro-Wilk rain | 0.982344 | 9.231738e-06 | Reject normality |
| Mann-Whitney U | 5216525.0 | 3.269917044535404e-65 | Reject H0 |
| Kruskal-Wallis | 2.9935915756694977 | 0.5588984070362503 | Fail to reject H0 |
| Chi-square | 182.22491195400076 | 2.9172325184655284e-39 | Reject H0 |

### Confidence interval

- Sample size: 9568
- Mean: 53.916607 minutes
- Sample standard deviation: 14.557477
- Standard error: 0.148825
- Lower 95 percent bound: 53.624911
- Upper 95 percent bound: 54.208304

Both aggregation and statistical scripts executed successfully. All results were obtained from actual local execution.

The held-out test dataset was not used for these exploratory calculations or hypothesis tests.