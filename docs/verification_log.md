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