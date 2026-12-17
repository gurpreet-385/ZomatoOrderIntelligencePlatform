# Zomato Order Intelligence Platform

## Project overview

This capstone project implements an order intelligence platform using synthetic data supplied through the assignment's data generator.

The project covers data preparation, statistical analysis, delivery ETA prediction, cancellation risk prediction, neural networks, customer intelligence, retrieval-augmented customer support, API deployment and responsible AI.

## Development environment

- Operating system: Windows 11
- Python: 3.12.6
- RAM: 15.7 GB
- Processing: CPU
- Editor: Visual Studio Code
- Version control: Git
- Virtual environment: .venv

## Technology stack

| Component | Library |
|---|---|
| Data processing | NumPy, pandas |
| Statistical analysis | SciPy |
| Machine learning | scikit-learn, XGBoost |
| Imbalanced classification | imbalanced-learn |
| Explainability | SHAP |
| Neural networks | PyTorch CPU |
| Model persistence | joblib |
| Language models | Transformers |
| Embeddings | Sentence Transformers |
| Vector storage | ChromaDB |
| Sparse retrieval | BM25 |
| API serving | FastAPI, Uvicorn |
| Validation | Pydantic |
| API testing | HTTPX, HTTPX2 |

Exact package versions are recorded in `requirements.txt`. The Windows dependency inventory is recorded in `docs/environment_windows.txt`.

## Environment setup

Run the following commands from the repository root using Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
$env:PYTHONPATH = "."
```

The existing development environment returned `No broken requirements found` during dependency verification.

## Repository structure

| Directory | Purpose |
|---|---|
| data/ | Data generator and datasets |
| src/ | Reusable processing and feature engineering modules |
| scripts/ | Assignment execution scripts |
| reports/ | Analysis and evaluation reports |
| experiments/ | Experiment records |
| models/ | Saved model artefacts |
| prompts/ | Language model prompts |
| app/ | FastAPI application |
| guardrails/ | Input and output safety checks |
| mlops/ | Release gates, monitoring and drift detection |
| tests/ | API verification |
| docs/ | Verification records, model cards and decisions |
| logs/ | Local prediction logs |
| chroma_store/ | Local vector database |

The virtual environment, prediction logs and Chroma store are excluded from version control.

## Current implementation status

Environment setup and dependency verification have been completed.

Parts A to E have not yet been implemented. Dataset documentation, reproduction commands, model evaluation results and API instructions will be added as the corresponding tasks are completed.

Docker is not currently installed in the development environment. Local language model and embedding model execution have not yet been verified.

## Dataset and data dictionary

The datasets are synthetic and generated using the assignment-supplied `data/generate_data.py` with random seed 2026.

### orders.csv

| Column | Raw dtype | Intended clean type | Description |
|---|---|---|---|
| order_id | int64 | Integer | Order identifier |
| customer_id | int64 | Integer | Customer identifier |
| restaurant_id | int64 | Integer | Restaurant identifier |
| order_ts | str | Datetime | Order timestamp |
| city | str | String | City associated with the order |
| items | int64 | Integer | Number of ordered items |
| order_value_inr | str | Float | Order value in Indian rupees |
| distance_km | float64 | Float | Delivery distance in kilometres |
| prep_time_min | float64 | Float | Preparation time in minutes |
| rider_load | float64 | Numeric | Rider workload |
| weather | str | Categorical | Weather conditions |
| payment_mode | str | Categorical | Payment method |
| promo_used | int64 | Binary | Promotion usage indicator |
| delivery_time_min | float64 | Float | Delivery duration and regression target |
| cancelled | int64 | Binary | Cancellation indicator and classification target |
| refund_issued | int64 | Binary | Post-outcome refund indicator and potential leakage variable |

### Other generated datasets

| File | Records | Columns or purpose |
|---|---:|---|
| restaurants.csv | 240 | restaurant_id, cuisine, rating, avg_prep_min, price_tier |
| customers.csv | 1800 | customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share |
| anomaly_truth.csv | 120 | order_id; ground truth for anomaly evaluation |
| interactions.csv | 19694 | user_id, restaurant_id, rating |
| tickets.csv | 600 | ticket_id, text, category |
| help_center.json | 18 | Synthetic support knowledge base |
| golden_set.json | 16 | Support assistant evaluation dataset |

### Raw dataset verification

| Metric | Actual result |
|---|---:|
| Order records | 12400 |
| Order columns | 16 |
| Unique order IDs | 12000 |
| Exact duplicate rows | 400 |
| Missing distance_km values | 493 |
| Missing prep_time_min values | 376 |
| Missing rider_load values | 376 |
| Total raw missing cells | 1245 |

The raw CSV was loaded using `keep_default_na=False` and `na_values=[""]`. Literal missing-value markers in string columns require separate standardisation.

### Reproduce dataset generation

From the repository root:

```powershell
python data/generate_data.py
```

Actual generation output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

All eight generated datasets were independently read and their record counts verified. Data cleaning, splitting and imputation are performed separately.

### Reproduce Part A cleaning and preprocessing

From the repository root with the Python virtual environment activated:

```powershell
$env:PYTHONPATH = "."
python scripts/partA_clean_and_audit.py
```

Verified results:

- Cleaned orders: 11960
- Training orders: 9568
- Test orders: 2392
- Train-test order ID overlap: 0
- Total flagged order-value outliers: 154
- Missing cells after imputation: 0 in both datasets

Generated preprocessing files:

| File | Purpose |
|---|---|
| data/train.csv | Non-imputed training dataset for Part B pipelines |
| data/test.csv | Non-imputed held-out test dataset |
| data/train_imputed.csv | Training dataset imputed using training-only statistics |
| data/test_imputed.csv | Test dataset imputed using training-only statistics |
| reports/partA_data_audit.md | Reproducible data cleaning and preprocessing audit |

All four datasets contain the derived binary column `is_value_outlier`. The flag is calculated using IQR fences learned exclusively from training data.

The original generated datasets remain unchanged.

### Reproduce the complete Part A audit

Run these scripts in order from the repository root with the virtual environment activated:

```powershell
$env:PYTHONPATH = "."
python scripts/partA_clean_and_audit.py
python scripts/partA_aggregation.py
python scripts/partA_statistics.py
```

The scripts collectively regenerate `reports/partA_data_audit.md`.

Verified execution results:

- Cleaned orders: 11960.
- Training orders: 9568.
- Test orders: 2392.
- Missing cells after imputation: 0 in both datasets.
- Merged training orders: 9568.
- Unmatched restaurant and customer records: 0.
- Maximum NumPy/pandas late percentage difference: 3.552713678801e-15.
- Maximum NumPy/pandas mean delivery-time difference: 1.421085471520e-14.
- Mann-Whitney U p-value: 3.269917044535404e-65.
- Kruskal-Wallis p-value: 0.5588984070362503.
- Chi-square p-value: 2.9172325184655284e-39.
- Mean training delivery time: 53.916607 minutes.
- 95 percent confidence interval: [53.624911, 54.208304] minutes.

All exploratory and hypothesis-test statistics use training data only. Historical data-quality counts describe defects in the unique raw orders.