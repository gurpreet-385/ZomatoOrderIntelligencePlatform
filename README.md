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

### Linux / macOS (Bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip check
export PYTHONPATH="."
```

### Windows (PowerShell)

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
## Reproduce the full project

Use the environment above from the repository root. Commands can be run with standard `PYTHONPATH=. python scripts/<name>.py` (Linux/macOS) or with `$env:PYTHONPATH = "."` (Windows PowerShell). Use only trusted model files. The training commands overwrite local reports and models.

### Linux / macOS (Bash)

```bash
export PYTHONPATH="."

# Part A — Data Foundation
python data/generate_data.py                 # 12400 orders, 400 duplicate rows
python scripts/partA_clean_and_audit.py      # 11960 cleaned rows
python scripts/partA_aggregation.py          # matched joins, NumPy differences below 1e-6
python scripts/partA_statistics.py           # training mean 53.916607 minutes

# Part B — ETA Regression, Cancellation Risk & Neural Challenger
python scripts/partB_eta.py                  # Lasso test RMSE 5.577920
python scripts/partB_cancel.py               # weighted XGBoost AP 0.348836, threshold 0.57
python scripts/partB_neural.py               # 4737 parameters, best epoch 6

# Part C — Customer Intelligence & Recommender
python scripts/partC_customer_intelligence.py # K=3, item RMSE 1.005450

# Part D — Support Assistant, RAG & Evaluation
python scripts/partD_download.py             # cache huggingface models
python scripts/partD_build_index.py          # 18 policies, three RF matches
python scripts/partD_search.py               # Cross MRR 0.861979, threshold 0.25
python scripts/partD_evaluate.py             # both triage accuracies 1.0, judge accuracy 4.375/5

# Part E — Serving, Verification, Responsible AI & Auditing
python scripts/partE_audit.py                # city selection ratio 0.784314
python scripts/partE_verify.py               # API parity, gates (including expected exit 1), 200 requests, health 200
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Windows (PowerShell)

```powershell
$env:PYTHONPATH = "."

# Part A — Data Foundation
python data/generate_data.py                 # 12400 orders, 400 duplicate rows
python scripts/partA_clean_and_audit.py      # 11960 cleaned rows
python scripts/partA_aggregation.py          # matched joins, NumPy differences below 1e-6
python scripts/partA_statistics.py           # training mean 53.916607 minutes

# Part B — ETA Regression, Cancellation Risk & Neural Challenger
python scripts/partB_eta.py                  # Lasso test RMSE 5.577920
python scripts/partB_cancel.py               # weighted XGBoost AP 0.348836, threshold 0.57
python scripts/partB_neural.py               # 4737 parameters, best epoch 6

# Part C — Customer Intelligence & Recommender
python scripts/partC_customer_intelligence.py # K=3, item RMSE 1.005450

# Part D — Support Assistant, RAG & Evaluation
python scripts/partD_download.py             # cache huggingface models
python scripts/partD_build_index.py          # 18 policies, three RF matches
python scripts/partD_search.py               # Cross MRR 0.861979, threshold 0.25
python scripts/partD_evaluate.py             # both triage accuracies 1.0, judge accuracy 4.375/5

# Part E — Serving, Verification, Responsible AI & Auditing
python scripts/partE_audit.py                # city selection ratio 0.784314
python scripts/partE_verify.py               # API parity, gates (including expected exit 1), 200 requests, health 200
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For serving with the committed models, run the download and index commands then start Uvicorn. Inspect /docs for schemas and /info for model inputs. Verification needs port 8000 free. It runs tests/api_checks.py, mlops/pipeline_gates.py with and without --fail, and scripts/partE_load.py. Captured stdout is in logs/verification.txt.

### Free resources and limitations

The CPU stack uses normalised sentence-transformers/all-MiniLM-L6-v2, cosine Chroma and cross-encoder/ms-marco-MiniLM-L-6-v2. Weights are cached outside Git. Qwen2.5-0.5B-Instruct weights were unavailable during evaluation. The direct download timed out after 180 seconds with 145143761 of 988097824 bytes. The permitted deterministic stub uses ticket keywords, security heuristics, verbatim policy text and lexical scoring. Template accuracy cannot establish performance on real tickets. Docker was unavailable. Without the ignored index the container refuses policy queries.

The neural report includes the deployment decision from docs/serving_recommendation.md. Human grading uses a JSON list of eight integers from 1 to 5 for the first eight answers in report order in docs/human.json. Rerun partD_evaluate.py after grading.
