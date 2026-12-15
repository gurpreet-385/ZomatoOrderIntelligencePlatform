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