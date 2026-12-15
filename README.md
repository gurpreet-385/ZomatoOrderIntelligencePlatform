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