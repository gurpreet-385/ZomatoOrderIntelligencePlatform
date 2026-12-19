import os
from pathlib import Path
os.environ.setdefault("HF_HOME",str(Path(".cache").resolve()))
from huggingface_hub import snapshot_download

for model,version in [
    ("sentence-transformers/all-MiniLM-L6-v2","1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    ("cross-encoder/ms-marco-MiniLM-L-6-v2","233902d25c440f23af6f7d6e94d2946bac0bee0a")
]:
    print(snapshot_download(model,revision=version,allow_patterns=["*.json","*.txt","model.safetensors"]))
