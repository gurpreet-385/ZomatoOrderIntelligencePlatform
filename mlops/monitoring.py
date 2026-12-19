from collections import deque
from datetime import datetime,timezone
from threading import Lock
from pathlib import Path
import json
import numpy as np

lock=Lock()
flags=deque(maxlen=100)
latencies=[]
counts={"predictions":0,"errors":0}
path=Path("logs/predictions.jsonl")

def record(endpoint,data,ms):
    with lock:
        if not data:
            counts["errors"]+=1
            return
        counts["predictions"]+=1
        latencies.append(ms)
        if "flag" in data:
            flags.append(data["flag"])
        p=data.get("cancel_probability")
        row=dict(timestamp=datetime.now(timezone.utc).isoformat(),endpoint=endpoint,
                 model_version=data["model_version"],prediction=data.get("eta_minutes",p),
                 confidence=max(p,1-p) if p is not None else data["confidence"],
                 latency_ms=ms)
        path.parent.mkdir(exist_ok=True)
        with path.open("a") as f:
            print(json.dumps(row),file=f)

def summary():
    return counts,np.mean(flags),np.percentile(latencies,[50,95,99])
