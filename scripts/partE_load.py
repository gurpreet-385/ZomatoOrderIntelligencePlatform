import pandas as pd
from fastapi.testclient import TestClient
from app.main import app,Order
from mlops.monitoring import summary,path
rows=pd.read_csv("data/test.csv").dropna().sample(200,random_state=42)
with TestClient(app) as client:
    for i,row in enumerate(rows[list(Order.model_fields)].to_dict("records")):
        endpoint="eta" if i%2 else "cancel-risk"
        assert client.post("/predict/"+endpoint,json=row).status_code==200
print("Counters, flagged share, P50 P95 P99 ms",*summary())
print(*path.read_text().splitlines()[-20:],sep="\n")
