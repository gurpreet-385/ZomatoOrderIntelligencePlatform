from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal
from time import perf_counter
from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI,Request
from pydantic import BaseModel,Field
from app.support import answer
from app.console import router as console_router
from mlops.monitoring import record
from src.features import FEATURE_COLUMNS,build_features

class Order(BaseModel):
    restaurant_id:int=Field(gt=0,le=240)
    order_ts:datetime
    city:Literal["Delhi","Mumbai","Pune","Hyderabad","Bengaluru"]
    items:int=Field(ge=1)
    order_value_inr:float=Field(gt=0,allow_inf_nan=False)
    distance_km:float=Field(gt=0,allow_inf_nan=False)
    rider_load:int=Field(ge=0)
    weather:Literal["clear","rain","heavy_rain"]
    payment_mode:Literal["card","wallet","cod","upi"]
    promo_used:Literal[0,1]

class Question(BaseModel):
    question:str=Field(min_length=1,max_length=2000)

@asynccontextmanager
async def lifespan(app):
    app.state.eta=joblib.load("models/eta_pipeline.joblib")
    app.state.cancel=joblib.load("models/cancel_pipeline.joblib")
    for model in (app.state.eta,app.state.cancel):
        assert model[0].func is build_features
    app.state.threshold=json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    coverage_file=Path("models/coverage.json")
    if coverage_file.exists():
        app.state.coverage=json.loads(coverage_file.read_text())
    else:
        train=pd.read_csv("data/train.csv")
        errors=abs(train.delivery_time_min-app.state.eta.predict(train))
        app.state.coverage=(errors<=10).groupby(pd.cut(train.distance_km,[0,3,6,float("inf")],labels=False)).mean()
        try:
            coverage_file.write_text(json.dumps([float(x) for x in app.state.coverage]))
        except Exception:
            pass
    yield

app=FastAPI(lifespan=lifespan)
app.include_router(console_router)

@app.middleware("http")
async def monitor(request:Request,call_next):
    start=perf_counter()
    try:
        return await call_next(request)
    finally:
        if request.url.path in ("/predict/eta","/predict/cancel-risk"):
            record(request.url.path,getattr(request.state,"prediction",None),(perf_counter()-start)*1000)

@app.get("/")
def home():
    return {"message":"Welcome to Order Intelligence"}

@app.get("/health")
def health():
    return {"status":"ok"}

@app.get("/info")
def info():
    return dict(eta="Lasso v1",cancel="Weighted XGBoost v1",inputs=list(Order.model_fields),features=FEATURE_COLUMNS)

@app.post("/predict/eta")
def eta(order:Order,request:Request):
    value=float(app.state.eta.predict(pd.DataFrame([order.model_dump()]))[0])
    request.state.prediction=dict(eta_minutes=value,confidence=float(app.state.coverage[int(order.distance_km>3)+int(order.distance_km>6)]),model_version="Lasso v1")
    return request.state.prediction

@app.post("/predict/cancel-risk")
def cancel(order:Order,request:Request):
    p=float(app.state.cancel.predict_proba(pd.DataFrame([order.model_dump()]))[0,1])
    t=app.state.threshold
    request.state.prediction=dict(cancel_probability=p,flag=p>=t,threshold=t,model_version="Weighted XGBoost v1")
    return request.state.prediction

@app.post("/support/ask")
def ask(body:Question):
    return answer(body.question)
