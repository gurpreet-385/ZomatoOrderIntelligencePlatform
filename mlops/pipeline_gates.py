import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score,root_mean_squared_error

def quality(train,models,minimum=.05):
    errors=[]
    y=train.cancelled
    if y.isna().any() or set(y)!={0,1} or y.value_counts(normalize=True).min()<minimum:
        errors.append("invalid binary target or insufficient minority share")
    for model,n in zip(models,[31,37]):
        x=model[:-1].transform(train)
        if x.shape[1]!=n or not np.isfinite(x).all():
            errors.append(f"expected {n} finite columns")
        if (np.ptp(x,axis=0)==0).any():
            errors.append(f"constant feature in {n}-column matrix")
    return not errors,errors

def performance(y,p,eta,baseline):
    errors=[]
    if root_mean_squared_error(y.delivery_time_min,eta)>.7*baseline:
        errors.append("ETA improvement below 30%")
    if not np.isfinite(p).all() or average_precision_score(y.cancelled,p)<2*y.cancelled.mean():
        errors.append("invalid probabilities or PR-AUC below twice prevalence")
    return not errors,errors

def output(labels,eta):
    errors=[]
    if not np.isin(labels,[0,1]).all():
        errors.append("nonbinary labels")
    if not (eta>0).all():
        errors.append("invalid ETA")
    return not errors,errors

if __name__=="__main__":
    train=pd.read_csv("data/train.csv")
    test=pd.read_csv("data/test.csv")
    if "--fail" in sys.argv:
        train["promo_used"]=0
    a,b=[joblib.load(f"models/{k}_pipeline.joblib") for k in ("eta","cancel")]
    eta=a.predict(test)
    p=b.predict_proba(test)[:,1]
    threshold=json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    baseline=root_mean_squared_error(test.delivery_time_min,np.full(len(test),train.delivery_time_min.mean()))
    print("baseline RMSE, ETA RMSE, AP",baseline,root_mean_squared_error(test.delivery_time_min,eta),average_precision_score(test.cancelled,p))
    results=dict(data=quality(train,[a,b]),model=performance(test,p,eta,baseline),output=output(p>=threshold,eta))
    for name,(ok,reasons) in results.items():
        print(name,"PASS" if ok else "FAIL",*reasons)
    sys.exit(int(any(not ok for ok,_ in results.values())))
