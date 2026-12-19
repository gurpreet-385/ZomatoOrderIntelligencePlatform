import json,joblib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,average_precision_score,root_mean_squared_error
from mlops.drift import compare,shifted
from src.report import table,save

train,test=[pd.read_csv(f"data/{s}.csv") for s in ("train","test")]
cfg=json.loads(Path("models/cancel_threshold.json").read_text())
t=cfg["threshold"]
upper=min((row for row in cfg["threshold_sweep"] if row["threshold"]>t),key=lambda r:r["cost_per_1000"])["threshold"]
p=joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:,1]
eta=joblib.load("models/eta_pipeline.joblib").predict(test)
flag=p>=t
rows=[]
errors=[]
for city,g in test.groupby("city"):
    i=g.index
    tn,fp,fn,tp=confusion_matrix(g.cancelled,flag[i]).ravel()
    rows.append([city,len(i),tp+fn,flag[i].mean(),tp/(tp+fn),fp/(fp+tn),tp/(tp+fp)])
    errors.append([city,root_mean_squared_error(g.delivery_time_min,eta[i])])
selection,opportunity=np.array([r[3:5] for r in rows]).T
ratio=selection.min()/selection.max()
fair=table("City Orders Positives Selection TPR FPR Precision",rows)
bands=[]
for name,action,mask in [(f"<{t}","No action",~flag),(f"{t} to below {upper}","Confirmation message",flag & (p<upper)),(f">={upper}","Human support call",p>=upper)]:
    cost=np.where(flag,(1-test.cancelled)*15,test.cancelled*120)
    bands.append([name,action,1000*mask.mean(),cost[mask].sum()*1000/len(p)])
privacy=[]
for file in "orders restaurants customers tickets interactions anomaly_truth help_center golden_set".split():
    if file in ("help_center","golden_set"):
        cols=json.loads(Path(f"data/{file}.json").read_text())[0]
    else:
        cols=pd.read_csv(f"data/{file}.csv",nrows=0).columns
    for key in cols:
        kind="non-identifying"
        if key in "order_id user_id customer_id restaurant_id ticket_id".split():
            kind="direct identifier"
        elif key in "order_ts city distance_km items order_value_inr monthly_orders avg_order_value_inr promo_share late_night_share".split() or (file=="tickets" and key=="text"):
            kind="quasi-identifier"
        privacy.append([file,key,kind])
save("reports/partE_serving_and_responsible_ai.md",["# Serving and responsible AI",
     "FastAPI loads both pipelines at startup. See docs/verification_log.md for parity, release gates and latency.",
     "## Test against training",compare(train,test),"## Shifted test against training",compare(train,shifted(test)),
     "Weather includes missing as a fourth category. Outer bins extend to infinity. Investigate significant drift and rule out collection errors first. Retrain after two consecutive significant windows with worsening labelled performance and require all gates again.",
     "## Cancellation fairness",fair,
     f"Parity gap {np.ptp(selection)}, opportunity gap {np.ptp(opportunity)}, selection ratio {ratio}, below 0.80 flag {ratio<.8}. Few positives per city make recall sensitive to individual cases. Audit missed cases by city before adjusting thresholds, since higher recall can increase unnecessary calls.",
     "## Oversight",table("Score Action Orders/1000 INR/1000",bands),
     "The lower cutoff minimises training OOF cost. The next tier uses the lowest-cost stricter sweep point. Costs apply INR 120 per miss and INR 15 per false alarm to both contact channels. Channel-specific savings are unknown. Staff verify before any intervention.",
     "## Privacy",table("File Field Classification",privacy),
     "Entity keys permit direct record lookup. Combinations of time, place and behaviour can permit linkage. Pseudonymisation replaces identifiers with codes that can be linked back using separate information. Anonymisation removes reasonably feasible routes to identification. Omit identifiers entirely because aggregate monitoring needs no customer linkage."])
save("docs/model_card_eta.md",["# Lasso ETA","Estimate minutes at checkout from the synthetic Part A training split. Actual prep is excluded. Avoid using error to penalise riders.",
    f"Test RMSE {root_mean_squared_error(test.delivery_time_min,eta)} minutes. Missing distances reduce reliability. See Part B for distance bands.",table("City RMSE",errors)])
save("docs/model_card_cancel_risk.md",["# Weighted XGBoost","Prioritise voluntary confirmation using the synthetic Part A training split. Scores reflect class weighting and may be poorly calibrated. Never automatically cancel an order.",
    f"Test average precision {average_precision_score(test.cancelled,p)} at model level. City metrics use cutoff {t}. Review contact burden across cities.",fair])
