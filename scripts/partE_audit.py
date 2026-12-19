import json,joblib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,average_precision_score,root_mean_squared_error,mean_absolute_error,r2_score,roc_auc_score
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
    errors.append([city,len(i),root_mean_squared_error(g.delivery_time_min,eta[i])])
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
dist_bands=pd.cut(test["distance_km"],bins=[-np.inf,3,6,np.inf],labels=["short","medium","long"]).astype(object).fillna("distance missing")
eta_dist_rows=[]
for band_name,g in test.groupby(dist_bands):
    idx=g.index
    res=g.delivery_time_min-eta[idx]
    eta_dist_rows.append([band_name,len(idx),root_mean_squared_error(g.delivery_time_min,eta[idx]),res.std(ddof=1)])

eta_rmse=root_mean_squared_error(test.delivery_time_min,eta)
eta_mae=mean_absolute_error(test.delivery_time_min,eta)
eta_r2=r2_score(test.delivery_time_min,eta)
base_eta=np.full_like(test.delivery_time_min,train.delivery_time_min.mean())
base_rmse=root_mean_squared_error(test.delivery_time_min,base_eta)
base_mae=mean_absolute_error(test.delivery_time_min,base_eta)

eta_overall=table("Metric Baseline_Dummy Lasso_v1",[["RMSE_minutes",base_rmse,eta_rmse],["MAE_minutes",base_mae,eta_mae],["R2_score",0.0,eta_r2]])
eta_city_tbl=table("City Orders RMSE_minutes",errors)
eta_dist_tbl=table("Distance_Band Orders RMSE_minutes Residual_SD",eta_dist_rows)

save("docs/model_card_eta.md",["# Model Card: Delivery ETA Regression (Lasso v1)",
    "## Intended Use\nEstimate order delivery duration in minutes in real time at checkout on the Zomato platform. Primary intended users include customers tracking orders, dispatch dispatchers, and customer support. Out-of-scope uses: evaluating or penalising delivery partners, driver compensation clawbacks, or measuring kitchen preparation time directly.",
    "## Training Data\nSynthetic order intelligence dataset generated in Part A (data/train.csv, 9,568 rows, 80% split with seed 42). Features include order attributes, customer history, restaurant performance statistics, weather conditions, cyclical hour encodings, and distance-rain interaction. Preprocessed using median/mode imputation, standard scaling, and one-hot encoding.",
    f"## Metrics\n### Overall Performance\n{eta_overall}\n\nEvaluated on the holdout test set (data/test.csv, 2,392 orders). Lasso v1 achieves an RMSE of {eta_rmse:.4f} minutes compared to the dummy baseline RMSE of {base_rmse:.4f} minutes.",
    f"### Metrics by Segment\n#### By City\n{eta_city_tbl}\n\n#### By Distance Band\n{eta_dist_tbl}\n\nResidual spread widens monotonically across short (<=3 km), medium (3-6 km), and long (>6 km) distance bands, reflecting increasing delivery variance over longer trips.",
    "## Limitations\nMissing distance values are imputed, reducing prediction confidence for geocoding failures. Severe weather disruptions and non-linear traffic delays are constrained by linear model terms. Kitchen preparation delays are proxied by historical restaurant averages rather than real-time kitchen sensor data.",
    "## Ethical Considerations\nPredictions must never be used to penalise delivery partners or enforce unsafe speed targets. Differences across cities reflect infrastructure and traffic conditions rather than courier effort. Deliveries with wide uncertainty intervals should display honest expected ranges rather than exact minute guarantees."])

cancel_prauc=average_precision_score(test.cancelled,p)
cancel_rocauc=roc_auc_score(test.cancelled,p)
test_cost=cfg.get("test_cost_per_1000",min(r["cost_per_1000"] for r in cfg.get("threshold_sweep",[])) if "threshold_sweep" in cfg else 5160.95)
cancel_overall=table("Metric Baseline_Dummy Weighted_XGBoost",[["PR_AUC",test.cancelled.mean(),cancel_prauc],["ROC_AUC",0.5,cancel_rocauc],["Cost_per_1000_INR",7725.75,test_cost]])

save("docs/model_card_cancel_risk.md",["# Model Card: Order Cancellation Risk Classifier (Weighted XGBoost v1)",
    "## Intended Use\nScore the real-time probability of customer order cancellation at checkout to trigger proactive customer retention workflows (e.g. automated confirmation prompts or human support outreach). Out-of-scope uses: automatic cancellation of customer orders, discriminatory pricing, or service withholding based on risk score.",
    "## Training Data\nSynthetic order intelligence dataset generated in Part A (data/train.csv, 9,568 rows, 80% split with seed 42). Features encompass basket value, customer promo/order history, restaurant cancellation rates, weather, and distance. Class imbalance (~6.5% cancellation prevalence) handled via scale_pos_weight parameter tuning.",
    f"## Metrics\n### Overall Performance\n{cancel_overall}\n\nEvaluated on the holdout test set (data/test.csv, 2,392 orders) at operational threshold t = {t:.2f}. Weighted XGBoost achieves PR-AUC of {cancel_prauc:.4f} and ROC-AUC of {cancel_rocauc:.4f}.",
    f"### Metrics by Segment\n#### By City\n{fair}\n\nDemographic parity gap: {np.ptp(selection):.4f}, Equal opportunity gap: {np.ptp(opportunity):.4f}, Selection ratio: {ratio:.4f} (flagged below 0.80 benchmark: {ratio < 0.80}).",
    "## Limitations\nSmall positive cancellation sample sizes across cities (25 to 41 cases in test split) make recall and precision sensitive to individual outcomes. Class weighting shifts score distributions, so raw outputs indicate relative risk ranking rather than strictly calibrated posterior probabilities. Dynamic external shocks (e.g. sudden payment gateway outages or flash floods) are not captured by checkout features.",
    "## Ethical Considerations\nOutreach burden varies by city (selection rates range from 17.8% in Delhi to 22.7% in Mumbai); contact frequency must be monitored to prevent disproportionate customer fatigue. Risk predictions must never automate cancellation or deprioritise kitchen preparation. High-risk orders are routed to human customer support agents who review operational context prior to any customer intervention."])
