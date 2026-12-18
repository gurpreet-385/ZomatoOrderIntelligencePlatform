# Part B - Cancellation Risk Classification

Positive class: cancelled = 1.

Random seed: 42.

PR-AUC is reported using average precision.

Training data SHA256: 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411

## Task 9 - Class imbalance

| Dataset | Negatives | Positives | Positive rate |
| --- | --- | --- | --- |
| Training | 8942 | 626 | 0.065426 |
| Test | 2235 | 157 | 0.065635 |

Never-cancel baseline accuracy: 0.934365.

No-skill PR-AUC: 0.065635.

Accuracy is misleading because the majority class dominates.
ROC-AUC may remain favourable while positive-class precision is poor.
PR-AUC focuses on detection of the minority cancellation class.

## Task 10 - Leakage demonstration

Deliberately leaky logistic test ROC-AUC: 0.997820.

The diagnostic model is not eligible for selection or deployment.

| Feature | Decision | Reason |
| --- | --- | --- |
| refund_issued | Excluded | Post-order information |
| delivery_time_min | Excluded | Actual delivery outcome |
| prep_time_min | Excluded | Actual preparation duration |
| avg_prep_min | Included | Restaurant-level estimate |
| rider_load | Included | Assumed available at prediction |
| cancelled | Target only | Outcome being predicted |
| restaurant_frequency | Included | Training-only counts |
| order_id | Excluded | Identifier |
| customer_id | Excluded | Identifier |
| is_value_outlier | Excluded | Not a model feature |

## Task 11 - Logistic regression

| Model or threshold | TN | FP | FN | TP | Precision | Recall | F1 | PR-AUC | ROC-AUC | Cost INR per 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Default logistic | 2229 | 6 | 144 | 13 | 0.684211 | 0.082803 | 0.147727 | 0.337088 | 0.803913 | 7261.705686 |
| Balanced logistic | 1652 | 583 | 43 | 114 | 0.163558 | 0.726115 | 0.266979 | 0.335297 | 0.805514 | 5813.127090 |

Manual precision, recall and F1 verification: PASS.

### Five example test predictions

| Order ID | Actual class | Probability | Predicted class |
| --- | --- | --- | --- |
| 100376 | 0 | 0.020481 | 0 |
| 105045 | 0 | 0.184713 | 0 |
| 105272 | 0 | 0.011803 | 0 |
| 104708 | 0 | 0.006726 | 0 |
| 101619 | 1 | 0.535340 | 1 |

## Task 12 - Five-fold model comparison

Stratified five-fold cross-validation, seed 42.

Imputation, scaling and encoding are fitted inside each fold.
SMOTE is applied inside the training pipeline only.

| Model | Precision | Recall | F1 | Mean PR-AUC | PR-AUC SD | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Weighted XGBoost | 0.166118 | 0.656533 | 0.264833 | 0.266141 | 0.029631 | 0.781556 |
| Logistic regression | 0.494084 | 0.047898 | 0.086978 | 0.264483 | 0.033535 | 0.779304 |
| SMOTE logistic regression | 0.154175 | 0.682197 | 0.251427 | 0.254043 | 0.029963 | 0.775129 |
| Balanced logistic regression | 0.151707 | 0.682146 | 0.248106 | 0.251497 | 0.028602 | 0.776870 |
| Balanced random forest | 0.219860 | 0.415429 | 0.286964 | 0.245745 | 0.038238 | 0.769902 |

Selected model: Weighted XGBoost.

Difference between top two mean PR-AUC scores: 0.001659.

Near tie relative to selected model fold SD: True.

Selection was based on training CV PR-AUC, not test scores.

## Task 13 - Decision tree pruning

| Tree | Depth | Train PR-AUC | Test PR-AUC | Gap |
| --- | --- | --- | --- | --- |
| Unconstrained tree | 21 | 1.000000 | 0.085851 | 0.914149 |
| Pruned tree | 4 | 0.223544 | 0.201864 | 0.021680 |

Reduction in train-test gap: 0.892469.

Manual root Gini: 0.122291609574.
Library root Gini: 0.122291609574.

Root Gini equality assertion: PASS.

### Pruned rules

```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- numeric__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  1.78
|   |   |   |--- numeric__rider_load <= 3.21
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  3.21
|   |   |   |   |--- class: 1
|--- numeric__distance_km >  1.52
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- numeric__restaurant_frequency <= -1.10
|   |   |   |   |--- class: 1
|   |   |   |--- numeric__restaurant_frequency >  -1.10
|   |   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.36
|   |   |--- categorical__weather_heavy_rain <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.27
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.27
|   |   |   |   |--- class: 0
|   |   |--- categorical__weather_heavy_rain >  0.50
|   |   |   |--- numeric__rating <= -0.66
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rating >  -0.66
|   |   |   |   |--- class: 1

```

## Task 14 - Cost-based threshold optimisation

False negative cost: INR 120.
False positive cost: INR 15.

Cost per 1000 = (120 * FN + 15 * FP) / N * 1000.

Thresholds from 0.05 to 0.95 in increments of 0.01.

Threshold selection uses training out-of-fold predictions.
Equal-cost ties select the smaller threshold.

Selected threshold: 0.57.

Minimum OOF cost per 1000: 5598.348662.

| Model or threshold | TN | FP | FN | TP | Precision | Recall | F1 | PR-AUC | ROC-AUC | Cost INR per 1000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Default 0.50 | 1724 | 511 | 47 | 110 | 0.177134 | 0.700637 | 0.282776 | 0.348836 | 0.803658 | 5562.290970 |
| Selected 0.57 | 1868 | 367 | 57 | 100 | 0.214133 | 0.636943 | 0.320513 | 0.348836 | 0.803658 | 5160.953177 |

The complete OOF threshold sweep is saved in cancel_threshold.json.

## Task 15 - SHAP explainability

Explanations refer to the weighted XGBoost candidate.
It is fitted on training data only.

SHAP contributions are expressed in raw log-odds margins.

| Feature | Mean absolute SHAP |
| --- | --- |
| numeric__rider_load | 0.433121 |
| numeric__distance_km | 0.412581 |
| categorical__payment_mode_cod | 0.394806 |
| numeric__order_value_inr | 0.389688 |
| numeric__promo_used | 0.217966 |

### Highest risk

Order ID: 107570.
XGBoost probability: 0.941578.
Base value: 0.000397.
Raw margin: 2.779863.
Reconstructed margin: 2.779863.

| Feature | Signed SHAP contribution |
| --- | --- |
| numeric__distance_km | 0.744996 |
| categorical__weather_heavy_rain | 0.723310 |
| categorical__payment_mode_cod | 0.509378 |

Raw margin reconstruction assertion: PASS.

Operational interpretation: numeric__distance_km has the strongest contribution for this order and increases its model-estimated cancellation risk.

This explanation is predictive, not causal.

### Median risk

Order ID: 103742.
XGBoost probability: 0.309455.
Base value: 0.000397.
Raw margin: -0.802667.
Reconstructed margin: -0.802668.

| Feature | Signed SHAP contribution |
| --- | --- |
| numeric__distance_km | -0.538444 |
| numeric__rider_load | 0.389426 |
| numeric__order_value_inr | -0.330551 |

Raw margin reconstruction assertion: PASS.

Operational interpretation: numeric__distance_km has the strongest contribution for this order and reduces its model-estimated cancellation risk.

This explanation is predictive, not causal.

### Lowest risk

Order ID: 104708.
XGBoost probability: 0.024572.
Base value: 0.000397.
Raw margin: -3.681279.
Reconstructed margin: -3.681279.

| Feature | Signed SHAP contribution |
| --- | --- |
| numeric__rider_load | -1.149266 |
| numeric__promo_used | -0.697594 |
| numeric__distance_km | -0.696749 |

Raw margin reconstruction assertion: PASS.

Operational interpretation: numeric__rider_load has the strongest contribution for this order and reduces its model-estimated cancellation risk.

This explanation is predictive, not causal.

## Task 16 - Saved model

Model: Weighted XGBoost.

Model size: 39220 bytes.

SHA256: ad1f546a9f34672dd14f58e807ee976c59bde015c10c2d0cd322e2c694cff165.

First pipeline step: feature engineering.

Five-row reload prediction verification: PASS.

Model size limit verification: PASS.

Actual operational feature availability requires validation.

Evaluation uses the supplied synthetic datasets only.
