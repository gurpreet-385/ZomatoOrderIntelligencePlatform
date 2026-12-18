# Part B Stage 1 - Delivery Time Regression

## Task 1 - Problem framing and baseline

The objective is to estimate delivery duration in minutes. This is supervised regression with delivery_time_min as the target.

RMSE is the principal metric. The baseline predicts the full training-set mean. The required improvement is at least 30 percent.

- Training mean: 53.916607 minutes
- Baseline test RMSE: 14.749624 minutes
- Final test RMSE: 5.577920 minutes
- Relative improvement: 62.182631 percent
- Success criterion met: True

## Task 2 - Feature engineering and leakage register

| column | decision | reason |
| --- | --- | --- |
| order_id | Excluded | Identifier only |
| customer_id | Excluded | Raw customer identifier |
| restaurant_id | Derived only | Frequency encoding and restaurant attributes |
| order_ts | Derived only | Hour, peak hour and cyclical encoding |
| delivery_time_min | Excluded | Regression target |
| cancelled | Excluded | Future order outcome |
| refund_issued | Excluded | Post-outcome information |
| prep_time_min | Excluded | Actual preparation time is not known at order placement |
| rider_load | Included | Assumed current workload is available at prediction time |
| is_value_outlier | Excluded | Derived audit flag; not required for serving |

Raw non-imputed Part A data is used. Median imputation, scaling and categorical encoding are fitted inside each pipeline.

Restaurant frequency counts are computed once from the full training set, as permitted by the brief because they contain no target.

Features include restaurant attributes, hour, peak-hour flag, cyclical hour encoding, distance-rain interaction and distance bands.

- Engineered features: 19
- Linear transformed features: 31
- Design rank including intercept: 32/32
- Full rank assertion: PASS

## Task 3 - Linear regression and KNN

### Three largest linear coefficients

| feature | coefficient_minutes | interpretation |
| --- | --- | --- |
| categorical__weather_heavy_rain | 14.039353 | Predicted minute difference relative to baseline category clear. |
| numeric__distance_km | 11.252838 | Change in predicted minutes per one training standard deviation increase, other features fixed. |
| categorical__weather_rain | 5.978601 | Predicted minute difference relative to baseline category clear. |

Categorical baselines: {"city": "Bengaluru", "weather": "clear", "payment_mode": "card", "cuisine": "Biryani", "price_tier": "1", "distance_band": "long"}

### KNN cross-validation results

| k | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- |
| 3 | 8.238533 | 0.218238 | 8.132582 |
| 5 | 7.761290 | 0.232381 | 7.564925 |
| 7 | 7.573757 | 0.243951 | 7.401228 |
| 9 | 7.501129 | 0.239797 | 7.327512 |
| 11 | 7.459879 | 0.248027 | 7.276373 |
| 13 | 7.461635 | 0.265074 | 7.300520 |
| 15 | 7.466818 | 0.266875 | 7.319908 |
| 17 | 7.465370 | 0.271899 | 7.311985 |
| 19 | 7.460317 | 0.267520 | 7.308147 |
| 21 | 7.476311 | 0.281424 | 7.322306 |
| 23 | 7.481598 | 0.279731 | 7.309757 |
| 25 | 7.495301 | 0.274158 | 7.328477 |
| 27 | 7.518583 | 0.271864 | 7.364333 |
| 29 | 7.541173 | 0.267867 | 7.389080 |
| 31 | 7.563090 | 0.266660 | 7.394759 |

## Task 4 - Regularisation

| model | alpha | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- | --- |
| Ridge | 0.000100 | 5.420625 | 0.168476 | 5.425833 |
| Ridge | 0.001000 | 5.420625 | 0.168476 | 5.425832 |
| Ridge | 0.010000 | 5.420624 | 0.168477 | 5.425827 |
| Ridge | 0.100000 | 5.420620 | 0.168480 | 5.425771 |
| Ridge | 1.000000 | 5.420592 | 0.168516 | 5.425223 |
| Ridge | 10.000000 | 5.421426 | 0.168913 | 5.421077 |
| Ridge | 100.000000 | 5.483032 | 0.173419 | 5.448227 |
| Ridge | 1000.000000 | 6.019545 | 0.186845 | 5.909775 |
| Lasso | 0.000100 | 5.420509 | 0.168470 | 5.425668 |
| Lasso | 0.001000 | 5.419533 | 0.168420 | 5.424247 |
| Lasso | 0.010000 | 5.415569 | 0.168167 | 5.416014 |
| Lasso | 0.100000 | 5.460584 | 0.170667 | 5.426370 |
| Lasso | 1.000000 | 6.487690 | 0.165816 | 6.451759 |
| Lasso | 10.000000 | 13.503126 | 0.313048 | 13.268822 |
| Lasso | 100.000000 | 14.555099 | 0.291251 | 14.309301 |
| Lasso | 1000.000000 | 14.555099 | 0.291251 | 14.309301 |
| Lasso | 0.010000 | 5.415569 | 0.168167 | 5.416014 |
| ElasticNet | 0.000100 | 5.420552 | 0.168488 | 5.425514 |
| ElasticNet | 0.001000 | 5.420132 | 0.168586 | 5.422920 |
| ElasticNet | 0.010000 | 5.433159 | 0.169634 | 5.417273 |
| ElasticNet | 0.100000 | 5.747032 | 0.179969 | 5.665663 |
| ElasticNet | 1.000000 | 7.605671 | 0.206631 | 7.465293 |
| ElasticNet | 10.000000 | 13.647943 | 0.276996 | 13.443621 |
| ElasticNet | 100.000000 | 14.555099 | 0.291251 | 14.309301 |
| ElasticNet | 1000.000000 | 14.555099 | 0.291251 | 14.309301 |

### Selected penalty strengths

| model | alpha | cv_rmse |
| --- | --- | --- |
| Ridge | 1.000000 | 5.420592 |
| Lasso | 0.010000 | 5.415569 |
| ElasticNet | 0.001000 | 5.420132 |

Lasso coefficients exactly zero: 13

Zeroed features: numeric__items, numeric__hour, numeric__hour_sin, numeric__restaurant_frequency, numeric__rating, categorical__city_Delhi, categorical__city_Mumbai, categorical__city_Pune, categorical__payment_mode_cod, categorical__payment_mode_wallet, categorical__cuisine_Pizza, categorical__price_tier_2, categorical__distance_band_short

Lasso's L1 penalty can produce exactly zero coefficients. Ridge's L2 penalty generally shrinks coefficients towards zero.
A zeroed dummy indicates no fitted difference from its baseline.

## Task 5 - Tree ensembles

- Random forest OOB R2: 0.835390
- Random forest validation R2: 0.833821
- XGBoost best iteration (zero-based): 223
- XGBoost validation RMSE: 5.538099

Early stopping was used only for the separate validation-split diagnostic, not within cross-validation.

### Random forest impurity importance

| feature | importance |
| --- | --- |
| numeric__distance_km | 0.691670 |
| numeric__avg_prep_min | 0.129440 |
| numeric__distance_rain | 0.058578 |
| numeric__rider_load | 0.027280 |
| numeric__peak_hour | 0.024472 |

### Random forest permutation importance

| feature | mean_RMSE_increase |
| --- | --- |
| numeric__distance_km | 9.799639 |
| numeric__avg_prep_min | 2.858765 |
| numeric__distance_rain | 1.395796 |
| numeric__peak_hour | 0.691841 |
| numeric__rider_load | 0.662758 |

Impurity importance measures split improvements, while permutation importance measures degradation on validation data; correlated features and split-selection bias can cause disagreement.

## Task 6 - Model selection and experiment tracking

Five-fold shuffled CV uses seed 42. Every configuration's validation RMSE uses the same separate 80/20 split of training data.

Grid search covers KNN and regularisation. RandomizedSearchCV samples 20 XGBoost configurations. The validation-only early-stopping diagnostic has no CV score and is not a selection candidate.

| model | run_id | cv_rmse_mean | cv_rmse_std | val_rmse |
| --- | --- | --- | --- | --- |
| ElasticNet | R035 | 5.420132 | 0.168586 | 5.422920 |
| KNN | R007 | 7.459879 | 0.248027 | 7.276373 |
| Lasso | R028 | 5.415569 | 0.168167 | 5.416014 |
| Linear regression | R002 | 5.420625 | 0.168476 | 5.425833 |
| Random forest | R042 | 5.890359 | 0.154098 | 5.832649 |
| Ridge | R022 | 5.420592 | 0.168516 | 5.425223 |
| XGBoost | R062 | 5.504292 | 0.178012 | 5.487766 |

- Selected model: Lasso
- Selected run: R028
- Experiment log rows: 64
- Data version SHA256: 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411
- Selected CV RMSE: 5.415569
- Selected validation RMSE: 5.416014

The selected configuration is refitted on the full training set before accessing the final test set.

### Final test metrics

| RMSE_minutes | MAE_minutes | R2 | improvement_percent |
| --- | --- | --- | --- |
| 5.577920 | 4.144024 | 0.856974 | 62.182631 |

## Task 7 - Residual and segment analysis

- Residual mean: 0.006829
- Residual standard deviation: 5.579082

### By city

| segment | orders | rmse_minutes | residual_sd |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.284542 | 5.289638 |
| Delhi | 450 | 5.479023 | 5.482887 |
| Hyderabad | 426 | 5.424735 | 5.430746 |
| Mumbai | 525 | 5.426297 | 5.428019 |
| Pune | 473 | 6.246070 | 6.246196 |

### By distance band

Short: at most 3 km. Medium: above 3 and at most 6 km. Long: above 6 km. Missing distances are reported separately.

| segment | orders | rmse_minutes | residual_sd |
| --- | --- | --- | --- |
| distance missing | 91 | 14.169708 | 14.158833 |
| long | 485 | 5.923644 | 5.929406 |
| medium | 866 | 4.945475 | 4.947770 |
| short | 950 | 4.347158 | 4.349318 |

Residual spread increases monotonically with distance: True.

Longer deliveries should be presented with wider uncertainty ranges.

The mean absolute prediction error is 4.14 minutes.
The least reliable evaluated distance segment by RMSE is distance missing.
The model is evaluated on synthetic data and actual operational availability of input features would need validation.

## Task 8 - Saved artefact

- Model path: models/eta_pipeline.joblib
- Size in bytes: 3377
- SHA256: 5151beee971b5fc0694bbbc644ec7f9d37ef3916359404b73f85adb59f3f2f94
- First pipeline step: build_features
- Five-row reload prediction assertion: PASS

Never load joblib model files from an untrusted source.
