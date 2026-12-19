# Customer intelligence

| K | WCSS | Dunn |
| --- | --- | --- |
| 2 | 3587.0425190188816 | 0.17404772442085426 |
| 3 | 900.6426465781278 | 0.33418249306122866 |
| 4 | 811.7905020877683 | 0.010842120421730527 |
| 5 | 741.7513260590501 | 0.013769650270552554 |
| 6 | 702.148664420634 | 0.0281654021253387 |
| 7 | 667.213075687313 | 0.0281654021253387 |

K=3 captures the elbow before gains flatten and keeps better worst-case separation than further splits.

| Segment | Action | Size | Orders/month | INR | Promo | Night | PC1 | PC2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Night spenders | Extend premium kitchen hours | 338 | 5.076 | 647.2679 | 0.1501 | 0.4016 | 1.4339598661510828 | 2.2304627507346106 |
| Occasional small baskets | Offer small meal bundles | 842 | 3.063 | 280.6185 | 0.1008 | 0.0545 | -1.510578060600943 | 0.039807225487977056 |
| Frequent deal seekers | Trial a weekly coupon cap | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | 1.2697230520434315 | -1.2700227316277013 |

| Component | Variance |
| --- | --- |
| 1 | 0.534105293221832 |
| 2 | 0.4045734959036641 |
| 3 | 0.0336991432253978 |
| 4 | 0.02762206764910606 |

95% needs 3 components. PCA preserves linear variance. Two axes can hide within-group differences in promotion use.

| Method | Flags | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z | 120 | 120 | 1.0 | 1.0 | 1.0 |
| IQR | 156 | 120 | 0.7692307692307693 | 1.0 | 0.8695652173913043 |
| Isolation forest .01 | 120 | 117 | 0.975 | 0.975 | 0.975 |

| Contamination | Flags | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1.0 | 0.5 | 0.6666666666666666 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.5 | 1.0 | 0.6666666666666666 |

Use Z for review on this panel given its F1 and simple cutoff. Part A training basket skew is 10.5778. Despite strong skew the injected values stand apart. More extremes could inflate the mean and standard deviation enough to mask anomalies.

Sparsity 0.917942. Item RMSE 1.005450 beats global 1.175105. Even with few observations per user, shared item preferences across 3000 users give useful signals. Weight up to ten positive cosine neighbours by similarity after user centring, breaking ties by smaller ID. Fall back to user then global mean. Lists use all ratings.

| User | Restaurant | Prediction |
| --- | --- | --- |
| 1 | 71 | 2.469076 |
| 1 | 58 | 2.343936 |
| 1 | 56 | 2.288605 |
| 1 | 46 | 2.282392 |
| 1 | 6 | 2.278685 |
| 2 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 2 | 10 | 4.698831 |
| 2 | 8 | 4.680101 |
| 2 | 59 | 4.644614 |
| 3 | 1 | 4.0 |
| 3 | 11 | 4.0 |
| 3 | 12 | 4.0 |
| 3 | 13 | 4.0 |
| 3 | 14 | 4.0 |
