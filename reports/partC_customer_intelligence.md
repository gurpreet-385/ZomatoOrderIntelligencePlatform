# Customer intelligence

| K | WCSS | Dunn |
| --- | --- | --- |
| 2 | 3587.04252 | 0.174047724 |
| 3 | 900.642647 | 0.334182493 |
| 4 | 811.790502 | 0.0108421204 |
| 5 | 741.751326 | 0.0137696503 |
| 6 | 702.148664 | 0.0281654021 |
| 7 | 667.213076 | 0.0281654021 |

K=3 captures the elbow before gains flatten and keeps better worst-case separation than further splits.

| Segment | Action | Size | Orders/month | INR | Promo | Night | PC1 | PC2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Night spenders | Extend premium kitchen hours | 338 | 5.076 | 647.2679 | 0.1501 | 0.4016 | 1.43395987 | 2.23046275 |
| Occasional small baskets | Offer small meal bundles | 842 | 3.063 | 280.6185 | 0.1008 | 0.0545 | -1.51057806 | 0.0398072255 |
| Frequent deal seekers | Trial a weekly coupon cap | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | 1.26972305 | -1.27002273 |

| Component | Variance |
| --- | --- |
| 1 | 0.534105293 |
| 2 | 0.404573496 |
| 3 | 0.0336991432 |
| 4 | 0.0276220676 |

95% needs 3 components. PCA preserves linear variance. Two axes can hide within-group differences in promotion use.

| Method | Flags | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z | 120 | 120 | 1 | 1 | 1 |
| IQR | 156 | 120 | 0.769230769 | 1 | 0.869565217 |
| Isolation forest .01 | 120 | 117 | 0.975 | 0.975 | 0.975 |

| Contamination | Flags | TP | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 60 | 60 | 1 | 0.5 | 0.666666667 |
| 0.01 | 120 | 117 | 0.975 | 0.975 | 0.975 |
| 0.02 | 240 | 120 | 0.5 | 1 | 0.666666667 |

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
| 3 | 1 | 4 |
| 3 | 11 | 4 |
| 3 | 12 | 4 |
| 3 | 13 | 4 |
| 3 | 14 | 4 |
