# Serving and responsible AI

FastAPI loads both pipelines at startup. See docs/verification_log.md for parity, release gates and latency.

## Test against training

| Input | Bins | KS | p | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| items | 6 | 0.008047658862876284 | 0.9996196957539176 | 0.000743791914791719 | no drift |
| order_value_inr | 10 | 0.013273411371237387 | 0.8861135851211139 | 0.0016764768022166237 | no drift |
| distance_km | 10 | 0.014176842691299318 | 0.847073375807622 | 0.0030851763832063805 | no drift |
| prep_time_min (not a model feature) | 10 | 0.014360506265292283 | 0.832381302490443 | 0.0029712681535189437 | no drift |
| rider_load | 5 | 0.0047686569240801835 | 0.999999999992189 | 0.0008990021621271846 | no drift |
| promo_used | 1 | 0.008047658862876172 | 0.9996196957539176 | 0.0 | no drift |
| weather | 4 | - | - | 0.0006816978559502705 | no drift |

## Shifted test against training

| Input | Bins | KS | p | PSI | Status |
| --- | --- | --- | --- | --- | --- |
| items | 6 | 0.008047658862876284 | 0.9996196957539176 | 0.000743791914791719 | no drift |
| order_value_inr | 10 | 0.013273411371237387 | 0.8861135851211139 | 0.0016764768022166237 | no drift |
| distance_km | 10 | 0.6178446143052324 | 3.41e-321 | 4.894525197166615 | significant drift |
| prep_time_min (not a model feature) | 10 | 0.014360506265292283 | 0.832381302490443 | 0.0029712681535189437 | no drift |
| rider_load | 5 | 0.0047686569240801835 | 0.999999999992189 | 0.0008990021621271846 | no drift |
| promo_used | 1 | 0.008047658862876172 | 0.9996196957539176 | 0.0 | no drift |
| weather | 4 | - | - | 0.23281919237947182 | significant drift |

Weather includes missing as a fourth category. Outer bins extend to infinity. Investigate significant drift and rule out collection errors first. Retrain after two consecutive significant windows with worsening labelled performance and require all gates again.

## Cancellation fairness

| City | Orders | Positives | Selection | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.19305019305019305 | 0.6363636363636364 | 0.16288659793814433 | 0.21 |
| Delhi | 450 | 25 | 0.17777777777777778 | 0.64 | 0.15058823529411763 | 0.2 |
| Hyderabad | 426 | 29 | 0.18309859154929578 | 0.6551724137931034 | 0.1486146095717884 | 0.24358974358974358 |
| Mumbai | 525 | 29 | 0.22666666666666666 | 0.6896551724137931 | 0.19959677419354838 | 0.16806722689075632 |
| Pune | 473 | 41 | 0.19027484143763213 | 0.5853658536585366 | 0.1527777777777778 | 0.26666666666666666 |

Parity gap 0.04888888888888887, opportunity gap 0.1042893187552566, selection ratio 0.7843137254901962, below 0.80 flag True. Few positives per city make recall sensitive to individual cases. Audit missed cases by city before adjusting thresholds, since higher recall can increase unnecessary calls.

## Oversight

| Score | Action | Orders/1000 | INR/1000 |
| --- | --- | --- | --- |
| <0.57 | No action | 804.7658862876254 | 2859.5317725752507 |
| 0.57 to below 0.61 | Confirmation message | 26.755852842809364 | 351.1705685618729 |
| >=0.61 | Human support call | 168.47826086956522 | 1950.2508361204013 |

The lower cutoff minimises training OOF cost. The next tier uses the lowest-cost stricter sweep point. Costs apply INR 120 per miss and INR 15 per false alarm to both contact channels. Channel-specific savings are unknown. Staff verify before any intervention.

## Privacy

| File | Field | Classification |
| --- | --- | --- |
| orders | order_id | direct identifier |
| orders | customer_id | direct identifier |
| orders | restaurant_id | direct identifier |
| orders | order_ts | quasi-identifier |
| orders | city | quasi-identifier |
| orders | items | quasi-identifier |
| orders | order_value_inr | quasi-identifier |
| orders | distance_km | quasi-identifier |
| orders | prep_time_min | non-identifying |
| orders | rider_load | non-identifying |
| orders | weather | non-identifying |
| orders | payment_mode | non-identifying |
| orders | promo_used | non-identifying |
| orders | delivery_time_min | non-identifying |
| orders | cancelled | non-identifying |
| orders | refund_issued | non-identifying |
| restaurants | restaurant_id | direct identifier |
| restaurants | cuisine | non-identifying |
| restaurants | rating | non-identifying |
| restaurants | avg_prep_min | non-identifying |
| restaurants | price_tier | non-identifying |
| customers | customer_id | direct identifier |
| customers | city | quasi-identifier |
| customers | monthly_orders | quasi-identifier |
| customers | avg_order_value_inr | quasi-identifier |
| customers | promo_share | quasi-identifier |
| customers | late_night_share | quasi-identifier |
| tickets | ticket_id | direct identifier |
| tickets | text | quasi-identifier |
| tickets | category | non-identifying |
| interactions | user_id | direct identifier |
| interactions | restaurant_id | direct identifier |
| interactions | rating | non-identifying |
| anomaly_truth | order_id | direct identifier |
| help_center | doc_id | non-identifying |
| help_center | text | non-identifying |
| golden_set | question | non-identifying |
| golden_set | expected_doc_id | non-identifying |

Entity keys permit direct record lookup. Combinations of time, place and behaviour can permit linkage. Pseudonymisation replaces identifiers with codes that can be linked back using separate information. Anonymisation removes reasonably feasible routes to identification. Omit identifiers entirely because aggregate monitoring needs no customer linkage.
