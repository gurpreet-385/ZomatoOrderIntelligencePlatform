# Model Card: Order Cancellation Risk Classifier (Weighted XGBoost v1)

## Intended Use
Score the real-time probability of customer order cancellation at checkout to trigger proactive customer retention workflows.
- **In-Scope Use Cases**: Automated proactive order confirmation prompts (intermediate risk band) and prioritized escalation to human customer support agents (highest risk band).
- **Out-of-Scope Uses**: Automatic cancellation of customer orders, discriminatory pricing, delivery throttling, or deprioritisation of kitchen preparation.

## Training Data
Synthetic order intelligence dataset generated in Part A (`data/train.csv`, 9,568 rows, 80% split with seed 42).
- **Features**: Basket value, customer promo history, monthly orders, restaurant cancellation rates, weather, traffic density, and delivery distance.
- **Class Balance**: 626 positive cancellations out of 9,568 orders (~6.54% base rate). Class imbalance addressed via `scale_pos_weight` hyperparameter tuning within XGBoost.

## Metrics

### Overall Performance

| Metric | Baseline (Dummy) | Weighted XGBoost |
| --- | --- | --- |
| PR-AUC | 0.0656 | 0.3488 |
| ROC-AUC | 0.5000 | 0.8037 |
| Cost / 1,000 Orders (INR) | 7,725.75 | 5,160.95 |

Evaluated on the holdout test set (`data/test.csv`, 2,392 orders) at operational threshold $t = 0.57$. The model achieves PR-AUC of 0.3488 (over 5x the no-skill baseline) and reduces misclassification/intervention costs from INR 7,725.75 to INR 5,160.95 per 1,000 orders.

### Metrics by Segment

#### By City

| City | Orders | Positives | Selection | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.193050 | 0.636364 | 0.162887 | 0.210000 |
| Delhi | 450 | 25 | 0.177778 | 0.640000 | 0.150588 | 0.200000 |
| Hyderabad | 426 | 29 | 0.183099 | 0.655172 | 0.148615 | 0.243590 |
| Mumbai | 525 | 29 | 0.226667 | 0.689655 | 0.199597 | 0.168067 |
| Pune | 473 | 41 | 0.190275 | 0.585366 | 0.152778 | 0.266667 |

- **Demographic Parity Gap**: 0.0489 (selection rate spans 17.78% in Delhi to 22.67% in Mumbai).
- **Equal Opportunity Gap**: 0.1043 (TPR spans 58.54% in Pune to 68.97% in Mumbai).
- **Selection Ratio**: 0.7843 (min rate 0.1778 / max rate 0.2267). Because this value falls below 0.80, it triggers an ethical fairness flag under the four-fifths rule.

## Limitations
- **Small Positive Sample Size**: Low cancellation counts per city (25 to 41 cases in the test set) mean that a single false negative can swing observed TPR by up to 4 percentage points.
- **Probability Distortion from Class Weighting**: Optimization with `scale_pos_weight` shifts the distribution of predicted probabilities upward. Scores serve as robust relative risk ranks rather than strictly calibrated Bayesian posterior probabilities.
- **Unmodelled Operational Shocks**: Flash floods, regional app downtime, or external payment processor outages cannot be inferred from order-level static features alone.

## Ethical Considerations
- **Fairness & Contact Burden**: Due to variations in regional order dynamics, Mumbai customers experience a higher selection rate (22.7%) than Delhi customers (17.8%). Operations must monitor outreach fatigue across cities to prevent disproportionate contact burden.
- **Non-punitive Action Guarantee**: Predicted cancellation risk must never be used to cancel an order automatically or degrade customer priority. All decisions must be strictly retention-oriented.
- **Human Oversight Escalation**: Only highest-risk orders ($\ge 0.69$) trigger human support intervention, where trained staff review order context before reaching out. Intermediate risk orders ($0.57 \le p < 0.69$) receive unobtrusive confirmation messages.
