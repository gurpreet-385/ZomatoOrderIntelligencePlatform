# Model Card: Delivery ETA Regression (Lasso v1)

## Intended Use
Estimate order delivery duration in minutes in real time at checkout on the Zomato platform. Primary intended users include customers tracking orders, dispatch planners, and customer support agents.
- **In-Scope Use Cases**: Expected time-of-arrival estimation at checkout and live tracking, baseline SLA calculation.
- **Out-of-Scope Uses**: Evaluating or penalising delivery partners, driver compensation clawbacks, or measuring kitchen preparation time directly (actual prep duration is excluded from feature set at checkout).

## Training Data
Synthetic order intelligence dataset generated in Part A (`data/train.csv`, 9,568 rows, 80% split with seed 42).
- **Features**: Order attributes (order value, items, payment mode), customer history (monthly orders, average order value, promo share), restaurant performance statistics (historical order frequency, prep time, cancel rate), weather conditions (temperature, rain, traffic density), cyclical hour encodings (sin/cos), and distance-rain interaction.
- **Preprocessing**: Median imputation for numerical features, most frequent imputation for categorical features, standard scaling, and one-hot encoding within a leak-free scikit-learn pipeline.

## Metrics

### Overall Performance

| Metric | Baseline (Dummy) | Lasso v1 |
| --- | --- | --- |
| RMSE (minutes) | 14.7495 | 5.5779 |
| MAE (minutes) | 11.8904 | 4.1440 |
| R² Score | 0.0000 | 0.8570 |

Evaluated on the holdout test set (`data/test.csv`, 2,392 orders). Lasso v1 achieves an RMSE of 5.5779 minutes (62.18% reduction over dummy baseline) and an R² of 0.8570.

### Metrics by Segment

#### By City

| City | Orders | RMSE (minutes) | Residual SD |
| --- | --- | --- | --- |
| Bengaluru | 518 | 5.284542 | 5.289638 |
| Delhi | 450 | 5.479023 | 5.482887 |
| Hyderabad | 426 | 5.424735 | 5.430746 |
| Mumbai | 525 | 5.426297 | 5.428019 |
| Pune | 473 | 6.246070 | 6.246196 |

#### By Distance Band

Short: at most 3 km. Medium: above 3 and at most 6 km. Long: above 6 km. Missing distances are reported separately.

| Distance Band | Orders | RMSE (minutes) | Residual SD |
| --- | --- | --- | --- |
| distance missing | 91 | 14.169708 | 14.158833 |
| long | 485 | 5.923644 | 5.929406 |
| medium | 866 | 4.945475 | 4.947770 |
| short | 950 | 4.347158 | 4.349318 |

Residual spread widens monotonically across short (4.35 min), medium (4.95 min), and long (5.93 min) distance bands, demonstrating increasing variance with travel distance. Imputed missing distance records display the highest uncertainty (14.17 min RMSE).

## Limitations
- **Missing Distance Sensitivity**: Deliveries where GPS coordinates or distance metrics are missing rely on median imputation, resulting in significantly higher prediction uncertainty.
- **Extreme Weather**: Severe weather disruptions and non-linear congestion spikes are constrained by linear model terms.
- **Omission of Live Kitchen Sensors**: Food preparation delays are proxied by historical restaurant averages rather than real-time kitchen readiness status.

## Ethical Considerations
- **Rider Welfare**: Predictions must never be used to penalise delivery partners or enforce unsafe speed targets. Courier performance metrics must not depend on ETA residuals.
- **Geographic Fairness**: Observed RMSE variations across cities (e.g., Pune 6.25 min vs. Bengaluru 5.28 min) reflect urban topography, rain exposure, and traffic density rather than service bias.
- **Transparent Communication**: Deliveries subject to high uncertainty (e.g., long distances or missing location attributes) should communicate broader expected delivery intervals rather than exact point guarantees to manage customer expectations ethically.
