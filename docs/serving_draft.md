Draft for author review

Serve weighted XGBoost at 0.57. It ranks cancellations more accurately (PR-AUC 0.349 versus 0.298) and flags fewer completed orders per true cancellation (precision 21.4% versus 16.2%). The MLP catches slightly more cancellations, with recall of 65.0% versus 63.7%. At the supplied error costs, that gain still leaves the MLP about INR 897 more expensive per 1,000 orders. The verified SHAP breakdowns also let support staff explain which inputs raised a flag.
