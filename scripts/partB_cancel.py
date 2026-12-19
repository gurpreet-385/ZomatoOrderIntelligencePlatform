import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from xgboost import XGBClassifier

from src.features import (
    build_features,
    make_pipeline,
    make_preprocessor,
)

SEED = 42

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
MODEL_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_PATH = Path("models/cancel_threshold.json")

FALSE_NEGATIVE_COST = 120
FALSE_POSITIVE_COST = 15


def table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in rows:
        values = [
            f"{v:.6f}"
            if isinstance(v, (float, np.floating))
            else str(v)
            for v in row
        ]

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def classification_metrics(y, probabilities, threshold=0.5):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "pr_auc": float(
            average_precision_score(y, probabilities)
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "cost_per_1000": float(
            (
                FALSE_NEGATIVE_COST * fn
                + FALSE_POSITIVE_COST * fp
            ) / len(y) * 1000
        ),
    }


def metrics_row(name, result):

    return [
        name,
        result["tn"],
        result["fp"],
        result["fn"],
        result["tp"],
        result["precision"],
        result["recall"],
        result["f1"],
        result["pr_auc"],
        result["roc_auc"],
        result["cost_per_1000"],
    ]


def build_leaky_features(df, freq_counts):

    result = build_features(df, freq_counts)

    result["refund_issued"] = df["refund_issued"]
    result["delivery_time_min"] = df["delivery_time_min"]

    return result


def transformed_features(pipeline, frame):

    engineered = pipeline.named_steps["features"].transform(
        frame
    )

    transformed = pipeline.named_steps["preprocess"].transform(
        engineered
    )

    return np.asarray(transformed)


def main():

    np.random.seed(SEED)

    Path("reports").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)

    train = pd.read_csv(
        TRAIN_PATH,
        keep_default_na=False,
        na_values=[""],
    )

    y_train = train["cancelled"].astype(int).to_numpy()

    assert set(np.unique(y_train)) == {0, 1}

    freq_counts = (
        train["restaurant_id"].value_counts().to_dict()
    )

    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())

    imbalance_ratio = negatives / positives

    print("PART B - CANCELLATION RISK", flush=True)
    print("=" * 60)
    print("Training rows:", len(train))
    print("Training negatives:", negatives)
    print("Training positives:", positives)
    print("Negative / positive ratio:", imbalance_ratio)

    lines = [
        "# Part B - Cancellation Risk Classification",
        "",
        "Positive class: cancelled = 1.",
        "",
        "Random seed: 42.",
        "",
        "PR-AUC is reported using average precision.",
        "",
        "Training data SHA256: "
        + hashlib.sha256(TRAIN_PATH.read_bytes()).hexdigest(),
        "",
    ]

    # Task 12: training-only model comparison.

    candidates = {
        "Logistic regression": make_pipeline(
            LogisticRegression(
                max_iter=1000,
                random_state=SEED,
            ),
            freq_counts,
            True,
        ),

        "Balanced logistic regression": make_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            ),
            freq_counts,
            True,
        ),

        "SMOTE logistic regression": ImbalancedPipeline([
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", make_preprocessor(True)),
            ("smote", SMOTE(random_state=SEED)),
            (
                "model",
                LogisticRegression(
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]),

        "Balanced random forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=2,
            ),
            freq_counts,
            False,
        ),

        "Weighted XGBoost": make_pipeline(
            XGBClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.05,
                scale_pos_weight=imbalance_ratio,
                eval_metric="logloss",
                tree_method="hist",
                random_state=SEED,
                n_jobs=2,
            ),
            freq_counts,
            False,
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    splits = list(cv.split(train, y_train))

    comparison = []
    oof_predictions = {}

    print("\nTRAINING-ONLY CROSS-VALIDATION")

    for name, candidate in candidates.items():

        scores = []
        oof = np.full(len(train), np.nan)

        print("\nModel:", name, flush=True)

        for fold, (fit_idx, val_idx) in enumerate(splits, 1):

            pipeline = clone(candidate)

            pipeline.fit(
                train.iloc[fit_idx],
                y_train[fit_idx],
            )

            probabilities = pipeline.predict_proba(
                train.iloc[val_idx]
            )[:, 1]

            oof[val_idx] = probabilities

            metrics = classification_metrics(
                y_train[val_idx],
                probabilities,
            )

            scores.append(metrics)

            print(
                f"Fold {fold}: "
                f"PR-AUC={metrics['pr_auc']:.6f}",
                flush=True,
            )

        assert np.isfinite(oof).all()

        oof_predictions[name] = oof

        result = {
            "model": name,
            "precision": np.mean(
                [s["precision"] for s in scores]
            ),
            "recall": np.mean(
                [s["recall"] for s in scores]
            ),
            "f1": np.mean(
                [s["f1"] for s in scores]
            ),
            "pr_auc": np.mean(
                [s["pr_auc"] for s in scores]
            ),
            "pr_auc_std": np.std(
                [s["pr_auc"] for s in scores]
            ),
            "roc_auc": np.mean(
                [s["roc_auc"] for s in scores]
            ),
        }

        comparison.append(result)

        print(
            "Mean PR-AUC:",
            result["pr_auc"],
            flush=True,
        )

    comparison.sort(
        key=lambda row: row["pr_auc"],
        reverse=True,
    )

    selected_name = comparison[0]["model"]

    gap = (
        comparison[0]["pr_auc"]
        - comparison[1]["pr_auc"]
    )

    near_tie = gap < comparison[0]["pr_auc_std"]

    print("\nSELECTED MODEL:", selected_name)
    print("Selected CV PR-AUC:", comparison[0]["pr_auc"])
    print("Near tie:", near_tie)

    # Task 14: threshold selection using OOF data only.

    sweep = []

    for threshold in np.arange(5, 96) / 100:

        result = classification_metrics(
            y_train,
            oof_predictions[selected_name],
            threshold,
        )

        sweep.append({
            "threshold": float(threshold),
            "cost_per_1000": result["cost_per_1000"],
            "fp": result["fp"],
            "fn": result["fn"],
        })

    assert len(sweep) == 91

    optimum = min(
        sweep,
        key=lambda row: (
            row["cost_per_1000"],
            row["threshold"],
        ),
    )

    threshold = optimum["threshold"]

    print("\nOPTIMAL OOF THRESHOLD:", threshold)
    print("OOF cost per 1000:", optimum["cost_per_1000"])

    selected = clone(candidates[selected_name])

    selected.fit(train, y_train)

    # Selection and threshold are fixed before accessing test.

    test = pd.read_csv(
        TEST_PATH,
        keep_default_na=False,
        na_values=[""],
    )

    y_test = test["cancelled"].astype(int).to_numpy()

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    )

    probabilities = selected.predict_proba(test)[:, 1]

    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    print("\nHELD-OUT TEST EVALUATION")

    # Task 9.

    test_positive = int((y_test == 1).sum())
    test_negative = int((y_test == 0).sum())

    dummy_accuracy = test_negative / len(test)
    no_skill_pr_auc = test_positive / len(test)

    lines.extend([
        "## Task 9 - Class imbalance",
        "",
        table(
            ["Dataset", "Negatives", "Positives", "Positive rate"],
            [
                [
                    "Training",
                    negatives,
                    positives,
                    positives / len(train),
                ],
                [
                    "Test",
                    test_negative,
                    test_positive,
                    no_skill_pr_auc,
                ],
            ],
        ),
        "",
        f"Never-cancel baseline accuracy: {dummy_accuracy:.6f}.",
        "",
        f"No-skill PR-AUC: {no_skill_pr_auc:.6f}.",
        "",
        "Accuracy is misleading because the majority class dominates.",
        "ROC-AUC may remain favourable while positive-class precision is poor.",
        "PR-AUC focuses on detection of the minority cancellation class.",
        "",
    ])

    # Task 10: deliberately leaky diagnostic only.

    leaky_preprocessor = make_preprocessor(True)

    leaky_preprocessor.transformers.append((
        "leakage",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        ["refund_issued", "delivery_time_min"],
    ))

    leaky_pipeline = Pipeline([
        (
            "features",
            FunctionTransformer(
                build_leaky_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocess", leaky_preprocessor),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                random_state=SEED,
            ),
        ),
    ])

    leaky_pipeline.fit(train, y_train)

    leaky_probabilities = leaky_pipeline.predict_proba(
        test
    )[:, 1]

    leaky_auc = roc_auc_score(
        y_test, leaky_probabilities
    )

    print("Leaky diagnostic ROC-AUC:", leaky_auc)

    del leaky_pipeline

    lines.extend([
        "## Task 10 - Leakage demonstration",
        "",
        f"Deliberately leaky logistic test ROC-AUC: {leaky_auc:.6f}.",
        "",
        "The diagnostic model is not eligible for selection or deployment.",
        "",
        table(
            ["Feature", "Decision", "Reason"],
            [
                ["refund_issued", "Excluded", "Post-order information"],
                ["delivery_time_min", "Excluded", "Actual delivery outcome"],
                ["prep_time_min", "Excluded", "Actual preparation duration"],
                ["avg_prep_min", "Included", "Restaurant-level estimate"],
                ["rider_load", "Included", "Assumed available at prediction"],
                ["cancelled", "Target only", "Outcome being predicted"],
                ["restaurant_frequency", "Included", "Training-only counts"],
                ["order_id", "Excluded", "Identifier"],
                ["customer_id", "Excluded", "Identifier"],
                ["is_value_outlier", "Excluded", "Not a model feature"],
            ],
        ),
        "",
    ])

    # Task 11: logistic evaluation.

    logistic = clone(candidates["Logistic regression"])
    logistic.fit(train, y_train)

    logistic_probs = logistic.predict_proba(test)[:, 1]

    logistic_result = classification_metrics(
        y_test,
        logistic_probs,
    )

    balanced = clone(
        candidates["Balanced logistic regression"]
    )

    balanced.fit(train, y_train)

    balanced_probs = balanced.predict_proba(test)[:, 1]

    balanced_result = classification_metrics(
        y_test,
        balanced_probs,
    )

    tp = logistic_result["tp"]
    fp = logistic_result["fp"]
    fn = logistic_result["fn"]

    manual_precision = tp / (tp + fp) if tp + fp else 0.0
    manual_recall = tp / (tp + fn) if tp + fn else 0.0

    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if manual_precision + manual_recall
        else 0.0
    )

    np.testing.assert_allclose(
        [manual_precision, manual_recall, manual_f1],
        [
            logistic_result["precision"],
            logistic_result["recall"],
            logistic_result["f1"],
        ],
        atol=1e-12,
        rtol=0,
    )

    print("Manual logistic metric assertions: PASS")

    metric_headers = [
        "Model or threshold",
        "TN",
        "FP",
        "FN",
        "TP",
        "Precision",
        "Recall",
        "F1",
        "PR-AUC",
        "ROC-AUC",
        "Cost INR per 1000",
    ]

    lines.extend([
        "## Task 11 - Logistic regression",
        "",
        table(
            metric_headers,
            [
                metrics_row("Default logistic", logistic_result),
                metrics_row("Balanced logistic", balanced_result),
            ],
        ),
        "",
        "Manual precision, recall and F1 verification: PASS.",
        "",
        "### Five example test predictions",
        "",
        table(
            ["Order ID", "Actual class", "Probability", "Predicted class"],
            [
                [
                    int(test.iloc[i]["order_id"]),
                    int(y_test[i]),
                    float(logistic_probs[i]),
                    int(logistic_probs[i] >= 0.5),
                ]
                for i in range(5)
            ],
        ),
        "",
    ])

    # Task 12: report the completed training CV comparison.

    lines.extend([
        "## Task 12 - Five-fold model comparison",
        "",
        "Stratified five-fold cross-validation, seed 42.",
        "",
        "Imputation, scaling and encoding are fitted inside each fold.",
        "SMOTE is applied inside the training pipeline only.",
        "",
        table(
            [
                "Model",
                "Precision",
                "Recall",
                "F1",
                "Mean PR-AUC",
                "PR-AUC SD",
                "ROC-AUC",
            ],
            [
                [
                    r["model"],
                    r["precision"],
                    r["recall"],
                    r["f1"],
                    r["pr_auc"],
                    r["pr_auc_std"],
                    r["roc_auc"],
                ]
                for r in comparison
            ],
        ),
        "",
        f"Selected model: {selected_name}.",
        "",
        f"Difference between top two mean PR-AUC scores: {gap:.6f}.",
        "",
        f"Near tie relative to selected model fold SD: {near_tie}.",
        "",
        "Selection was based on training CV PR-AUC, not test scores.",
        "",
    ])

    # Task 13: unconstrained and pruned decision trees.

    tree_rows = []
    tree_gaps = []
    pruned = None

    for name, depth in [
        ("Unconstrained tree", None),
        ("Pruned tree", 4),
    ]:

        tree = make_pipeline(
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=depth,
                random_state=SEED,
            ),
            freq_counts,
            False,
        )

        tree.fit(train, y_train)

        train_ap = average_precision_score(
            y_train,
            tree.predict_proba(train)[:, 1],
        )

        test_ap = average_precision_score(
            y_test,
            tree.predict_proba(test)[:, 1],
        )

        gap_value = train_ap - test_ap

        tree_gaps.append(gap_value)

        estimator = tree.named_steps["model"]

        tree_rows.append([
            name,
            estimator.get_depth(),
            train_ap,
            test_ap,
            gap_value,
        ])

        if depth == 4:
            pruned = tree

    p = positives / len(train)

    manual_gini = 1 - (p ** 2 + (1 - p) ** 2)

    library_gini = (
        pruned.named_steps["model"].tree_.impurity[0]
    )

    np.testing.assert_allclose(
        manual_gini,
        library_gini,
        atol=1e-9,
        rtol=0,
    )

    print("Manual root Gini assertion: PASS")

    tree_names = (
        pruned.named_steps["preprocess"]
        .get_feature_names_out()
        .tolist()
    )

    rules = export_text(
        pruned.named_steps["model"],
        feature_names=tree_names,
        max_depth=4,
    )

    lines.extend([
        "## Task 13 - Decision tree pruning",
        "",
        table(
            ["Tree", "Depth", "Train PR-AUC", "Test PR-AUC", "Gap"],
            tree_rows,
        ),
        "",
        f"Reduction in train-test gap: {tree_gaps[0] - tree_gaps[1]:.6f}.",
        "",
        f"Manual root Gini: {manual_gini:.12f}.",
        f"Library root Gini: {library_gini:.12f}.",
        "",
        "Root Gini equality assertion: PASS.",
        "",
        "### Pruned rules",
        "",
        "```text",
        rules,
        "```",
        "",
    ])

    # Task 14: test the two fixed thresholds.

    default_result = classification_metrics(
        y_test, probabilities, 0.5
    )

    chosen_result = classification_metrics(
        y_test, probabilities, threshold
    )

    print("\nTHRESHOLD COMPARISON")
    print("Default threshold:", default_result)
    print("Chosen threshold:", chosen_result)

    lines.extend([
        "## Task 14 - Cost-based threshold optimisation",
        "",
        "False negative cost: INR 120.",
        "False positive cost: INR 15.",
        "",
        "Cost per 1000 = (120 * FN + 15 * FP) / N * 1000.",
        "",
        "Thresholds from 0.05 to 0.95 in increments of 0.01.",
        "",
        "Threshold selection uses training out-of-fold predictions.",
        "Equal-cost ties select the smaller threshold.",
        "",
        f"Selected threshold: {threshold:.2f}.",
        "",
        f"Minimum OOF cost per 1000: {optimum['cost_per_1000']:.6f}.",
        "",
        table(
            metric_headers,
            [
                metrics_row("Default 0.50", default_result),
                metrics_row(
                    f"Selected {threshold:.2f}",
                    chosen_result,
                ),
            ],
        ),
        "",
        "The complete OOF threshold sweep is saved in cancel_threshold.json.",
        "",
    ])

    # Task 15: XGBoost SHAP explanations.

    print("\nRUNNING SHAP EXPLANATIONS", flush=True)

    if selected_name == "Weighted XGBoost":
        xgb_pipeline = selected
    else:
        xgb_pipeline = clone(candidates["Weighted XGBoost"])
        xgb_pipeline.fit(train, y_train)

    X_test = transformed_features(xgb_pipeline, test)

    xgb_model = xgb_pipeline.named_steps["model"]

    feature_names = (
        xgb_pipeline.named_steps["preprocess"]
        .get_feature_names_out()
    )

    xgb_probs = xgb_pipeline.predict_proba(test)[:, 1]

    raw_margins = xgb_model.predict(
        X_test,
        output_margin=True,
    )

    explainer = shap.TreeExplainer(
        xgb_model,
        model_output="raw",
    )

    shap_values = np.asarray(
        explainer.shap_values(X_test)
    )

    assert shap_values.shape == X_test.shape

    base_value = float(
        np.asarray(explainer.expected_value).reshape(-1)[0]
    )

    global_importance = np.abs(shap_values).mean(axis=0)

    top_five = np.argsort(-global_importance)[:5]

    lines.extend([
        "## Task 15 - SHAP explainability",
        "",
        "Explanations refer to the weighted XGBoost candidate.",
        "It is fitted on training data only.",
        "",
        "SHAP contributions are expressed in raw log-odds margins.",
        "",
        table(
            ["Feature", "Mean absolute SHAP"],
            [
                [
                    feature_names[i],
                    global_importance[i],
                ]
                for i in top_five
            ],
        ),
        "",
    ])

    sorted_indices = np.argsort(
        xgb_probs, kind="stable"
    )

    examples = [
        ("Highest risk", sorted_indices[-1]),
        ("Median risk", sorted_indices[len(sorted_indices) // 2]),
        ("Lowest risk", sorted_indices[0]),
    ]

    for label, i in examples:

        contributions = shap_values[i]

        reconstructed = base_value + contributions.sum()

        np.testing.assert_allclose(
            reconstructed,
            raw_margins[i],
            atol=1e-4,
            rtol=0,
        )

        top_three = np.argsort(
            -np.abs(contributions)
        )[:3]

        dominant = top_three[0]

        direction = (
            "increases"
            if contributions[dominant] > 0
            else "reduces"
        )

        lines.extend([
            f"### {label}",
            "",
            f"Order ID: {int(test.iloc[i]['order_id'])}.",
            f"XGBoost probability: {xgb_probs[i]:.6f}.",
            f"Base value: {base_value:.6f}.",
            f"Raw margin: {raw_margins[i]:.6f}.",
            f"Reconstructed margin: {reconstructed:.6f}.",
            "",
            table(
                ["Feature", "Signed SHAP contribution"],
                [
                    [
                        feature_names[j],
                        contributions[j],
                    ]
                    for j in top_three
                ],
            ),
            "",
            "Raw margin reconstruction assertion: PASS.",
            "",
            f"Operational interpretation: {feature_names[dominant]} "
            f"has the strongest contribution for this order and "
            f"{direction} its model-estimated cancellation risk.",
            "",
            "This explanation is predictive, not causal.",
            "",
        ])

        print(label, "SHAP assertion: PASS")

    # Task 16: save the leakage-safe selected pipeline.

    joblib.dump(
        selected,
        MODEL_PATH,
        compress=3,
    )

    model_size = MODEL_PATH.stat().st_size

    assert model_size < 25_000_000

    loaded = joblib.load(MODEL_PATH)

    assert loaded.steps[0][0] == "features"

    np.testing.assert_allclose(
        selected.predict_proba(test.head(5)),
        loaded.predict_proba(test.head(5)),
        atol=1e-9,
        rtol=0,
    )

    threshold_data = {
        "model": selected_name,
        "threshold": threshold,
        "selection_source": "training_oof",
        "false_negative_cost_inr": FALSE_NEGATIVE_COST,
        "false_positive_cost_inr": FALSE_POSITIVE_COST,
        "oof_cost_per_1000": optimum["cost_per_1000"],
        "test_default_threshold_metrics": default_result,
        "test_selected_threshold_metrics": chosen_result,
        "threshold_sweep": sweep,
    }

    THRESHOLD_PATH.write_text(
        json.dumps(threshold_data, indent=2) + "\n",
        encoding="utf-8",
    )

    model_hash = hashlib.sha256(
        MODEL_PATH.read_bytes()
    ).hexdigest()

    lines.extend([
        "## Task 16 - Saved model",
        "",
        f"Model: {selected_name}.",
        "",
        f"Model size: {model_size} bytes.",
        "",
        f"SHA256: {model_hash}.",
        "",
        "First pipeline step: feature engineering.",
        "",
        "Five-row reload prediction verification: PASS.",
        "",
        "Model size limit verification: PASS.",
        "",
        "Actual operational feature availability requires validation.",
        "",
        "Evaluation uses the supplied synthetic datasets only.",
    ])

    REPORT_PATH.write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )

    print("\nFINAL VERIFICATION")
    print("Selected model:", selected_name)
    print("Selected CV PR-AUC:", comparison[0]["pr_auc"])
    print("Test PR-AUC:", chosen_result["pr_auc"])
    print("Test ROC-AUC:", chosen_result["roc_auc"])
    print("Selected threshold:", threshold)
    print("Test precision:", chosen_result["precision"])
    print("Test recall:", chosen_result["recall"])
    print("Default cost per 1000:", default_result["cost_per_1000"])
    print("Optimised cost per 1000:", chosen_result["cost_per_1000"])
    print("Model size:", model_size)
    print("Model reload verification: PASS")
    print("Report:", REPORT_PATH)
    print("Model:", MODEL_PATH)
    print("Threshold:", THRESHOLD_PATH)
    print("Part B Stage 2 completed successfully.")


if __name__ == "__main__":
    main()
