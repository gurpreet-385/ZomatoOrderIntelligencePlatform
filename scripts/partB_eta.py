"""Part B Stage 1: ETA regression and model selection."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (
    build_features,
    make_pipeline,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)


SEED = 42
TARGET = "delivery_time_min"

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")
LOG_PATH = Path("experiments/experiment_log.csv")
MODEL_PATH = Path("models/eta_pipeline.joblib")

SCORING = "neg_root_mean_squared_error"

LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]


def markdown_table(frame):
    def format_value(value):
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return "N/A"
            if 0 < abs(value) < 1e-4:
                return f"{value:.6e}"
            return f"{value:.6f}"
        return str(value).replace("|", "/")

    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "| " + " | ".join(["---"] * len(frame.columns)) + " |",
    ]

    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(map(format_value, row)) + " |"
        )

    return "\n".join(lines)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def feature_names(pipeline):
    return pipeline.named_steps[
        "preprocess"
    ].get_feature_names_out()


def leakage_register():
    return pd.DataFrame([
        ["order_id", "Excluded", "Identifier only"],
        ["customer_id", "Excluded", "Raw customer identifier"],
        ["restaurant_id", "Derived only", "Frequency encoding and restaurant attributes"],
        ["order_ts", "Derived only", "Hour, peak hour and cyclical encoding"],
        ["delivery_time_min", "Excluded", "Regression target"],
        ["cancelled", "Excluded", "Future order outcome"],
        ["refund_issued", "Excluded", "Post-outcome information"],
        ["prep_time_min", "Excluded", "Actual preparation time is not known at order placement"],
        ["rider_load", "Included", "Assumed current workload is available at prediction time"],
        ["is_value_outlier", "Excluded", "Derived audit flag; not required for serving"],
    ], columns=["column", "decision", "reason"])


def main():
    np.random.seed(SEED)

    for path in (REPORT_PATH, LOG_PATH, MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(TRAIN_PATH)

    assert len(train) == 9568
    assert train[TARGET].notna().all()

    data_version = file_hash(TRAIN_PATH)

    freq_counts = (
        train["restaurant_id"].value_counts().to_dict()
    )

    y = train[TARGET]

    # One fixed ETA validation split for every validation fit.
    fit_data, val_data = train_test_split(
        train,
        test_size=0.20,
        random_state=SEED,
    )

    y_fit = fit_data[TARGET]
    y_val = val_data[TARGET]

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    records = []
    configurations = {}

    print("PART B STAGE 1 - ETA REGRESSION", flush=True)
    print("Training rows:", len(train), flush=True)
    print("Validation fit rows:", len(fit_data), flush=True)
    print("Validation rows:", len(val_data), flush=True)
    print("Training SHA256:", data_version, flush=True)

    def register(name, base, params, cv_mean, cv_std, notes=""):
        """Fit a configuration on the fixed 80 percent split."""

        pipeline = clone(base).set_params(**params)

        pipeline.fit(fit_data, y_fit)

        prediction = pipeline.predict(val_data)

        val_rmse = root_mean_squared_error(
            y_val,
            prediction,
        )

        run_id = f"R{len(records) + 1:03d}"

        record = {
            "run_id": run_id,
            "model": name,
            "data_version": data_version,
            "params_json": json.dumps(
                pipeline.named_steps["model"].get_params(),
                default=str,
                sort_keys=True,
            ),
            "cv_rmse_mean": float(cv_mean),
            "cv_rmse_std": float(cv_std),
            "val_rmse": float(val_rmse),
            "test_rmse": np.nan,
            "test_mae": np.nan,
            "test_r2": np.nan,
            "notes": notes,
        }

        records.append(record)

        configurations[run_id] = clone(pipeline)

        print(
            f"{run_id} {name}: "
            f"CV RMSE={cv_mean:.6f}, "
            f"validation RMSE={val_rmse:.6f}",
            flush=True,
        )

        return pipeline

    def fixed_run(name, estimator, linear_family=True):
        """Evaluate a fixed model by five-fold CV."""

        base = make_pipeline(
            estimator,
            freq_counts,
            linear_family,
        )

        scores = -cross_val_score(
            base,
            train,
            y,
            cv=cv,
            scoring=SCORING,
            error_score="raise",
            n_jobs=1,
        )

        return register(
            name,
            base,
            {},
            scores.mean(),
            scores.std(),
            "Five-fold CV and fixed validation split",
        )

    def search_runs(name, estimator, parameters,
                    linear_family=True, random_search=False):

        """Run a search and log every candidate configuration."""

        base = make_pipeline(
            estimator,
            freq_counts,
            linear_family,
        )

        common = dict(
            estimator=base,
            cv=cv,
            scoring=SCORING,
            refit=False,
            n_jobs=1,
            error_score="raise",
        )

        if random_search:
            search = RandomizedSearchCV(
                param_distributions=parameters,
                n_iter=20,
                random_state=SEED,
                **common,
            )
        else:
            search = GridSearchCV(
                param_grid=parameters,
                **common,
            )

        print(f"\nRunning search: {name}", flush=True)

        search.fit(train, y)

        results = search.cv_results_

        for params, mean, std in zip(
            results["params"],
            results["mean_test_score"],
            results["std_test_score"],
        ):
            register(
                name,
                base,
                params,
                -mean,
                std,
                "RandomizedSearchCV"
                if random_search
                else "GridSearchCV",
            )

    # Task 1: baseline.
    fixed_run(
        "Mean baseline",
        DummyRegressor(strategy="mean"),
    )

    baseline_mean = float(y.mean())

    # Tasks 2-3: linear regression and KNN.
    fixed_run(
        "Linear regression",
        LinearRegression(),
    )

    linear_full = make_pipeline(
        LinearRegression(),
        freq_counts,
        True,
    )

    linear_full.fit(train, y)

    X_linear = linear_full[:-1].transform(train)

    if hasattr(X_linear, "toarray"):
        X_linear = X_linear.toarray()

    design = np.column_stack([
        np.ones(len(X_linear)),
        X_linear,
    ])

    rank = int(np.linalg.matrix_rank(design))
    expected_rank = X_linear.shape[1] + 1

    print("Linear design rank:", rank)
    print("Expected rank:", expected_rank)

    assert rank == expected_rank

    names = feature_names(linear_full)

    coefficients = linear_full.named_steps["model"].coef_

    encoder = (
        linear_full.named_steps["preprocess"]
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    baselines = {
        column: categories[0]
        for column, categories in zip(
            CATEGORICAL_FEATURES,
            encoder.categories_,
        )
    }

    coefficient_rows = []

    for i in np.argsort(np.abs(coefficients))[-3:][::-1]:
        name = str(names[i])
        coefficient = float(coefficients[i])

        if name.startswith("numeric__"):
            meaning = (
                "Change in predicted minutes per one training "
                "standard deviation increase, other features fixed."
            )
        else:
            encoded_name = name.split("__", 1)[-1]

            column = next(
                (
                    c for c in CATEGORICAL_FEATURES
                    if encoded_name.startswith(c + "_")
                ),
                None,
            )

            meaning = (
                f"Predicted minute difference relative to "
                f"baseline category {baselines[column]}."
                if column else
                "Difference from the omitted category."
            )

        coefficient_rows.append({
            "feature": name,
            "coefficient_minutes": coefficient,
            "interpretation": meaning,
        })

    coefficients_table = pd.DataFrame(coefficient_rows)

    search_runs(
        "KNN",
        KNeighborsRegressor(),
        {"model__n_neighbors": list(range(3, 32, 2))},
    )

    # Task 4: regularisation strength search.
    alphas = np.logspace(-4, 3, 8).tolist()

    search_runs(
        "Ridge",
        Ridge(),
        {"model__alpha": alphas},
    )

    search_runs(
        "Lasso",
        Lasso(max_iter=20000, random_state=SEED),
        {"model__alpha": alphas},
    )

    search_runs(
        "ElasticNet",
        ElasticNet(
            l1_ratio=0.5,
            max_iter=20000,
            random_state=SEED,
        ),
        {"model__alpha": alphas},
    )

    best_lasso = min(
        (r for r in records if r["model"] == "Lasso"),
        key=lambda r: r["cv_rmse_mean"],
    )

    lasso_full = clone(
        configurations[best_lasso["run_id"]]
    )

    lasso_full.fit(train, y)

    lasso_names = feature_names(lasso_full)

    zero_features = lasso_names[
        lasso_full.named_steps["model"].coef_ == 0
    ].tolist()

    # Task 5: bounded random forest, with OOB scoring.
    rf_valid = fixed_run(
        "Random forest",
        RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=10,
            bootstrap=True,
            oob_score=True,
            random_state=SEED,
            n_jobs=2,
        ),
        linear_family=False,
    )

    rf_model = rf_valid.named_steps["model"]

    rf_oob_r2 = float(rf_model.oob_score_)

    rf_val_r2 = r2_score(
        y_val,
        rf_valid.predict(val_data),
    )

    rf_names = feature_names(rf_valid)

    impurity = pd.DataFrame({
        "feature": rf_names,
        "importance": rf_model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False,
    ).head(5)

    X_val_rf = rf_valid[:-1].transform(val_data)

    permutation = permutation_importance(
        rf_model,
        X_val_rf,
        y_val,
        scoring=SCORING,
        n_repeats=5,
        random_state=SEED,
        n_jobs=1,
    )

    permutation_table = pd.DataFrame({
        "feature": rf_names,
        "mean_RMSE_increase": permutation.importances_mean,
    }).sort_values(
        "mean_RMSE_increase",
        ascending=False,
    ).head(5)

    print("Random forest OOB R2:", rf_oob_r2)
    print("Random forest validation R2:", rf_val_r2)

    # Separate XGBoost early-stopping diagnostic.
    # Early stopping is never enabled in CV estimators.
    early_pipeline = make_pipeline(
        XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            max_depth=3,
            learning_rate=0.05,
            early_stopping_rounds=20,
            eval_metric="rmse",
            random_state=SEED,
            n_jobs=2,
            tree_method="hist",
        ),
        freq_counts,
        False,
    )

    preprocess = early_pipeline[:-1]

    X_fit = preprocess.fit_transform(fit_data, y_fit)
    X_val = preprocess.transform(val_data)

    early_model = early_pipeline.named_steps["model"]

    early_model.fit(
        X_fit,
        y_fit,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    early_iteration = int(early_model.best_iteration)

    early_rmse = root_mean_squared_error(
        y_val,
        early_model.predict(X_val),
    )

    records.append({
        "run_id": f"R{len(records) + 1:03d}",
        "model": "XGBoost early stopping diagnostic",
        "data_version": data_version,
        "params_json": json.dumps(
            early_model.get_params(),
            default=str,
            sort_keys=True,
        ),
        "cv_rmse_mean": np.nan,
        "cv_rmse_std": np.nan,
        "val_rmse": float(early_rmse),
        "test_rmse": np.nan,
        "test_mae": np.nan,
        "test_r2": np.nan,
        "notes": "Validation-only diagnostic; best iteration "
                 + str(early_iteration),
    })

    print("XGBoost best iteration:", early_iteration)
    print("XGBoost early stopping validation RMSE:", early_rmse)

    # Task 6: 20 randomized XGBoost configurations.
    search_runs(
        "XGBoost",
        XGBRegressor(
            objective="reg:squarederror",
            random_state=SEED,
            n_jobs=2,
            tree_method="hist",
        ),
        {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [2, 3, 4],
            "model__learning_rate": [0.03, 0.06, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
            "model__min_child_weight": [1, 5],
        },
        linear_family=False,
        random_search=True,
    )

    candidate_records = [
        record for record in records
        if record["run_id"] in configurations
        and record["model"] != "Mean baseline"
    ]

    chosen = min(
        candidate_records,
        key=lambda r: r["cv_rmse_mean"],
    )

    print("\nSELECTED MODEL:", chosen["model"])
    print("Selected run:", chosen["run_id"])
    print("Selected CV RMSE:", chosen["cv_rmse_mean"])
    print("Selected validation RMSE:", chosen["val_rmse"])

    final_model = clone(
        configurations[chosen["run_id"]]
    )

    # Refit the selected configuration on all training rows.
    final_model.fit(train, y)

    print("Model selection complete.")
    print("Loading held-out test data for final evaluation.")

    test = pd.read_csv(TEST_PATH)

    assert len(test) == 2392

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    )

    y_test = test[TARGET].to_numpy(dtype=float)

    baseline_predictions = np.full(
        len(test),
        baseline_mean,
    )

    baseline_rmse = root_mean_squared_error(
        y_test,
        baseline_predictions,
    )

    predictions = final_model.predict(test)

    assert np.isfinite(predictions).all()

    test_rmse = root_mean_squared_error(y_test, predictions)
    test_mae = mean_absolute_error(y_test, predictions)
    test_r2 = r2_score(y_test, predictions)

    improvement = 100 * (
        1 - test_rmse / baseline_rmse
    )

    final_record = chosen.copy()

    final_record.update({
        "run_id": "FINAL",
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "notes": "Selected by mean CV RMSE; refitted on full training set",
    })

    records.append(final_record)

    log = pd.DataFrame(
        records,
        columns=LOG_COLUMNS,
    )

    assert len(log) >= 12
    assert log["run_id"].is_unique
    assert (log["run_id"] == "FINAL").sum() == 1

    test_columns = [
        "test_rmse",
        "test_mae",
        "test_r2",
    ]

    assert log.loc[
        log["run_id"] != "FINAL",
        test_columns,
    ].isna().all().all()

    assert log["data_version"].nunique() == 1
    assert len(data_version) == 64

    log.to_csv(LOG_PATH, index=False)

    # Task 7: overall and segment residual analysis.
    residuals = y_test - predictions

    evaluation = test.copy()

    evaluation["prediction"] = predictions
    evaluation["residual"] = residuals

    evaluation["distance_band"] = pd.cut(
        evaluation["distance_km"],
        bins=[-np.inf, 3, 6, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object)

    evaluation["distance_band"] = (
        evaluation["distance_band"].fillna("distance missing")
    )

    def segment_metrics(column):
        rows = []

        for name, group in evaluation.groupby(column):
            errors = group["residual"].to_numpy()

            rows.append({
                "segment": name,
                "orders": len(group),
                "rmse_minutes": np.sqrt(np.mean(errors ** 2)),
                "residual_sd": np.std(errors, ddof=1),
            })

        return pd.DataFrame(rows)

    city_table = segment_metrics("city")
    distance_table = segment_metrics("distance_band")

    assert city_table["orders"].sum() == len(test)
    assert distance_table["orders"].sum() == len(test)

    distance_sd = (
        distance_table.set_index("segment")["residual_sd"]
    )

    widening = (
        distance_sd["short"] <= distance_sd["medium"]
        <= distance_sd["long"]
    )

    worst_segment = distance_table.loc[
        distance_table["rmse_minutes"].idxmax(),
        "segment",
    ]

    # Task 8: save and reload the trusted local model.
    joblib.dump(final_model, MODEL_PATH, compress=3)

    model_bytes = MODEL_PATH.stat().st_size

    assert model_bytes < 25_000_000

    model_sha = file_hash(MODEL_PATH)

    reloaded = joblib.load(MODEL_PATH)

    assert reloaded.steps[0][1].func is build_features

    reloaded_predictions = reloaded.predict(test.head(5))

    np.testing.assert_allclose(
        reloaded_predictions,
        predictions[:5],
        rtol=0,
        atol=1e-9,
    )

    # Report actual values, never reference values.
    knn_rows = log.loc[
        log["model"] == "KNN"
    ].copy()

    knn_rows["k"] = knn_rows["params_json"].map(
        lambda value: json.loads(value)["n_neighbors"]
    )

    knn_table = knn_rows[
        ["k", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]
    ].sort_values("k")

    regularization_rows = []

    for name in ["Ridge", "Lasso", "ElasticNet"]:
        family = log.loc[
            log["model"] == name
        ].copy()

        family["alpha"] = family["params_json"].map(
            lambda value: json.loads(value)["alpha"]
        )

        regularization_rows.append(
            family[[
                "model", "alpha",
                "cv_rmse_mean", "cv_rmse_std", "val_rmse",
            ]]
        )

    regularization_table = pd.concat(
        regularization_rows,
        ignore_index=True,
    )

    selected_penalties = []

    for name in ["Ridge", "Lasso", "ElasticNet"]:
        best = min(
            (r for r in candidate_records if r["model"] == name),
            key=lambda r: r["cv_rmse_mean"],
        )

        selected_penalties.append({
            "model": name,
            "alpha": json.loads(best["params_json"])["alpha"],
            "cv_rmse": best["cv_rmse_mean"],
        })

    model_comparison = pd.DataFrame([
        min(
            (r for r in candidate_records if r["model"] == name),
            key=lambda r: r["cv_rmse_mean"],
        )
        for name in sorted({
            r["model"] for r in candidate_records
        })
    ])[[
        "model", "run_id", "cv_rmse_mean",
        "cv_rmse_std", "val_rmse",
    ]]

    lines = [
        "# Part B Stage 1 - Delivery Time Regression",
        "",
        "## Task 1 - Problem framing and baseline",
        "",
        "The objective is to estimate delivery duration in minutes. "
        "This is supervised regression with delivery_time_min as the target.",
        "",
        "RMSE is the principal metric. The baseline predicts the full "
        "training-set mean. The required improvement is at least 30 percent.",
        "",
        f"- Training mean: {baseline_mean:.6f} minutes",
        f"- Baseline test RMSE: {baseline_rmse:.6f} minutes",
        f"- Final test RMSE: {test_rmse:.6f} minutes",
        f"- Relative improvement: {improvement:.6f} percent",
        f"- Success criterion met: {improvement >= 30}",
        "",
        "## Task 2 - Feature engineering and leakage register",
        "",
        markdown_table(leakage_register()),
        "",
        "Raw non-imputed Part A data is used. Median imputation, "
        "scaling and categorical encoding are fitted inside each pipeline.",
        "",
        "Restaurant frequency counts are computed once from the full "
        "training set, as permitted by the brief because they contain no target.",
        "",
        "Features include restaurant attributes, hour, peak-hour flag, "
        "cyclical hour encoding, distance-rain interaction and distance bands.",
        "",
        f"- Engineered features: {len(FEATURE_COLUMNS)}",
        f"- Linear transformed features: {X_linear.shape[1]}",
        f"- Design rank including intercept: {rank}/{expected_rank}",
        "- Full rank assertion: PASS",
        "",
        "## Task 3 - Linear regression and KNN",
        "",
        "### Three largest linear coefficients",
        "",
        markdown_table(coefficients_table),
        "",
        "Categorical baselines: " + json.dumps(baselines, default=str),
        "",
        "### KNN cross-validation results",
        "",
        markdown_table(knn_table),
        "",
        "## Task 4 - Regularisation",
        "",
        markdown_table(regularization_table),
        "",
        "### Selected penalty strengths",
        "",
        markdown_table(pd.DataFrame(selected_penalties)),
        "",
        f"Lasso coefficients exactly zero: {len(zero_features)}",
        "",
        "Zeroed features: " + (
            ", ".join(zero_features) if zero_features else "None"
        ),
        "",
        "Lasso's L1 penalty can produce exactly zero coefficients. "
        "Ridge's L2 penalty generally shrinks coefficients towards zero.",
        "A zeroed dummy indicates no fitted difference from its baseline.",
        "",
        "## Task 5 - Tree ensembles",
        "",
        f"- Random forest OOB R2: {rf_oob_r2:.6f}",
        f"- Random forest validation R2: {rf_val_r2:.6f}",
        f"- XGBoost best iteration (zero-based): {early_iteration}",
        f"- XGBoost validation RMSE: {early_rmse:.6f}",
        "",
        "Early stopping was used only for the separate validation-split "
        "diagnostic, not within cross-validation.",
        "",
        "### Random forest impurity importance",
        "",
        markdown_table(impurity),
        "",
        "### Random forest permutation importance",
        "",
        markdown_table(permutation_table),
        "",
        "Impurity importance measures split improvements, while permutation "
        "importance measures degradation on validation data; correlated "
        "features and split-selection bias can cause disagreement.",
        "",
        "## Task 6 - Model selection and experiment tracking",
        "",
        "Five-fold shuffled CV uses seed 42. Every configuration's "
        "validation RMSE uses the same separate 80/20 split of training data.",
        "",
        "Grid search covers KNN and regularisation. RandomizedSearchCV "
        "samples 20 XGBoost configurations. The validation-only early-stopping "
        "diagnostic has no CV score and is not a selection candidate.",
        "",
        markdown_table(model_comparison),
        "",
        f"- Selected model: {chosen['model']}",
        f"- Selected run: {chosen['run_id']}",
        f"- Experiment log rows: {len(log)}",
        f"- Data version SHA256: {data_version}",
        f"- Selected CV RMSE: {chosen['cv_rmse_mean']:.6f}",
        f"- Selected validation RMSE: {chosen['val_rmse']:.6f}",
        "",
        "The selected configuration is refitted on the full training set "
        "before accessing the final test set.",
        "",
        "### Final test metrics",
        "",
        markdown_table(pd.DataFrame([{
            "RMSE_minutes": test_rmse,
            "MAE_minutes": test_mae,
            "R2": test_r2,
            "improvement_percent": improvement,
        }])),
        "",
        "## Task 7 - Residual and segment analysis",
        "",
        f"- Residual mean: {residuals.mean():.6f}",
        f"- Residual standard deviation: {residuals.std(ddof=1):.6f}",
        "",
        "### By city",
        "",
        markdown_table(city_table),
        "",
        "### By distance band",
        "",
        "Short: at most 3 km. Medium: above 3 and at most 6 km. "
        "Long: above 6 km. Missing distances are reported separately.",
        "",
        markdown_table(distance_table),
        "",
        f"Residual spread increases monotonically with distance: {widening}.",
        "",
        (
            "Longer deliveries should be presented with wider uncertainty ranges."
            if widening else
            "The residual spread does not increase monotonically across "
            "distance bands; use observed segment uncertainty rather than "
            "assuming a constant widening pattern."
        ),
        "",
        f"The mean absolute prediction error is {test_mae:.2f} minutes.",
        f"The least reliable evaluated distance segment by RMSE is {worst_segment}.",
        "The model is evaluated on synthetic data and actual operational "
        "availability of input features would need validation.",
        "",
        "## Task 8 - Saved artefact",
        "",
        f"- Model path: {MODEL_PATH.as_posix()}",
        f"- Size in bytes: {model_bytes}",
        f"- SHA256: {model_sha}",
        "- First pipeline step: build_features",
        "- Five-row reload prediction assertion: PASS",
        "",
        "Never load joblib model files from an untrusted source.",
    ]

    REPORT_PATH.write_text(
        "\n".join(lines).rstrip() + "\n",
        encoding="utf-8",
    )

    print("\nFINAL ETA RESULTS")
    print("Selected model:", chosen["model"])
    print("Baseline test RMSE:", baseline_rmse)
    print("Final test RMSE:", test_rmse)
    print("Final test MAE:", test_mae)
    print("Final test R2:", test_r2)
    print("RMSE improvement percent:", improvement)
    print("30 percent target met:", improvement >= 30)
    print("Experiment records:", len(log))
    print("Lasso zero coefficients:", len(zero_features))
    print("Model size bytes:", model_bytes)
    print("Model SHA256:", model_sha)
    print("Five-row model reload: PASS")

    print("\nCITY METRICS")
    print(city_table.to_string(index=False))

    print("\nDISTANCE METRICS")
    print(distance_table.to_string(index=False))

    print("\nReport:", REPORT_PATH)
    print("Experiment log:", LOG_PATH)
    print("Saved model:", MODEL_PATH)
    print("Part B Stage 1 execution completed.")


if __name__ == "__main__":
    main()
