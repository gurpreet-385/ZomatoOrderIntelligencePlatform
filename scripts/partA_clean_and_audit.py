
"""Part A: Data foundation and statistical audit."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from src.cleaning import (
    clean_orders,
    assert_clean_orders,
    flag_outliers,
    impute_train_test,
)


SEED = 42

DATA_DIR = Path("data")
REPORT_PATH = Path("reports/partA_data_audit.md")

MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def record_stage(audit_log, step, frame):
    """Append actual row and missing-cell counts."""

    entry = {
        "step": step,
        "rows": len(frame),
        "missing_cells": int(
            frame[MISSING_COLUMNS].isna().sum().sum()
        ),
    }

    audit_log.append(entry)

    print(
        f"{step}: "
        f"rows={entry['rows']}, "
        f"missing_cells={entry['missing_cells']}"
    )


def write_report(
    audit_log,
    cleaned,
    train,
    test,
):
    """Write actual cleaning and split results."""

    lines = [
        "# Part A - Data Foundation and Statistical Audit",
        "",
        "## Cleaning, outlier flagging and imputation",
        "",
        "| Step | Rows | Missing cells |",
        "|---|---:|---:|",
    ]

    for entry in audit_log:
        lines.append(
            f"| {entry['step']} "
            f"| {entry['rows']} "
            f"| {entry['missing_cells']} |"
        )

    lines.extend([
        "",
        "## Post-cleaning assertions",
        "",
        "All mandatory post-cleaning assertions passed.",
        "",
        f"Cleaned row count: {len(cleaned)}",
        "",
        "## Stratified train-test split",
        "",
        "Random seed: 42.",
        "",
        "Split ratio: 80 percent training, 20 percent test.",
        "",
        "Stratification column: cancelled.",
        "",
        "| Dataset | Rows | Cancellation rate |",
        "|---|---:|---:|",
        f"| Cleaned | {len(cleaned)} "
        f"| {cleaned['cancelled'].mean():.6f} |",
        f"| Training | {len(train)} "
        f"| {train['cancelled'].mean():.6f} |",
        f"| Test | {len(test)} "
        f"| {test['cancelled'].mean():.6f} |",
        "",
        "## Training-only outlier fences",
        "",
    ])

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lines.extend([
        "| Statistic | Value |",
        "|---|---:|",
        f"| Q1 | {q1:.6f} |",
        f"| Q3 | {q3:.6f} |",
        f"| IQR | {iqr:.6f} |",
        f"| Lower fence | {q1 - 1.5 * iqr:.6f} |",
        f"| Upper fence | {q3 + 1.5 * iqr:.6f} |",
        "",
        "| Dataset | Flagged orders |",
        "|---|---:|",
        f"| Training | {train['is_value_outlier'].sum()} |",
        f"| Test | {test['is_value_outlier'].sum()} |",
        "",
        "All flagged orders were retained without capping.",
        "",
        "## Training-only imputation",
        "",
        "| Column | Method | Learned value |",
        "|---|---|---:|",
    ])

    for column in [
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]:
        lines.append(
            f"| {column} | Median "
            f"| {train[column].median():.6f} |"
        )

    weather_mode = train["weather"].mode().iloc[0]

    lines.extend([
        f"| weather | Mode | {weather_mode} |",
        "",
        "All imputation statistics were learned from "
        "the training set only.",
        "",
        "Both imputed datasets passed zero-missing-value "
        "assertions.",
        "",
        "The non-imputed train.csv and test.csv retain "
        "their missing values for Part B pipelines.",
        "",
        "Merging, aggregation, exploratory analysis "
        "and hypothesis testing are pending.",
        "",
    ])

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():
    np.random.seed(SEED)

    raw = pd.read_csv(
        DATA_DIR / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    print("PART A - DATA CLEANING")
    print("=" * 50)

    cleaned, audit_log = clean_orders(raw)

    assert_clean_orders(cleaned)

    print("Cleaned row count:", len(cleaned))

    # Split before learning any statistics.
    train, test = train_test_split(
        cleaned,
        test_size=0.20,
        random_state=SEED,
        stratify=cleaned["cancelled"],
    )

    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    assert len(train) + len(test) == len(cleaned)

    assert set(train["order_id"]).isdisjoint(
        set(test["order_id"])
    ), "Train-test order ID overlap"

    print("\nSTRATIFIED TRAIN-TEST SPLIT")
    print("Training rows:", len(train))
    print("Test rows:", len(test))
    print("Order ID overlap: 0")

    print(
        "Training cancellation rate:",
        train["cancelled"].mean(),
    )

    print(
        "Test cancellation rate:",
        test["cancelled"].mean(),
    )

    record_stage(audit_log, "Training split", train)
    record_stage(audit_log, "Test split", test)

    # Learn IQR fences from training only.
    train, test = flag_outliers(train, test)

    record_stage(
        audit_log,
        "Training after outlier flagging",
        train,
    )

    record_stage(
        audit_log,
        "Test after outlier flagging",
        test,
    )

    # Save missing values for Part B pipelines.
    train.to_csv(
        DATA_DIR / "train.csv",
        index=False,
    )

    test.to_csv(
        DATA_DIR / "test.csv",
        index=False,
    )

    # Imputation creates separate copies.
    train_imputed, test_imputed = impute_train_test(
        train,
        test,
    )

    assert len(train_imputed) == len(train)
    assert len(test_imputed) == len(test)

    record_stage(
        audit_log,
        "Training after imputation",
        train_imputed,
    )

    record_stage(
        audit_log,
        "Test after imputation",
        test_imputed,
    )

    train_imputed.to_csv(
        DATA_DIR / "train_imputed.csv",
        index=False,
    )

    test_imputed.to_csv(
        DATA_DIR / "test_imputed.csv",
        index=False,
    )

    write_report(
        audit_log,
        cleaned,
        train,
        test,
    )

    print("\nReport written:", REPORT_PATH)
    print("Part A Tasks 2-4 completed successfully.")


if __name__ == "__main__":
    main()
