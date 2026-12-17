
"""Reusable data cleaning functions for the capstone."""

import pandas as pd


MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]


def clean_orders(df):
    """Clean raw orders in the four prescribed steps."""

    df = df.copy()
    audit_log = []

    def record_step(step):
        """Record row and missing-cell counts."""

        entry = {
            "step": step,
            "rows": len(df),
            "missing_cells": int(
                df[MISSING_COLUMNS].isna().sum().sum()
            ),
        }

        audit_log.append(entry)

        print(
            f"{step}: "
            f"rows={entry['rows']}, "
            f"missing_cells={entry['missing_cells']}"
        )

    record_step("Raw data")

    # Step 1: Remove exact duplicates.
    df = df.drop_duplicates(keep="first").copy()

    record_step("1. Remove exact duplicates")

    # Step 2: Standardise strings.
    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:
        df[column] = df[column].str.strip()

    df["city"] = (
        df["city"]
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    df["weather"] = df["weather"].replace(
        {"NA": pd.NA}
    )

    record_step("2. Standardise strings")

    # Step 3: Correct order value and timestamp types.
    df["order_value_inr"] = (
        df["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )

    timestamps = df["order_ts"]

    year_first = timestamps.str.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}",
        na=False,
    )

    day_first = timestamps.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}",
        na=False,
    )

    assert (year_first | day_first).all(), (
        "Unexpected timestamp format found"
    )

    parsed_year_first = pd.to_datetime(
        timestamps.loc[year_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    parsed_day_first = pd.to_datetime(
        timestamps.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )

    df["order_ts"] = pd.concat(
        [parsed_year_first, parsed_day_first]
    ).reindex(df.index)

    record_step("3. Correct data types")

    # Step 4: Remove impossible values.
    invalid_items = df["items"].eq(0)
    invalid_distance = df["distance_km"].lt(0)

    df = df.loc[
        ~(invalid_items | invalid_distance)
    ].copy()

    record_step("4. Remove impossible values")

    return df.reset_index(drop=True), audit_log


def assert_clean_orders(df):
    """Run the mandatory post-cleaning assertions."""

    assert not df.duplicated().any(), (
        "Duplicate rows remain"
    )

    expected_cities = {
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Pune",
    }

    assert set(df["city"].unique()) == expected_cities, (
        "Unexpected city values"
    )

    assert df["items"].ge(1).all(), (
        "Invalid item count"
    )

    assert df["distance_km"].dropna().gt(0).all(), (
        "Non-positive delivery distance"
    )

    assert pd.api.types.is_datetime64_any_dtype(
        df["order_ts"]
    ), "Timestamp column is not datetime"

    assert df["order_ts"].notna().all(), (
        "Missing or unparsed timestamps"
    )

    assert df["order_ts"].between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
        inclusive="both",
    ).all(), "Timestamp outside required window"

    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), "Order value is not numeric"

    print("All post-cleaning assertions: PASS")

def flag_outliers(train, test):
    """Learn IQR fences from training data and flag both sets."""

    train = train.copy()
    test = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    for frame in (train, test):
        frame["is_value_outlier"] = (
            (frame["order_value_inr"] < lower)
            | (frame["order_value_inr"] > upper)
        ).astype(int)

    print("\nTRAINING-ONLY IQR FENCES")
    print("Q1:", q1)
    print("Q3:", q3)
    print("IQR:", iqr)
    print("Lower fence:", lower)
    print("Upper fence:", upper)

    print(
        "Training outliers:",
        train["is_value_outlier"].sum(),
    )

    print(
        "Test outliers:",
        test["is_value_outlier"].sum(),
    )

    return train, test


def impute_train_test(train, test):
    """Learn imputation values from training data only."""

    train = train.copy()
    test = test.copy()

    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]

    medians = train[numeric_columns].median()

    weather_mode = train["weather"].mode().iloc[0]

    print("\nTRAINING-ONLY IMPUTATION VALUES")

    for column in numeric_columns:
        value = medians[column]

        print(f"{column}: {value}")

        train[column] = train[column].fillna(value)
        test[column] = test[column].fillna(value)

    print("weather:", weather_mode)

    train["weather"] = train["weather"].fillna(
        weather_mode
    )

    test["weather"] = test["weather"].fillna(
        weather_mode
    )

    assert train.isna().sum().sum() == 0, (
        "Training missing values remain"
    )

    assert test.isna().sum().sum() == 0, (
        "Test missing values remain"
    )

    print("Training missing cells: 0")
    print("Test missing cells: 0")
    print("Imputation assertions: PASS")

    return train, test
