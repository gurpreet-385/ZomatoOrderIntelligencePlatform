from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

SEED = 42

ROOT = Path(__file__).resolve().parents[1]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "rating",
    "avg_prep_min",
    "distance_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "price_tier",
    "distance_band",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df, freq_counts):
    frame = df.copy()

    restaurants = pd.read_csv(
        ROOT / "data" / "restaurants.csv"
    )

    assert restaurants["restaurant_id"].is_unique

    frame = frame.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    assert len(frame) == len(df)

    timestamp = pd.to_datetime(
        frame["order_ts"],
        errors="raise",
    )

    frame["hour"] = timestamp.dt.hour

    frame["peak_hour"] = (
        frame["hour"].between(19, 21)
    ).astype(int)

    frame["hour_sin"] = np.sin(
        2 * np.pi * frame["hour"] / 24
    )

    frame["hour_cos"] = np.cos(
        2 * np.pi * frame["hour"] / 24
    )

    frame["restaurant_frequency"] = (
        frame["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    rain = frame["weather"].isin(
        ["rain", "heavy_rain"]
    ).astype(float)

    frame["distance_rain"] = (
        frame["distance_km"] * rain
    )

    frame["distance_band"] = pd.cut(
        frame["distance_km"],
        bins=[-np.inf, 3, 6, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object)

    frame["price_tier"] = (
        frame["price_tier"].astype(object)
    )

    result = frame[FEATURE_COLUMNS].copy()

    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].map(
            lambda value: str(value)
            if pd.notna(value)
            else np.nan
        ).astype(object)

    result.index = df.index

    return result


def make_preprocessor(linear_family=True):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(
                drop="first" if linear_family else None,
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def make_pipeline(estimator, freq_counts, linear_family=True):
    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        (
            "preprocess",
            make_preprocessor(linear_family),
        ),
        ("model", estimator),
    ])
