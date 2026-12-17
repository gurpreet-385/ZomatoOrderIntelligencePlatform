
"""Part A Tasks 5-6: Training-only aggregation."""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
DATA_DIR = Path("data")
REPORT_PATH = Path("reports/partA_data_audit.md")

CITIES = [
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
]

WEATHERS = ["clear", "rain", "heavy_rain"]

TOLERANCE = 1e-6


def markdown_table(frame):
    """Convert a dataframe to Markdown without extra packages."""

    columns = [str(column) for column in frame.columns]

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]

    for values in frame.itertuples(index=False, name=None):
        cells = [
            (
                f"{value:.6e}"
                if 0 < abs(value) < 1e-4
                else f"{value:.6f}"
            )
            if isinstance(value, (float, np.floating))
            else str(value)
            for value in values
        ]

        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def merge_training_data():
    """Merge imputed training orders with reference tables."""

    train = pd.read_csv(
        DATA_DIR / "train_imputed.csv",
        keep_default_na=False,
        na_values=[""],
    )

    restaurants = pd.read_csv(
        DATA_DIR / "restaurants.csv"
    )

    customers = pd.read_csv(
        DATA_DIR / "customers.csv"
    )

    assert len(train) == 9568
    assert train.isna().sum().sum() == 0

    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )

    restaurant_unmatched = int(
        merged["_merge_restaurant"].eq("left_only").sum()
    )

    assert restaurant_unmatched == 0

    merged = merged.merge(
        customers.drop(columns=["city"]),
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )

    customer_unmatched = int(
        merged["_merge_customer"].eq("left_only").sum()
    )

    assert customer_unmatched == 0
    assert len(merged) == len(train)

    assert merged["order_id"].is_unique
    assert merged.isna().sum().sum() == 0

    print("TRAINING DATA MERGE")
    print("Training rows:", len(train))
    print("Merged rows:", len(merged))
    print("Merged columns:", len(merged.columns))
    print("Unmatched restaurants:", restaurant_unmatched)
    print("Unmatched customers:", customer_unmatched)
    print("Merge assertions: PASS")

    return merged


def pandas_aggregation(merged):
    """Calculate the required pandas aggregation tables."""

    grouped = (
        merged.groupby(
            ["city", "weather"],
            observed=True,
        )
        .agg(
            mean_delivery_time_min=(
                "delivery_time_min", "mean"
            ),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )

    late = merged.assign(
        above_60=merged["delivery_time_min"].gt(60)
    )

    city_late = (
        late.groupby("city", observed=True)
        .agg(
            percentage_above_60=("above_60", "mean")
        )
        .mul(100)
        .reindex(CITIES)
        .reset_index()
    )

    assert len(grouped) == 15
    assert grouped["order_count"].sum() == len(merged)

    print("\nPANDAS CITY-WEATHER AGGREGATION")
    print(grouped.to_string(index=False))

    print("\nPANDAS PERCENTAGE ABOVE 60 MINUTES")
    print(city_late.to_string(index=False))

    return grouped, city_late


def numpy_verification(merged, grouped, city_late):
    """Recompute both tables using NumPy Boolean masks."""

    eta = merged["delivery_time_min"].to_numpy(
        dtype=float
    )

    city = merged["city"].to_numpy()
    weather = merged["weather"].to_numpy()

    assert set(city) == set(CITIES)
    assert set(weather) == set(WEATHERS), (
        f"Unexpected weather labels: {set(weather)}"
    )

    # Shape: (5, number of training orders).
    city_mask = (
        np.asarray(CITIES)[:, None] == city[None, :]
    )

    city_counts = city_mask.sum(axis=1)

    assert (city_counts > 0).all()

    late_mask = eta > 60

    late_counts = (
        city_mask & late_mask[None, :]
    ).sum(axis=1)

    numpy_late = 100 * late_counts / city_counts

    # Shape: (3, number of training orders).
    weather_mask = (
        np.asarray(WEATHERS)[:, None]
        == weather[None, :]
    )

    # Shape: (5, 3, number of training orders).
    combined_mask = (
        city_mask[:, None, :]
        & weather_mask[None, :, :]
    )

    group_counts = combined_mask.sum(axis=2)

    assert (group_counts > 0).all()

    group_sums = (
        combined_mask * eta[None, None, :]
    ).sum(axis=2)

    numpy_means = group_sums / group_counts

    assert numpy_means.shape == (5, 3)

    pandas_late = city_late[
        "percentage_above_60"
    ].to_numpy(dtype=float)

    pandas_means = (
        grouped.pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time_min",
        )
        .reindex(index=CITIES, columns=WEATHERS)
        .to_numpy(dtype=float)
    )

    late_difference = float(
        np.max(np.abs(numpy_late - pandas_late))
    )

    mean_difference = float(
        np.max(np.abs(numpy_means - pandas_means))
    )

    assert late_difference <= TOLERANCE
    assert mean_difference <= TOLERANCE

    numpy_matrix = pd.DataFrame(
        numpy_means,
        index=CITIES,
        columns=WEATHERS,
    )

    print("\nNUMPY MEAN DELIVERY TIME MATRIX")
    print(numpy_matrix.to_string())

    print("\nNUMPY VERIFICATION")
    print(
        "Maximum absolute late percentage difference:",
        f"{late_difference:.12e}",
    )

    print(
        "Maximum absolute mean ETA difference:",
        f"{mean_difference:.12e}",
    )

    print("NumPy and pandas agreement: PASS")

    return numpy_matrix, late_difference, mean_difference


def update_report(
    merged,
    grouped,
    city_late,
    numpy_matrix,
    late_difference,
    mean_difference,
):
    """Append reproducible Tasks 5-6 results to the report."""

    existing = REPORT_PATH.read_text(encoding="utf-8")

    marker = "## Task 5 - Merging and aggregation"

    # Replace the previous aggregation section on reruns.
    existing = existing.split(marker)[0].rstrip()

    existing = existing.replace(
        "Merging, aggregation, exploratory analysis "
        "and hypothesis testing are pending.",
        "",
    ).rstrip()

    lines = [
        existing,
        "",
        marker,
        "",
        "Only the imputed training dataset was used.",
        "",
        f"- Merged training rows: {len(merged)}",
        "- Unmatched restaurant records: 0",
        "- Unmatched customer records: 0",
        "- Merge assertions: PASS",
        "",
        "### City and weather aggregation",
        "",
        "Cancellation rate is expressed as a proportion.",
        "",
        markdown_table(grouped),
        "",
        "### Percentage of orders exceeding 60 minutes",
        "",
        markdown_table(city_late),
        "",
        "## Task 6 - NumPy verification",
        "",
        "The same merged training dataframe was used "
        "for both calculations.",
        "",
        "Boolean masks and axis operations were used "
        "without Python loops over data rows.",
        "",
        "### Mean delivery time matrix (minutes)",
        "",
        markdown_table(
            numpy_matrix.rename_axis("city").reset_index()
        ),
        "",
        "| Comparison | Maximum absolute difference |",
        "|---|---:|",
        f"| Percentage above 60 minutes "
        f"| {late_difference:.12e} |",
        f"| Mean delivery time matrix "
        f"| {mean_difference:.12e} |",
        "",
        "Both differences are within 1e-6.",
        "",
        "NumPy and pandas agreement: PASS",
        "",
        "Exploratory analysis and hypothesis testing "
        "are pending.",
        "",
    ]

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nReport updated:", REPORT_PATH)


def main():
    np.random.seed(SEED)

    merged = merge_training_data()

    grouped, city_late = pandas_aggregation(merged)

    (
        numpy_matrix,
        late_difference,
        mean_difference,
    ) = numpy_verification(
        merged,
        grouped,
        city_late,
    )

    update_report(
        merged,
        grouped,
        city_late,
        numpy_matrix,
        late_difference,
        mean_difference,
    )

    print("Part A Tasks 5-6 completed successfully.")


if __name__ == "__main__":
    main()
