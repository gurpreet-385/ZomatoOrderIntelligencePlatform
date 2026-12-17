
"""Part A Tasks 7-8: Exploratory and statistical analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from scripts.partA_aggregation import markdown_table


SEED = 42
ALPHA = 0.05

DATA_DIR = Path("data")
REPORT_PATH = Path("reports/partA_data_audit.md")


def exploratory_analysis(train):
    """Calculate training-only skewness and correlations."""

    skew_rows = []

    for column in [
        "delivery_time_min",
        "order_value_inr",
    ]:
        values = train[column]

        assert values.gt(0).all()

        skew_rows.append({
            "feature": column,
            "original_skewness": values.skew(),
            "log_skewness": np.log(values).skew(),
        })

    skew_table = pd.DataFrame(skew_rows)

    # Exclude identifiers, target and post-outcome fields.
    features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier",
    ]

    correlations = train[features].corrwith(
        train["delivery_time_min"]
    )

    top_features = (
        correlations.abs()
        .sort_values(ascending=False)
        .head(3)
        .index
    )

    correlation_table = pd.DataFrame({
        "feature": top_features,
        "pearson_r": correlations.loc[
            top_features
        ].to_numpy(),
    })

    print("\nSKEWNESS")
    print(skew_table.to_string(index=False))

    print("\nTOP THREE CORRELATED FEATURES")
    print(correlation_table.to_string(index=False))

    return [
        "## Task 7 - Exploratory analysis",
        "",
        "### Skewness before and after natural log",
        "",
        markdown_table(skew_table),
        "",
        "### Top three numeric predictor correlations",
        "",
        "Ranked by absolute Pearson correlation. "
        "Identifiers and post-outcome variables are excluded.",
        "",
        markdown_table(correlation_table),
        "",
    ]


def data_quality_analysis():
    """Audit historical defects in the raw dataset."""

    raw = pd.read_csv(
        DATA_DIR / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    # Inspect unique records to avoid counting duplicates twice.
    unique = raw.drop_duplicates().copy()

    invalid_items = unique["items"].eq(0)
    invalid_distance = unique["distance_km"].lt(0)

    accuracy = invalid_items | invalid_distance

    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    actual_missing = unique[
        missing_columns
    ].isna().any(axis=1)

    weather_na = unique["weather"].str.strip().eq("NA")

    completeness = actual_missing | weather_na

    timestamps = unique["order_ts"].str.strip()

    day_first = timestamps.str.fullmatch(
        r"\d{2}/\d{2}/\d{4} \d{2}:\d{2}",
        na=False,
    )

    city_defect = (
        unique["city"]
        != unique["city"].str.strip().str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    value_text = pd.to_numeric(
        unique["order_value_inr"],
        errors="coerce",
    ).isna()

    consistency = (
        day_first | city_defect | value_text
    )

    parsed = pd.Series(
        pd.NaT,
        index=unique.index,
        dtype="datetime64[us]",
    )

    parsed.loc[day_first] = pd.to_datetime(
        timestamps.loc[day_first],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )

    parsed.loc[~day_first] = pd.to_datetime(
        timestamps.loc[~day_first],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    outside_window = ~parsed.between(
        pd.Timestamp("2026-01-01 00:00"),
        pd.Timestamp("2026-04-30 23:59"),
    )

    future = parsed.gt(pd.Timestamp.now())

    timeliness = outside_window | future

    quality = pd.DataFrame([
        {
            "dimension": "Accuracy",
            "defect": (
                f"Zero items: {invalid_items.sum()}; "
                f"negative distance: {invalid_distance.sum()}"
            ),
            "affected_rows": int(accuracy.sum()),
            "cleaning_step": "4",
        },
        {
            "dimension": "Completeness",
            "defect": (
                f"Rows with empty cells: {actual_missing.sum()}; "
                f"literal NA weather: {weather_na.sum()}"
            ),
            "affected_rows": int(completeness.sum()),
            "cleaning_step": (
                "2 identifies NA; Task 4 imputes"
            ),
        },
        {
            "dimension": "Consistency",
            "defect": (
                f"Day-first timestamps: {day_first.sum()}; "
                f"city variants: {city_defect.sum()}; "
                f"non-numeric value strings: {value_text.sum()}"
            ),
            "affected_rows": int(consistency.sum()),
            "cleaning_step": "2 and 3",
        },
        {
            "dimension": "Timeliness",
            "defect": (
                f"Outside window: {outside_window.sum()}; "
                f"future timestamps: {future.sum()}"
            ),
            "affected_rows": int(timeliness.sum()),
            "cleaning_step": (
                "None required"
                if not timeliness.any()
                else "Requires investigation"
            ),
        },
    ])

    print("\nDATA QUALITY TABLE")
    print(quality.to_string(index=False))

    return [
        "### Four dimensions of data quality",
        "",
        "Historical defects were counted on unique raw "
        "orders, before cleaning steps 2-4. "
        "Affected rows are union counts within each dimension.",
        "",
        markdown_table(quality),
        "",
    ]


def hypothesis_result(name, h0, h1, statistic, pvalue,
                      decision):
    """Format a hypothesis test using actual results."""

    print(f"\n{name}")
    print("H0:", h0)
    print("H1:", h1)
    print("Statistic:", statistic)
    print("p-value:", pvalue)
    print("Alpha:", ALPHA)
    print("Decision:", decision)

    return [
        f"### {name}",
        "",
        f"- H0: {h0}",
        f"- H1: {h1}",
        f"- Test statistic: {statistic:.10g}",
        f"- p-value: {pvalue:.10g}",
        f"- Significance level: {ALPHA}",
        f"- Decision: {decision}",
        "",
    ]


def weather_test(train):
    """Check normality and compare clear and rain orders."""

    clear = train.loc[
        train["weather"].eq("clear"),
        "delivery_time_min",
    ]

    rain = train.loc[
        train["weather"].eq("rain"),
        "delivery_time_min",
    ]

    clear_sample = clear.sample(
        n=500,
        random_state=SEED,
    )

    rain_sample = rain.sample(
        n=500,
        random_state=SEED,
    )

    clear_normality = stats.shapiro(clear_sample)
    rain_normality = stats.shapiro(rain_sample)

    normality = pd.DataFrame([
        {
            "weather": "clear",
            "sample_size": 500,
            "W": clear_normality.statistic,
            "p_value": clear_normality.pvalue,
            "reject_normality": (
                clear_normality.pvalue < ALPHA
            ),
        },
        {
            "weather": "rain",
            "sample_size": 500,
            "W": rain_normality.statistic,
            "p_value": rain_normality.pvalue,
            "reject_normality": (
                rain_normality.pvalue < ALPHA
            ),
        },
    ])

    print("\nSHAPIRO-WILK NORMALITY TESTS")
    print(normality.to_string(index=False))

    both_normal = bool(
        (normality["p_value"] >= ALPHA).all()
    )

    lines = [
        "## Task 8 - Hypothesis tests",
        "",
        "### Shapiro-Wilk normality checks",
        "",
        "- H0: The sample follows a normal distribution.",
        "- H1: The sample does not follow a normal distribution.",
        "- Significance level: 0.05.",
        "",
        markdown_table(normality),
        "",
    ]

    for row in normality.itertuples(index=False):
        decision = (
            "Normality is rejected."
            if row.reject_normality
            else "Normality is not rejected."
        )

        lines.append(
            f"- {row.weather}: {decision}"
        )

    lines.append("")

    if both_normal:
        name = "Weather comparison - Welch two-sample t-test"

        result = stats.ttest_ind(
            clear,
            rain,
            equal_var=False,
        )

        h0 = "Clear and rain mean delivery times are equal."
        h1 = "Clear and rain mean delivery times differ."

        lines.append(
            "Neither Shapiro-Wilk test rejected normality. "
            "Welch's t-test is used without assuming "
            "equal variances."
        )

        decision = (
            "Mean delivery times differ between clear "
            "and rain conditions."
            if result.pvalue < ALPHA
            else "There is insufficient evidence that mean "
            "delivery times differ by these weather conditions."
        )

    else:
        name = "Weather comparison - Mann-Whitney U"

        result = stats.mannwhitneyu(
            clear,
            rain,
            alternative="two-sided",
        )

        h0 = "Clear and rain delivery-time distributions are equal."
        h1 = "Clear and rain delivery-time distributions differ."

        lines.append(
            "At least one Shapiro-Wilk test rejected "
            "normality, so the Mann-Whitney U test is used."
        )

        decision = (
            "Delivery-time distributions differ between "
            "clear and rain conditions."
            if result.pvalue < ALPHA
            else "There is insufficient evidence of different "
            "delivery-time distributions."
        )

    lines.append("")

    lines.extend([
        f"- Clear mean delivery time: {clear.mean():.6f}",
        f"- Rain mean delivery time: {rain.mean():.6f}",
        f"- Clear orders: {len(clear)}",
        f"- Rain orders: {len(rain)}",
        "",
    ])

    lines.extend(
        hypothesis_result(
            name,
            h0,
            h1,
            result.statistic,
            result.pvalue,
            decision,
        )
    )

    lines.extend([
        "Type I error: Concluding that delivery times "
        "differ between clear and rain conditions when "
        "the null hypothesis is actually true.",
        "",
        "Type II error: Failing to detect a real "
        "delivery-time difference between clear and rain "
        "conditions.",
        "",
    ])

    return lines, both_normal


def city_test(train, both_normal):
    """Compare delivery times across all five cities."""

    groups = [
        group["delivery_time_min"].to_numpy()
        for _, group in train.groupby("city")
    ]

    assert len(groups) == 5

    if both_normal:
        name = "City comparison - One-way ANOVA"

        result = stats.f_oneway(*groups)

        h0 = "All five cities have equal mean delivery times."
        h1 = "At least one city mean differs."

    else:
        name = "City comparison - Kruskal-Wallis"

        result = stats.kruskal(*groups)

        h0 = "Delivery-time distributions are equal across cities."
        h1 = "At least one city distribution differs."

    decision = (
        "There is evidence of delivery-time differences "
        "across cities; further analysis is needed to "
        "identify which cities differ."
        if result.pvalue < ALPHA
        else "There is insufficient evidence of "
        "delivery-time differences across cities."
    )

    return hypothesis_result(
        name,
        h0,
        h1,
        result.statistic,
        result.pvalue,
        decision,
    )


def payment_test(train):
    """Test payment mode and cancellation independence."""

    observed = pd.crosstab(
        train["payment_mode"],
        train["cancelled"],
    )

    chi2, pvalue, dof, expected = (
        stats.chi2_contingency(observed)
    )

    expected_table = pd.DataFrame(
        expected,
        index=observed.index,
        columns=observed.columns,
    )

    print("\nOBSERVED FREQUENCIES")
    print(observed.to_string())

    print("\nEXPECTED FREQUENCIES")
    print(expected_table.to_string())

    print("Degrees of freedom:", dof)
    print("Minimum expected frequency:", expected.min())

    decision = (
        "Payment mode and cancellation are statistically "
        "associated in the training data."
        if pvalue < ALPHA
        else "There is insufficient evidence of an "
        "association between payment mode and cancellation."
    )

    lines = hypothesis_result(
        "Payment mode - Chi-square independence test",
        "Payment mode and cancellation are independent.",
        "Payment mode and cancellation are associated.",
        chi2,
        pvalue,
        decision,
    )

    lines.extend([
        f"- Degrees of freedom: {dof}",
        f"- Minimum expected frequency: {expected.min():.6f}",
        "",
        "#### Observed frequencies",
        "",
        markdown_table(observed.reset_index()),
        "",
        "#### Expected frequencies",
        "",
        markdown_table(expected_table.reset_index()),
        "",
        "A significant association would not establish "
        "causation because other order characteristics "
        "may influence both payment choice and cancellation.",
        "",
    ])

    return lines


def confidence_interval(train):
    """Calculate the specified normal-approximation interval."""

    values = train["delivery_time_min"]

    n = len(values)
    mean = values.mean()
    std = values.std(ddof=1)

    standard_error = std / np.sqrt(n)
    margin = 1.96 * standard_error

    lower = mean - margin
    upper = mean + margin

    table = pd.DataFrame([{
        "n": n,
        "mean": mean,
        "sample_sd": std,
        "standard_error": standard_error,
        "lower_95": lower,
        "upper_95": upper,
    }])

    print("\n95 PERCENT CONFIDENCE INTERVAL")
    print(table.to_string(index=False))

    return [
        "### 95 percent confidence interval",
        "",
        "Formula: mean +/- 1.96 * sample SD / sqrt(n).",
        "",
        markdown_table(table),
        "",
        "If the sampling procedure were repeated many "
        "times under the same assumptions, approximately "
        "95 percent of intervals constructed this way "
        "would contain the true population mean.",
        "",
    ]


def main():
    np.random.seed(SEED)

    train = pd.read_csv(
        DATA_DIR / "train_imputed.csv",
        keep_default_na=False,
        na_values=[""],
    )

    assert len(train) == 9568
    assert train.isna().sum().sum() == 0

    print("PART A TASKS 7-8")
    print("Training rows:", len(train))

    lines = exploratory_analysis(train)

    lines.extend(data_quality_analysis())

    weather_lines, both_normal = weather_test(train)

    lines.extend(weather_lines)
    lines.extend(city_test(train, both_normal))
    lines.extend(payment_test(train))
    lines.extend(confidence_interval(train))

    existing = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    existing = existing.split(
        "## Task 7 - Exploratory analysis"
    )[0].rstrip()

    existing = existing.replace(
        "Exploratory analysis and hypothesis testing "
        "are pending.",
        "",
    ).rstrip()

    REPORT_PATH.write_text(
       (existing + "\n\n" + "\n".join(lines)).rstrip() + "\n",
       encoding="utf-8",
   )
    print("\nReport updated:", REPORT_PATH)
    print("Part A Tasks 7-8 completed successfully.")


if __name__ == "__main__":
    main()
