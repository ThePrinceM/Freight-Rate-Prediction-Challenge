from __future__ import annotations

import pandas as pd

from src.config import (
    TRAIN_FILE,
    VALIDATION_FILE,
    DECEMBER_FILE,
    REPORT_DIR,
)


def print_section(title: str) -> None:
    """Print a readable section heading."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def summarize_dataset(
    df: pd.DataFrame,
    name: str,
) -> None:
    """Print basic dataset information."""

    print_section(f"{name} OVERVIEW")

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\nColumns:")
    for column in df.columns:
        print(f"  - {column}: {df[column].dtype}")

    if "date" in df.columns:
        print(
            f"\nDate range: "
            f"{df['date'].min().date()} "
            f"to "
            f"{df['date'].max().date()}"
        )


def summarize_missing_values(
    df: pd.DataFrame,
    name: str,
) -> pd.DataFrame:
    """Calculate and print missing-value summary."""

    missing_count = df.isna().sum()

    missing_summary = pd.DataFrame(
        {
            "column": missing_count.index,
            "missing_count": missing_count.values,
        }
    )

    missing_summary["missing_pct"] = (
        missing_summary["missing_count"]
        / len(df)
        * 100
    )

    missing_summary = missing_summary[
        missing_summary["missing_count"] > 0
    ].sort_values(
        "missing_count",
        ascending=False,
    )

    print_section(f"{name} MISSING VALUES")

    if missing_summary.empty:
        print("No missing values found.")
    else:
        print(
            missing_summary.to_string(
                index=False,
                formatters={
                    "missing_pct": "{:.2f}".format,
                },
            )
        )

    return missing_summary


def summarize_categories(
    df: pd.DataFrame,
    name: str,
) -> None:
    """Print categorical-cardinality information."""

    print_section(f"{name} CATEGORICAL FEATURES")

    categorical_columns = [
        "pickup",
        "delivery",
        "equipment",
    ]

    for column in categorical_columns:
        if column not in df.columns:
            continue

        print(
            f"{column}: "
            f"{df[column].nunique(dropna=True):,} "
            f"unique values"
        )

        print(
            "  Top values:"
        )

        print(
            df[column]
            .value_counts(dropna=False)
            .head(10)
            .to_string()
        )

        print()


def summarize_numeric(
    df: pd.DataFrame,
    name: str,
) -> None:
    """Print numerical descriptive statistics."""

    print_section(f"{name} NUMERICAL SUMMARY")

    numeric_columns = [
        column
        for column in [
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
            "distance",
            "weight",
            "market_index",
            "quote_signal",
            "posted_rate",
        ]
        if column in df.columns
    ]

    if not numeric_columns:
        print("No expected numerical columns found.")
        return

    summary = df[numeric_columns].describe().T

    print(
        summary[
            [
                "count",
                "mean",
                "std",
                "min",
                "25%",
                "50%",
                "75%",
                "max",
            ]
        ].to_string()
    )


def summarize_data_quality(
    df: pd.DataFrame,
    name: str,
) -> pd.DataFrame:
    """Identify domain-invalid values relevant to this assessment."""

    print_section(f"{name} DATA QUALITY CHECKS")

    results = []

    if "weight" in df.columns:
        negative_weight_count = int(
            (df["weight"] < 0).sum()
        )

        print(
            f"Negative weight values: "
            f"{negative_weight_count:,}"
        )

        results.append(
            {
                "issue": "negative_weight",
                "count": negative_weight_count,
            }
        )

    if "distance" in df.columns:
        non_positive_distance_count = int(
            (df["distance"] <= 0).sum()
        )

        print(
            f"Non-positive distance values: "
            f"{non_positive_distance_count:,}"
        )

        results.append(
            {
                "issue": "non_positive_distance",
                "count": non_positive_distance_count,
            }
        )

    if "market_index" in df.columns:
        market_index_missing = int(
            df["market_index"].isna().sum()
        )

        print(
            f"Missing market_index values: "
            f"{market_index_missing:,}"
        )

    if "quote_signal" in df.columns:
        quote_signal_missing = int(
            df["quote_signal"].isna().sum()
        )

        print(
            f"Missing quote_signal values: "
            f"{quote_signal_missing:,}"
        )

    return pd.DataFrame(results)


def summarize_target(
    df: pd.DataFrame,
) -> None:
    """Print target statistics."""

    if "posted_rate" not in df.columns:
        return

    print_section("TARGET: posted_rate")

    target = df["posted_rate"]

    print(f"Count:  {target.count():,}")
    print(f"Mean:   {target.mean():,.2f}")
    print(f"Median: {target.median():,.2f}")
    print(f"Std:    {target.std():,.2f}")
    print(f"Min:    {target.min():,.2f}")
    print(f"Max:    {target.max():,.2f}")


def summarize_monthly_target(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize target behavior by month."""

    if "posted_rate" not in df.columns:
        return pd.DataFrame()

    monthly = (
        df.assign(month=df["date"].dt.to_period("M"))
        .groupby("month")["posted_rate"]
        .agg(
            count="count",
            mean="mean",
            median="median",
            std="std",
        )
        .reset_index()
    )

    print_section("MONTHLY TARGET SUMMARY")

    print(
        monthly.to_string(
            index=False,
            formatters={
                "mean": "{:,.2f}".format,
                "median": "{:,.2f}".format,
                "std": "{:,.2f}".format,
            },
        )
    )

    return monthly


def summarize_correlations(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate correlations with posted_rate."""

    if "posted_rate" not in df.columns:
        return pd.DataFrame()

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    correlations = (
        df[numeric_columns]
        .corr()["posted_rate"]
        .drop("posted_rate")
        .sort_values(
            key=lambda x: x.abs(),
            ascending=False,
        )
        .reset_index()
    )

    correlations.columns = [
        "feature",
        "correlation_with_posted_rate",
    ]

    print_section("CORRELATION WITH posted_rate")

    print(
        correlations.to_string(
            index=False,
            formatters={
                "correlation_with_posted_rate":
                    "{:.4f}".format,
            },
        )
    )

    return correlations


def save_summary(
    missing_summary: pd.DataFrame,
    monthly_summary: pd.DataFrame,
    correlations: pd.DataFrame,
) -> None:
    """Save the most useful EDA summaries."""

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    missing_summary.to_csv(
        REPORT_DIR / "missing_values.csv",
        index=False,
    )

    monthly_summary.to_csv(
        REPORT_DIR / "monthly_target_summary.csv",
        index=False,
    )

    correlations.to_csv(
        REPORT_DIR / "target_correlations.csv",
        index=False,
    )


def main() -> None:
    """Run the assessment-focused EDA."""

    print_section("LOADING DATA")

    train_df = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["date"],
    )

    validation_df = pd.read_csv(
        VALIDATION_FILE,
        parse_dates=["date"],
    )

    december_df = pd.read_csv(
        DECEMBER_FILE,
        parse_dates=["date"],
    )

    summarize_dataset(
        train_df,
        "TRAINING DATA",
    )

    summarize_dataset(
        validation_df,
        "VALIDATION DATA",
    )

    summarize_dataset(
        december_df,
        "DECEMBER DATA",
    )

    train_missing = summarize_missing_values(
        train_df,
        "TRAINING DATA",
    )

    summarize_missing_values(
        validation_df,
        "VALIDATION DATA",
    )

    summarize_missing_values(
        december_df,
        "DECEMBER DATA",
    )

    summarize_categories(
        train_df,
        "TRAINING DATA",
    )

    summarize_categories(
        validation_df,
        "VALIDATION DATA",
    )

    summarize_numeric(
        train_df,
        "TRAINING DATA",
    )

    summarize_target(train_df)

    quality = summarize_data_quality(
        train_df,
        "TRAINING DATA",
    )

    monthly = summarize_monthly_target(
        train_df,
    )

    correlations = summarize_correlations(
        train_df,
    )

    save_summary(
        train_missing,
        monthly,
        correlations,
    )

    # ---------------------------------------------------------
    # Check validation categories not seen during training (temporary code to check for unseen validation categories)
    # ---------------------------------------------------------

    train_pickups = set(
        train_df["pickup"].dropna().unique()
    )
    valid_pickups = set(
        validation_df["pickup"].dropna().unique()
    )

    train_deliveries = set(
        train_df["delivery"].dropna().unique()
    )
    valid_deliveries = set(
        validation_df["delivery"].dropna().unique()
    )

    unseen_pickups = sorted(
        valid_pickups - train_pickups
    )

    unseen_deliveries = sorted(
        valid_deliveries - train_deliveries
    )

    print_section("UNSEEN VALIDATION CATEGORIES")

    print(
        f"Unseen pickup locations: "
        f"{len(unseen_pickups)}"
    )
    print(unseen_pickups)

    print(
        f"\nUnseen delivery locations: "
        f"{len(unseen_deliveries)}"
    )
    print(unseen_deliveries)

    print_section("EDA COMPLETE")

    print(
        "EDA summaries saved to:",
        REPORT_DIR,
    )

    print("\nData-quality findings:")
    if quality.empty:
        print("No configured data-quality issues detected.")
    else:
        print(
            quality.to_string(
                index=False,
            )
        )


if __name__ == "__main__":
    main()