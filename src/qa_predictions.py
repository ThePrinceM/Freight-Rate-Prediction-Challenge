from __future__ import annotations

import pandas as pd

from src.config import (
    VALIDATION_FILE,
    VALIDATION_PREDICTIONS_FILE,
    DECEMBER_PREDICTIONS_FILE,
)


def main() -> None:
    validation = pd.read_csv(VALIDATION_FILE)
    predictions = pd.read_csv(
        VALIDATION_PREDICTIONS_FILE
    )
    december = pd.read_csv(
        DECEMBER_PREDICTIONS_FILE
    )

    print("=" * 70)
    print("FINAL PREDICTION QA")
    print("=" * 70)

    # ---------------------------------------------------------
    # Validation predictions
    # ---------------------------------------------------------

    print("\nValidation predictions:")
    print(f"Rows: {len(predictions):,}")

    expected_ids = validation["load_id"].tolist()
    actual_ids = predictions["load_id"].tolist()

    print(
        "IDs match validation order:",
        expected_ids == actual_ids,
    )

    print(
        "Duplicate IDs:",
        predictions["load_id"].duplicated().sum(),
    )

    print(
        "Missing predicted rates:",
        predictions["predicted_rate"].isna().sum(),
    )

    print(
        "Non-positive predictions:",
        (predictions["predicted_rate"] <= 0).sum(),
    )

    print(
        "Prediction statistics:"
    )

    print(
        predictions["predicted_rate"]
        .describe()
        .to_string()
    )

    # ---------------------------------------------------------
    # December predictions
    # ---------------------------------------------------------

    december["date"] = pd.to_datetime(
        december["date"]
    )

    print("\nDecember predictions:")
    print(f"Rows: {len(december):,}")

    print(
        "Date range:",
        december["date"].min().date(),
        "to",
        december["date"].max().date(),
    )

    print(
        "Duplicate dates:",
        december["date"].duplicated().sum(),
    )

    print(
        "Missing predictions:",
        december["predicted_rate"].isna().sum(),
    )

    print(
        "Non-positive predictions:",
        (december["predicted_rate"] <= 0).sum(),
    )

    print(
        "December prediction statistics:"
    )

    print(
        december["predicted_rate"]
        .describe()
        .to_string()
    )

    print("\nDecember predictions:")
    print(
        december[
            ["date", "predicted_rate"]
        ].to_string(index=False)
    )

    print("\nQA COMPLETE")


if __name__ == "__main__":
    main()