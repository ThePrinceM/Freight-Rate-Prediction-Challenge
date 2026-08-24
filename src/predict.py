from __future__ import annotations

import pandas as pd
import lightgbm as lgb

from src.config import (
    VALIDATION_FILE,
    DECEMBER_FILE,
    OUTPUT_DIR,
)

from src.features import build_features


CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "route",
]


MODEL_FILE = OUTPUT_DIR / "final_lightgbm.txt"

VALIDATION_OUTPUT = (
    OUTPUT_DIR / "validation_predictions.csv"
)

DECEMBER_OUTPUT = (
    OUTPUT_DIR / "december_predictions.csv"
)


def prepare_features(
    df: pd.DataFrame,
    model,
) -> pd.DataFrame:
    """
    Apply the same feature engineering used during training
    and align the result to the exact feature schema stored
    in the trained LightGBM model.
    """

    features = build_features(df)

    # Remove columns that are never model inputs.
    features = features.drop(
        columns=["load_id", "date", "posted_rate"],
        errors="ignore",
    )

    expected_features = model.feature_name()

    missing_features = [
        column
        for column in expected_features
        if column not in features.columns
    ]

    extra_features = [
        column
        for column in features.columns
        if column not in expected_features
    ]

    if missing_features:
        print(
            "\nFeatures unavailable in prediction input "
            "and therefore treated as missing:"
        )

        for column in missing_features:
            print(f"  - {column}")

    if extra_features:
        print(
            "\nFeatures present in input but not used by model:"
        )

        for column in extra_features:
            print(f"  - {column}")

    # Add missing model features as NaN and ensure
    # exact training feature order.
    features = features.reindex(
        columns=expected_features
    )

    # Final schema check.
    if list(features.columns) != list(
        expected_features
    ):
        raise ValueError(
            "Prediction feature schema does not match "
            "the trained model."
        )

    return features


def prepare_categorical_columns(
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert categorical features to pandas category dtype.

    The categories are inferred from the prediction dataset here,
    while the trained LightGBM model handles the feature structure.
    """

    data = features.copy()

    for column in CATEGORICAL_FEATURES:
        data[column] = (
            data[column]
            .fillna("__MISSING__")
            .astype("category")
        )

    return data


def load_model():
    """Load the trained LightGBM model."""

    if not MODEL_FILE.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}"
        )

    return lgb.Booster(
        model_file=str(MODEL_FILE)
    )


def generate_validation_predictions(
    model,
) -> None:
    """Generate predictions for all validation loads."""

    validation = pd.read_csv(
        VALIDATION_FILE,
        parse_dates=["date"],
    )

    validation_features = prepare_features(
        validation,
        model,
    )

    validation_features = (
        prepare_categorical_columns(
            validation_features
        )
    )

    predictions = model.predict(
        validation_features
    )

    output = validation[
        ["load_id"]
    ].copy()

    output["predicted_rate"] = predictions

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        VALIDATION_OUTPUT,
        index=False,
    )

    print(
        f"Generated {len(output):,} validation predictions."
    )

    print(
        f"Saved: {VALIDATION_OUTPUT}"
    )

    # Basic checks before moving on.
    if len(output) != 12_000:
        raise ValueError(
            "Validation prediction file must contain "
            "exactly 12,000 rows."
        )

    if output["load_id"].isna().any():
        raise ValueError(
            "Validation predictions contain missing load_id."
        )

    if output["load_id"].duplicated().any():
        raise ValueError(
            "Validation predictions contain duplicate load_id."
        )

    if output["predicted_rate"].isna().any():
        raise ValueError(
            "Validation predictions contain missing rates."
        )

    if (output["predicted_rate"] <= 0).any():
        raise ValueError(
            "Validation predictions contain non-positive rates."
        )

    print(
        f"Prediction range: "
        f"{output['predicted_rate'].min():.2f} "
        f"to "
        f"{output['predicted_rate'].max():.2f}"
    )


def generate_december_predictions(
    model,
) -> None:
    """Generate predictions for the fixed December scenario."""

    december = pd.read_csv(
        DECEMBER_FILE,
        parse_dates=["date"],
    )

    # The input contains a placeholder predicted_rate column.
    # It must not be supplied to the model.
    december_features = december.drop(
        columns=["predicted_rate"]
    )

    december_features = prepare_features(
        december_features,
        model,
    )

    december_features = (
        prepare_categorical_columns(
            december_features
        )
    )

    predictions = model.predict(
        december_features
    )

    output = december.copy()

    output["predicted_rate"] = predictions

    output.to_csv(
        DECEMBER_OUTPUT,
        index=False,
    )

    print(
        f"Generated {len(output):,} December predictions."
    )

    print(
        f"Saved: {DECEMBER_OUTPUT}"
    )

    if len(output) != 31:
        raise ValueError(
            "December prediction file must contain exactly "
            "31 rows."
        )

    if output["date"].duplicated().any():
        raise ValueError(
            "December predictions contain duplicate dates."
        )

    if output["predicted_rate"].isna().any():
        raise ValueError(
            "December predictions contain missing rates."
        )

    if (output["predicted_rate"] <= 0).any():
        raise ValueError(
            "December predictions contain non-positive rates."
        )

    print(
        f"December prediction range: "
        f"{output['predicted_rate'].min():.2f} "
        f"to "
        f"{output['predicted_rate'].max():.2f}"
    )


def main() -> None:
    print("=" * 70)
    print("FINAL MODEL PREDICTION")
    print("=" * 70)

    model = load_model()

    print(
        f"\nLoaded model: {MODEL_FILE}"
    )

    print("\nGenerating validation predictions...")
    generate_validation_predictions(model)

    print("\nGenerating December predictions...")
    generate_december_predictions(model)

    print("\nPrediction generation complete.")


if __name__ == "__main__":
    main()