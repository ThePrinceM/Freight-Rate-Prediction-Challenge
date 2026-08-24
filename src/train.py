from __future__ import annotations
from catboost import CatBoostRegressor
from pyparsing import results
from lightgbm import LGBMRegressor

import numpy as np
import pandas as pd

from src.features import (
    build_features,
    get_feature_columns,
)

from src.config import (
    TRAIN_FILE,
    REPORT_DIR,
)
from src.evaluate import (
    regression_metrics,
    print_metrics,
)


def create_temporal_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    df = df.sort_values("date").reset_index(
        drop=True
    )

    train_mask = (
        df["date"] < pd.Timestamp("2025-09-01")
    )

    validation_mask = (
        df["date"] >= pd.Timestamp("2025-09-01")
    ) & (
        df["date"] <= pd.Timestamp("2025-10-31")
    )

    train_df = df.loc[train_mask].copy()
    validation_df = df.loc[
        validation_mask
    ].copy()

    return train_df, validation_df


def run_baseline(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> dict[str, float]:
    
    target = "posted_rate"

    baseline_value = train_df[target].median()

    predictions = np.full(
        len(validation_df),
        baseline_value,
        dtype=float,
    )

    metrics = regression_metrics(
        validation_df[target],
        predictions,
    )

    print("\nBaseline prediction:")
    print(
        f"Predicted value = "
        f"{baseline_value:.2f}"
    )

    print("\nBaseline validation metrics:")
    print_metrics(metrics)

    return metrics

def train_catboost(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> dict[str, float]:

    target = "posted_rate"

    # ---------------------------------------------------------
    # Feature engineering
    # ---------------------------------------------------------

    train_features = build_features(train_df)
    validation_features = build_features(validation_df)

    # ---------------------------------------------------------
    # Separate target from model inputs
    # ---------------------------------------------------------

    feature_columns = get_feature_columns(
        train_features,
        target_column=target,
    )

    X_train = train_features[
        feature_columns
    ].copy()

    y_train = train_features[target].copy()

    X_valid = validation_features[
        feature_columns
    ].copy()

    y_valid = validation_features[target].copy()

    # ---------------------------------------------------------
    # Categorical features
    # ---------------------------------------------------------

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
        "route",
    ]

    # Convert categorical columns explicitly to strings.
    # This also allows unseen validation categories.
    for column in categorical_features:
        X_train[column] = (
            X_train[column]
            .fillna("__MISSING__")
            .astype(str)
        )

        X_valid[column] = (
            X_valid[column]
            .fillna("__MISSING__")
            .astype(str)
        )

    # ---------------------------------------------------------
    # CatBoost model
    # ---------------------------------------------------------

    model = CatBoostRegressor(
        loss_function="MAE",
        eval_metric="MAE",
        iterations=1500,
        learning_rate=0.05,
        depth=8,
        random_seed=42,
        verbose=100,
    )

    # ---------------------------------------------------------
    # Train
    # ---------------------------------------------------------

    model.fit(
        X_train,
        y_train,
        cat_features=categorical_features,
        eval_set=(X_valid, y_valid),
        use_best_model=True,
    )

    # ---------------------------------------------------------
    # Validation prediction
    # ---------------------------------------------------------

    predictions = model.predict(X_valid)

    metrics = regression_metrics(
        y_valid,
        predictions,
    )

    print("\nCatBoost validation metrics:")
    print_metrics(metrics)

    # ---------------------------------------------------------
    # Feature importance
    # ---------------------------------------------------------

    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.get_feature_importance(),
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        REPORT_DIR / "catboost_feature_importance.csv",
        index=False,
    )

    return metrics

def train_lightgbm(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
) -> dict[str, float]:

    target = "posted_rate"

    train_features = build_features(train_df)
    validation_features = build_features(validation_df)

    feature_columns = get_feature_columns(
        train_features,
        target_column=target,
    )

    X_train = train_features[feature_columns].copy()
    y_train = train_features[target].copy()

    X_valid = validation_features[feature_columns].copy()
    y_valid = validation_features[target].copy()

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
        "route",
    ]

    # LightGBM requires categorical columns to be represented
    # consistently. Using pandas category dtype also allows
    # unseen validation categories to be represented safely.
    for column in categorical_features:
        X_train[column] = (
            X_train[column]
            .astype("category")
        )

        X_valid[column] = (
            pd.Categorical(
                X_valid[column],
                categories=X_train[column].cat.categories,
            )
        )

    model = LGBMRegressor(
        objective="regression_l1",
        n_estimators=1500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        categorical_feature=categorical_features,
    )

    predictions = model.predict(X_valid)

    metrics = regression_metrics(
        y_valid,
        predictions,
    )

    print("\nLightGBM validation metrics:")
    print_metrics(metrics)

    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    ).sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        REPORT_DIR
        / "lightgbm_feature_importance.csv",
        index=False,
    )

    return metrics

def main() -> None:

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["date"],
    )

    print("=" * 70)
    print("TEMPORAL VALIDATION")
    print("=" * 70)

    train_df, validation_df = (
        create_temporal_split(df)
    )

    print(
        "\nTraining period:"
    )
    print(
        f"{train_df['date'].min().date()} "
        f"to "
        f"{train_df['date'].max().date()}"
    )

    print(
        f"Rows: {len(train_df):,}"
    )

    print(
        "\nValidation period:"
    )
    print(
        f"{validation_df['date'].min().date()} "
        f"to "
        f"{validation_df['date'].max().date()}"
    )

    print(
        f"Rows: {len(validation_df):,}"
    )

    print(
        "\nTarget leakage check:"
    )

    train_features = build_features(
        train_df
    )

    validation_features = build_features(
        validation_df
    )

    feature_columns = get_feature_columns(
        train_features,
        target_column="posted_rate",
    )

    print(
        "posted_rate in model features:",
        "posted_rate" in feature_columns,
    )

    baseline_metrics = run_baseline(
        train_features,
        validation_features,
    )
    print("\n" + "=" * 70)
    print("CATBOOST MODEL")
    print("=" * 70)

    catboost_metrics = train_catboost(
        train_df,
        validation_df,
    )

    print("\n" + "=" * 70)
    print("LIGHTGBM MODEL")
    print("=" * 70)

    lightgbm_metrics = train_lightgbm(
        train_df,
        validation_df,
    )

    results = pd.DataFrame(
        [
            {
                "model": "median_baseline",
                "validation_start": "2025-09-01",
                "validation_end": "2025-10-31",
                **baseline_metrics,
            },
            {
                "model": "catboost",
                "validation_start": "2025-09-01",
                "validation_end": "2025-10-31",
                **catboost_metrics,
            },
            {
            "model": "lightgbm",
            "validation_start": "2025-09-01",
            "validation_end": "2025-10-31",
            **lightgbm_metrics,
            },
        ]
    )

    results.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
    )

    print(
        "\nSaved:",
        REPORT_DIR / "model_comparison.csv",
    )


if __name__ == "__main__":
    main()