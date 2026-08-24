from __future__ import annotations

import pandas as pd

from src.config import TRAIN_FILE, REPORT_DIR
from src.evaluate import regression_metrics
from src.features import build_features, get_feature_columns

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor


CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "route",
]


SPLITS = [
    {
        "name": "august",
        "train_end": "2025-07-31",
        "valid_start": "2025-08-01",
        "valid_end": "2025-08-31",
    },
    {
        "name": "september",
        "train_end": "2025-08-31",
        "valid_start": "2025-09-01",
        "valid_end": "2025-09-30",
    },
    {
        "name": "october",
        "train_end": "2025-09-30",
        "valid_start": "2025-10-01",
        "valid_end": "2025-10-31",
    },
]


def prepare_data(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
):
    train_features = build_features(train_df)
    valid_features = build_features(valid_df)

    target = "posted_rate"

    feature_columns = get_feature_columns(
        train_features,
        target_column=target,
    )

    X_train = train_features[feature_columns].copy()
    y_train = train_features[target].copy()

    X_valid = valid_features[feature_columns].copy()
    y_valid = valid_features[target].copy()

    return (
        X_train,
        y_train,
        X_valid,
        y_valid,
        feature_columns,
    )


def prepare_categories(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
):
    for column in CATEGORICAL_FEATURES:
        X_train[column] = (
            X_train[column]
            .fillna("__MISSING__")
            .astype("category")
        )

        categories = X_train[column].cat.categories

        X_valid[column] = pd.Categorical(
            X_valid[column]
            .fillna("__MISSING__")
            .astype(str),
            categories=categories,
        )

    return X_train, X_valid


def train_catboost_model(
    X_train,
    y_train,
    X_valid,
    y_valid,
):
    model = CatBoostRegressor(
        loss_function="MAE",
        iterations=725,
        learning_rate=0.05,
        depth=8,
        random_seed=42,
        verbose=False,
    )

    # CatBoost expects categorical columns as strings.
    X_train = X_train.copy()
    X_valid = X_valid.copy()

    for column in CATEGORICAL_FEATURES:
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

    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL_FEATURES,
    )

    return model.predict(X_valid)


def train_lightgbm_model(
    X_train,
    y_train,
    X_valid,
    y_valid,
):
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
        verbosity=-1,
    )

    model.fit(
        X_train,
        y_train,
        categorical_feature=CATEGORICAL_FEATURES,
    )

    return model.predict(X_valid)


def main():
    df = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["date"],
    )

    results = []

    for split in SPLITS:
        print("\n" + "=" * 70)
        print(f"ROLLING SPLIT: {split['name'].upper()}")
        print("=" * 70)

        train_mask = (
            df["date"]
            <= pd.Timestamp(split["train_end"])
        )

        valid_mask = (
            (df["date"] >= pd.Timestamp(split["valid_start"]))
            & (df["date"] <= pd.Timestamp(split["valid_end"]))
        )

        train_df = df.loc[train_mask].copy()
        valid_df = df.loc[valid_mask].copy()

        print(
            f"Training: "
            f"{train_df['date'].min().date()} "
            f"to "
            f"{train_df['date'].max().date()} "
            f"({len(train_df):,} rows)"
        )

        print(
            f"Validation: "
            f"{valid_df['date'].min().date()} "
            f"to "
            f"{valid_df['date'].max().date()} "
            f"({len(valid_df):,} rows)"
        )

        (
            X_train,
            y_train,
            X_valid,
            y_valid,
            _,
        ) = prepare_data(
            train_df,
            valid_df,
        )

        # LightGBM
        X_train_lgb = X_train.copy()
        X_valid_lgb = X_valid.copy()

        X_train_lgb, X_valid_lgb = prepare_categories(
            X_train_lgb,
            X_valid_lgb,
        )

        lgb_predictions = train_lightgbm_model(
            X_train_lgb,
            y_train,
            X_valid_lgb,
            y_valid,
        )

        lgb_metrics = regression_metrics(
            y_valid,
            lgb_predictions,
        )

        print(
            "\nLightGBM:"
        )
        print(
            f"MAE  : {lgb_metrics['mae']:.4f}"
        )
        print(
            f"RMSE : {lgb_metrics['rmse']:.4f}"
        )
        print(
            f"R2   : {lgb_metrics['r2']:.4f}"
        )

        results.append(
            {
                "split": split["name"],
                "model": "lightgbm",
                **lgb_metrics,
            }
        )

        # CatBoost
        cb_predictions = train_catboost_model(
            X_train.copy(),
            y_train,
            X_valid.copy(),
            y_valid,
        )

        cb_metrics = regression_metrics(
            y_valid,
            cb_predictions,
        )

        print(
            "\nCatBoost:"
        )
        print(
            f"MAE  : {cb_metrics['mae']:.4f}"
        )
        print(
            f"RMSE : {cb_metrics['rmse']:.4f}"
        )
        print(
            f"R2   : {cb_metrics['r2']:.4f}"
        )

        results.append(
            {
                "split": split["name"],
                "model": "catboost",
                **cb_metrics,
            }
        )

    results_df = pd.DataFrame(results)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        REPORT_DIR / "rolling_validation.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("ROLLING VALIDATION SUMMARY")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    print("\nSaved:")
    print(
        REPORT_DIR
        / "rolling_validation.csv"
    )

    summary = (
        results_df
        .groupby("model")[["mae", "rmse", "r2"]]
        .mean()
        .reset_index()
    )

    print("\n" + "=" * 70)
    print("AVERAGE ROLLING VALIDATION")
    print("=" * 70)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    summary.to_csv(
        REPORT_DIR / "rolling_validation_summary.csv",
        index=False,
    )


if __name__ == "__main__":
    main()