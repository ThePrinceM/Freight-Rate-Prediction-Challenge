from __future__ import annotations

import pandas as pd
from lightgbm import LGBMRegressor

from src.config import (
    TRAIN_FILE,
    OUTPUT_DIR,
)
from src.features import (
    build_features,
    get_feature_columns,
)


CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "route",
]


def prepare_training_data(
    df: pd.DataFrame,
):
    features = build_features(df)

    target = "posted_rate"

    feature_columns = get_feature_columns(
        features,
        target_column=target,
    )

    X = features[feature_columns].copy()
    y = features[target].copy()

    for column in CATEGORICAL_FEATURES:
        X[column] = (
            X[column]
            .fillna("__MISSING__")
            .astype("category")
        )

    return X, y, feature_columns


def train_final_model():
    df = pd.read_csv(
        TRAIN_FILE,
        parse_dates=["date"],
    )

    X, y, feature_columns = (
        prepare_training_data(df)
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
        verbosity=-1,
    )

    model.fit(
        X,
        y,
        categorical_feature=CATEGORICAL_FEATURES,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.booster_.save_model(
        str(
            OUTPUT_DIR
            / "final_lightgbm.txt"
        )
    )

    print(
        "Final LightGBM model trained on:",
        f"{len(df):,} rows",
    )

    print(
        "Saved:",
        OUTPUT_DIR
        / "final_lightgbm.txt",
    )


if __name__ == "__main__":
    train_final_model()