from __future__ import annotations

import numpy as np
import pandas as pd


def haversine_distance(
    lat1: pd.Series,
    lon1: pd.Series,
    lat2: pd.Series,
    lon2: pd.Series,
) -> pd.Series:
    """
    Calculate great-circle distance between two coordinates.

    Returns distance in kilometers.
    """

    lat1_rad = np.radians(lat1.astype(float))
    lon1_rad = np.radians(lon1.astype(float))
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad)
        * np.cos(lat2_rad)
        * np.sin(dlon / 2.0) ** 2
    )

    return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply deterministic feature engineering.

    Important:
    - Does not use posted_rate.
    - Uses the same transformation for train,
      validation, and December data.
    """

    data = df.copy()

    # ---------------------------------------------------------
    # Date
    # ---------------------------------------------------------

    data["date"] = pd.to_datetime(
        data["date"],
        errors="raise",
    )

    # ---------------------------------------------------------
    # Data quality: invalid weight
    # ---------------------------------------------------------

    data["weight_invalid"] = (
        data["weight"] < 0
    ).astype("int8")

    # Replace physically invalid negative weights
    # with missing values.
    data.loc[
        data["weight"] < 0,
        "weight",
    ] = np.nan

    # ---------------------------------------------------------
    # Date features
    # ---------------------------------------------------------

    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["day"] = data["date"].dt.day
    data["day_of_week"] = data["date"].dt.dayofweek
    data["day_of_year"] = data["date"].dt.dayofyear

    data["week_of_year"] = (
        data["date"]
        .dt.isocalendar()
        .week
        .astype(int)
    )

    # Cyclical month representation
    data["month_sin"] = np.sin(
        2 * np.pi * data["month"] / 12.0
    )

    data["month_cos"] = np.cos(
        2 * np.pi * data["month"] / 12.0
    )

    # Cyclical day-of-week representation
    data["dow_sin"] = np.sin(
        2 * np.pi * data["day_of_week"] / 7.0
    )

    data["dow_cos"] = np.cos(
        2 * np.pi * data["day_of_week"] / 7.0
    )

    # ---------------------------------------------------------
    # Route
    # ---------------------------------------------------------

    data["route"] = (
        data["pickup"].astype(str)
        + "__"
        + data["delivery"].astype(str)
    )

    # ---------------------------------------------------------
    # Geographic features
    # ---------------------------------------------------------

    required_geo_columns = {
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    }

    if required_geo_columns.issubset(data.columns):

        data["lat_diff"] = (
            data["delivery_lat"]
            - data["pickup_lat"]
        ).abs()

        data["lon_diff"] = (
            data["delivery_lon"]
            - data["pickup_lon"]
        ).abs()

        data["geo_distance"] = haversine_distance(
            data["pickup_lat"],
            data["pickup_lon"],
            data["delivery_lat"],
            data["delivery_lon"],
        )
    
    return data


def get_feature_columns(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> list[str]:
    """
    Return columns that should be supplied to the model.

    load_id and raw date are excluded.
    The target is excluded when provided.
    """

    excluded = {
        "load_id",
        "date",
    }

    if target_column is not None:
        excluded.add(target_column)

    return [
        column
        for column in df.columns
        if column not in excluded
    ]