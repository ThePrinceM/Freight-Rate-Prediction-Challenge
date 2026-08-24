import pandas as pd

from src.config import TRAIN_FILE, VALIDATION_FILE, DECEMBER_FILE


def load_training_data() -> pd.DataFrame:
    return pd.read_csv(TRAIN_FILE, parse_dates=["date"])


def load_validation_data() -> pd.DataFrame:
    return pd.read_csv(VALIDATION_FILE, parse_dates=["date"])


def load_december_data() -> pd.DataFrame:
    return pd.read_csv(DECEMBER_FILE, parse_dates=["date"])


def validate_training_schema(df: pd.DataFrame) -> None:
    required_columns = {
        "load_id",
        "pickup",
        "delivery",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "equipment",
        "weight",
        "date",
        "market_index",
        "quote_signal",
        "posted_rate",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing training columns: {sorted(missing)}")