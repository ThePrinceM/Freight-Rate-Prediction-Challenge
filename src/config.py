from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "reports"
SCORER_DIR = ROOT_DIR / "scorer_results"

TRAIN_FILE = DATA_DIR / "train_test.csv"
VALIDATION_FILE = DATA_DIR / "validation.csv"
DECEMBER_FILE = DATA_DIR / "december_chart_inputs.csv"

VALIDATION_PREDICTIONS_FILE = (
    OUTPUT_DIR / "validation_predictions.csv"
)

DECEMBER_PREDICTIONS_FILE = (
    OUTPUT_DIR / "december_predictions.csv"
)

TARGET = "posted_rate"
ID_COLUMN = "load_id"
DATE_COLUMN = "date"

RANDOM_STATE = 42