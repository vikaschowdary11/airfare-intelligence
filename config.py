"""Central project configuration, schema definitions, and path settings."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent

DATASET_DIR: Path = BASE_DIR / "dataset"
DATASET_PATH: Path = DATASET_DIR / "Clean_Dataset.csv"

MODELS_DIR: Path = BASE_DIR / "models"
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
TUNED_MODEL_PATH: Path = MODELS_DIR / "tuned_best_model.joblib"
TUNED_MODEL_METADATA_PATH: Path = MODELS_DIR / "tuned_model_metadata.json"

REPORTS_DIR: Path = BASE_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
MODEL_COMPARISON_PATH: Path = REPORTS_DIR / "model_comparison.csv"
PHASE4_REPORTS_DIR: Path = REPORTS_DIR / "phase4"
PHASE4_FIGURES_DIR: Path = FIGURES_DIR / "phase4"
PHASE5_REPORTS_DIR: Path = REPORTS_DIR / "phase5"
PHASE5_FIGURES_DIR: Path = FIGURES_DIR / "phase5"

FRONTEND_DIR: Path = BASE_DIR / "frontend"

# Reproducibility and split configuration
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# Verified schema from dataset/Clean_Dataset.csv
TARGET_COLUMN: str = "price"
INDEX_COLUMNS: list[str] = ["Unnamed: 0"]
HIGH_CARDINALITY_ID_COLUMNS: list[str] = ["flight"]

CATEGORICAL_NOMINAL_COLUMNS: list[str] = [
    "airline",
    "source_city",
    "departure_time",
    "arrival_time",
    "destination_city",
]

ORDINAL_COLUMNS: list[str] = ["stops", "class"]
STOPS_ORDER: list[str] = ["zero", "one", "two_or_more"]
CLASS_ORDER: list[str] = ["Economy", "Business"]

NUMERIC_COLUMNS: list[str] = ["duration", "days_left"]

BASE_FEATURE_COLUMNS: list[str] = (
    CATEGORICAL_NOMINAL_COLUMNS + ORDINAL_COLUMNS + NUMERIC_COLUMNS
)
