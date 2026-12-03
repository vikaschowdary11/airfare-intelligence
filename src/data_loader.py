from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import DATASET_PATH


def load_dataset(filepath: Path | str = DATASET_PATH) -> pd.DataFrame:
    """Load the airfare dataset CSV after verifying existence and non-empty content."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'. "
            "Download Clean_Dataset.csv from "
            "https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction "
            "and place it in the dataset/ directory."
        )
    if path.stat().st_size == 0:
        raise ValueError(
            f"Dataset file at '{path}' is empty (0 bytes). "
            "Replace it with the actual Clean_Dataset.csv from Kaggle before proceeding."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset file at '{path}' contains headers but 0 rows.")
    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return observed structural metadata for a loaded DataFrame."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }


if __name__ == "__main__":
    dataframe = load_dataset()
    summary = inspect_dataset(dataframe)
    print(f"Loaded dataset: {summary['rows']} rows x {summary['columns']} columns")
    print("Columns:", summary["column_names"])
    print("Dtypes:", summary["dtypes"])
    print("Missing values:", summary["missing_values"])
    print("Duplicate rows:", summary["duplicate_rows"])
