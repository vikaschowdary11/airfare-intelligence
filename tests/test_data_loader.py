"""Unit tests for src/data_loader.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config import DATASET_PATH
from src.data_loader import inspect_dataset, load_dataset


EXPECTED_COLUMNS = [
    "Unnamed: 0",
    "airline",
    "flight",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
    "duration",
    "days_left",
    "price",
]


def test_load_real_dataset_integrity() -> None:
    """Verify real Clean_Dataset.csv loads reproducibly with expected schema and zero nulls."""
    df_first = load_dataset(DATASET_PATH)
    df_second = load_dataset(DATASET_PATH)

    assert df_first.shape == (300153, 12)
    assert list(df_first.columns) == EXPECTED_COLUMNS
    assert pd.api.types.is_float_dtype(df_first["duration"])
    assert pd.api.types.is_integer_dtype(df_first["days_left"])
    assert pd.api.types.is_integer_dtype(df_first["price"])

    summary = inspect_dataset(df_first)
    assert summary["rows"] == 300153
    assert summary["columns"] == 12
    assert summary["duplicate_rows"] == 0
    assert all(cnt == 0 for cnt in summary["missing_values"].values())

    # Deterministic reproducible loading
    pd.testing.assert_frame_equal(df_first.head(200), df_second.head(200))


def test_load_dataset_missing_file_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_dataset(missing_path)


def test_load_dataset_empty_file_raises(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.csv"
    empty_path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty \\(0 bytes\\)"):
        load_dataset(empty_path)


def test_load_dataset_headers_only_raises(tmp_path: Path) -> None:
    headers_only = tmp_path / "headers_only.csv"
    headers_only.write_text(",".join(EXPECTED_COLUMNS) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 rows"):
        load_dataset(headers_only)


def test_inspect_dataset_reports_nulls_and_duplicates() -> None:
    sample = pd.DataFrame(
        {
            "airline": ["Vistara", "Vistara", None],
            "price": [5000, 5000, 6000],
        }
    )
    summary = inspect_dataset(sample)
    assert summary["rows"] == 3
    assert summary["columns"] == 2
    assert summary["missing_values"] == {"airline": 1, "price": 0}
    assert summary["duplicate_rows"] == 1
