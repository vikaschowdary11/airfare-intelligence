"""Stateless, leak-free domain feature engineering for airfare price estimation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from config import (
    BASE_FEATURE_COLUMNS,
    CATEGORICAL_NOMINAL_COLUMNS,
    CLASS_ORDER,
    NUMERIC_COLUMNS,
    ORDINAL_COLUMNS,
    STOPS_ORDER,
)
from src.preprocessing import build_preprocessor

STOPS_TO_NUM: dict[str, int] = {"zero": 0, "one": 1, "two_or_more": 2}

OPTIONAL_ENGINEERED_NOMINAL: tuple[str, ...] = ("route", "airline_class")
OPTIONAL_ENGINEERED_NUMERIC: tuple[str, ...] = (
    "is_nonstop",
    "is_last_minute",
    "days_left_inv",
    "duration_per_stop",
)
ALL_ENGINEERED_OPTIONS: tuple[str, ...] = (
    OPTIONAL_ENGINEERED_NOMINAL + OPTIONAL_ENGINEERED_NUMERIC
)

ENGINEERED_NOMINAL_COLUMNS: list[str] = list(CATEGORICAL_NOMINAL_COLUMNS) + list(
    OPTIONAL_ENGINEERED_NOMINAL
)
ENGINEERED_NUMERIC_COLUMNS: list[str] = list(NUMERIC_COLUMNS) + list(
    OPTIONAL_ENGINEERED_NUMERIC
)
ENGINEERED_FEATURE_COLUMNS: list[str] = (
    ENGINEERED_NOMINAL_COLUMNS + list(ORDINAL_COLUMNS) + ENGINEERED_NUMERIC_COLUMNS
)


def resolve_feature_columns(
    convert_duration_to_minutes: bool = False,
    enabled_engineered_features: Sequence[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """Return active (nominal, ordinal, numeric) column lists for a configuration."""
    active_extra = (
        set(ALL_ENGINEERED_OPTIONS)
        if enabled_engineered_features is None
        else set(enabled_engineered_features)
    )
    unknown = active_extra - set(ALL_ENGINEERED_OPTIONS)
    if unknown:
        raise ValueError(f"Unknown engineered features requested: {sorted(unknown)}")

    nominal = list(CATEGORICAL_NOMINAL_COLUMNS) + [
        col for col in OPTIONAL_ENGINEERED_NOMINAL if col in active_extra
    ]
    base_num = [
        "duration_minutes" if (col == "duration" and convert_duration_to_minutes) else col
        for col in NUMERIC_COLUMNS
    ]
    numeric = base_num + [
        col for col in OPTIONAL_ENGINEERED_NUMERIC if col in active_extra
    ]
    return nominal, list(ORDINAL_COLUMNS), numeric


class AirfareFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic, row-wise airfare features without target or cross-row leakage.

    Parameters
    ----------
    convert_duration_to_minutes:
        When True, converts ``duration`` (decimal hours in Clean_Dataset.csv) into
        ``duration_minutes = duration * 60`` prior to feature engineering.
    last_minute_threshold:
        Booking-window cutoff (in ``days_left``) for ``is_last_minute``.
    enabled_engineered_features:
        Subset of optional engineered features to generate; ``None`` enables all six.
    """

    def __init__(
        self,
        convert_duration_to_minutes: bool = False,
        last_minute_threshold: int = 5,
        enabled_engineered_features: Sequence[str] | None = None,
    ) -> None:
        self.convert_duration_to_minutes = convert_duration_to_minutes
        self.last_minute_threshold = last_minute_threshold
        self.enabled_engineered_features = enabled_engineered_features

    def _active_columns(self) -> tuple[list[str], list[str], list[str], list[str]]:
        convert_mins = getattr(self, "convert_duration_to_minutes", False)
        enabled = getattr(self, "enabled_engineered_features", None)
        nominal, ordinal, numeric = resolve_feature_columns(
            convert_duration_to_minutes=convert_mins,
            enabled_engineered_features=enabled,
        )
        return nominal, ordinal, numeric, nominal + ordinal + numeric

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "AirfareFeatureEngineer":
        self._validate_columns(X)
        self._active_columns()
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = len(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_columns(X)
        df = X.copy()

        convert_mins = getattr(self, "convert_duration_to_minutes", False)
        threshold = getattr(self, "last_minute_threshold", 5)
        _, _, _, output_cols = self._active_columns()
        active_set = set(output_cols)

        source = df["source_city"].astype("string").str.strip()
        dest = df["destination_city"].astype("string").str.strip()
        airline = df["airline"].astype("string").str.strip()
        cabin = df["class"].astype("string").str.strip()
        stops = df["stops"].astype("string").str.strip()

        duration_hours = pd.to_numeric(df["duration"], errors="raise").astype(float)
        days_left = pd.to_numeric(df["days_left"], errors="raise").astype(float)

        if convert_mins:
            duration_value = np.round(duration_hours * 60.0, 2)
            df["duration_minutes"] = duration_value
        else:
            duration_value = duration_hours

        invalid_stops = stops.dropna()[~stops.dropna().isin(STOPS_TO_NUM)]
        if not invalid_stops.empty:
            raise ValueError(
                f"Unexpected stops category values: {sorted(invalid_stops.unique().tolist())}"
            )
        stops_num = stops.map(STOPS_TO_NUM).astype(float)

        if "route" in active_set:
            df["route"] = source + "->" + dest
        if "airline_class" in active_set:
            df["airline_class"] = airline + "_" + cabin
        if "is_nonstop" in active_set:
            df["is_nonstop"] = np.where(
                stops.isna(), np.nan, (stops == "zero").fillna(False).astype(float)
            )
        if "is_last_minute" in active_set:
            df["is_last_minute"] = np.where(
                days_left.isna(), np.nan, (days_left <= threshold).astype(float)
            )
        if "days_left_inv" in active_set:
            df["days_left_inv"] = 1.0 / np.maximum(days_left, 1.0)
        if "duration_per_stop" in active_set:
            df["duration_per_stop"] = duration_value / (stops_num + 1.0)

        return df[output_cols]

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        _, _, _, output_cols = self._active_columns()
        return np.asarray(output_cols, dtype=object)

    @staticmethod
    def _validate_columns(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AirfareFeatureEngineer expects a pandas DataFrame input.")
        missing = [col for col in BASE_FEATURE_COLUMNS if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required base feature columns: {missing}")


def build_feature_and_preprocessing_steps(
    convert_duration_to_minutes: bool = False,
    last_minute_threshold: int = 5,
    enabled_engineered_features: Sequence[str] | None = None,
) -> list[tuple[str, object]]:
    """Return identical feature engineering + ColumnTransformer steps for train & inference."""
    nominal, ordinal, numeric = resolve_feature_columns(
        convert_duration_to_minutes=convert_duration_to_minutes,
        enabled_engineered_features=enabled_engineered_features,
    )
    preprocessor = build_preprocessor(
        numeric_features=numeric,
        nominal_features=nominal,
        ordinal_features=ordinal,
        ordinal_categories=(STOPS_ORDER, CLASS_ORDER),
    )
    return [
        (
            "feature_engineering",
            AirfareFeatureEngineer(
                convert_duration_to_minutes=convert_duration_to_minutes,
                last_minute_threshold=last_minute_threshold,
                enabled_engineered_features=enabled_engineered_features,
            ),
        ),
        ("preprocessor", preprocessor),
    ]
