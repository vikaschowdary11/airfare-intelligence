"""Deployment-ready inference wrapper for the frozen Phase 4 airfare pipeline."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config import (
    BASE_FEATURE_COLUMNS,
    CATEGORICAL_NOMINAL_COLUMNS,
    ORDINAL_COLUMNS,
    TUNED_MODEL_METADATA_PATH,
    TUNED_MODEL_PATH,
)


@lru_cache(maxsize=2)
def load_prediction_artifacts(
    model_path: str | Path = TUNED_MODEL_PATH,
    metadata_path: str | Path = TUNED_MODEL_METADATA_PATH,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load the frozen Joblib pipeline and its JSON metadata once per process."""
    resolved_model = Path(model_path)
    resolved_meta = Path(metadata_path)

    if not resolved_model.exists() or resolved_model.stat().st_size == 0:
        raise FileNotFoundError(
            f"Saved model artifact missing or empty at '{resolved_model}'."
        )
    if not resolved_meta.exists() or resolved_meta.stat().st_size == 0:
        raise FileNotFoundError(
            f"Model metadata missing or empty at '{resolved_meta}'."
        )

    pipeline = joblib.load(resolved_model)
    with resolved_meta.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    return pipeline, metadata


def validate_and_prepare_inputs(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Validate raw 9-column airfare input(s) against schema and known dataset categories."""
    if isinstance(records, Mapping):
        df = pd.DataFrame([dict(records)])
    elif isinstance(records, pd.DataFrame):
        df = records.copy()
    elif isinstance(records, Sequence) and not isinstance(records, (str, bytes)):
        if len(records) == 0:
            raise ValueError("Input sequence must contain at least one flight record.")
        df = pd.DataFrame([dict(item) for item in records])
    else:
        raise TypeError("Expected a mapping, a sequence of mappings, or a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    missing_cols = [col for col in BASE_FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input columns: {missing_cols}")

    df = df[list(BASE_FEATURE_COLUMNS)].copy()

    categorical_options: dict[str, list[str]] = metadata["input_schema"]["categorical_options"]
    string_cols = list(CATEGORICAL_NOMINAL_COLUMNS) + list(ORDINAL_COLUMNS)

    for col in string_cols:
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing/null values.")
        df[col] = df[col].astype("string").str.strip()
        if (df[col] == "").any():
            raise ValueError(f"Column '{col}' contains empty string values.")

        allowed = set(categorical_options[col])
        invalid_vals = sorted(set(df[col].tolist()) - allowed)
        if invalid_vals:
            raise ValueError(
                f"Invalid value(s) for '{col}': {invalid_vals}. Allowed: {sorted(allowed)}"
            )

    if (df["source_city"] == df["destination_city"]).any():
        raise ValueError("source_city and destination_city cannot be the same city.")

    for num_col in ("duration", "days_left"):
        if df[num_col].isna().any():
            raise ValueError(f"Numeric column '{num_col}' contains missing/null values.")
        try:
            df[num_col] = pd.to_numeric(df[num_col], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column '{num_col}' must be numeric: {exc}") from exc

        if not np.isfinite(df[num_col]).all():
            raise ValueError(f"Column '{num_col}' contains non-finite (NaN/inf) values.")

    if (df["duration"] <= 0.0).any():
        raise ValueError("duration (in hours) must be strictly positive (> 0).")
    if (df["days_left"] < 1.0).any():
        raise ValueError("days_left must be >= 1.")

    return df


def predict_airfare(
    records: Mapping[str, Any] | Sequence[Mapping[str, Any]] | pd.DataFrame,
    model_path: Path = TUNED_MODEL_PATH,
    metadata_path: Path = TUNED_MODEL_METADATA_PATH,
) -> list[dict[str, Any]]:
    """Predict airfare (INR) directly from raw 9-column input(s) via the saved pipeline."""
    pipeline, metadata = load_prediction_artifacts(str(model_path), str(metadata_path))
    input_df = validate_and_prepare_inputs(records, metadata)

    raw_preds = pipeline.predict(input_df)
    if not np.isfinite(raw_preds).all():
        raise RuntimeError("Model produced non-finite prediction output.")

    model_label = str(metadata.get("selected_configuration", "Phase 4 Tuned Random Forest"))
    estimator_class = str(metadata.get("estimator_class", type(pipeline.named_steps["regressor"]).__name__))

    results: list[dict[str, Any]] = []
    for idx, pred_val in enumerate(raw_preds):
        price_inr = float(pred_val)
        if math.isnan(price_inr) or math.isinf(price_inr):
            raise RuntimeError(f"Invalid prediction generated for row {idx}: {price_inr}")
        results.append(
            {
                "predicted_price_inr": round(price_inr, 2),
                "currency": "INR",
                "model": model_label,
                "estimator": estimator_class,
                "duration_minutes": round(float(input_df.iloc[idx]["duration"]) * 60.0, 2),
            }
        )
    return results


def predict_single_airfare(
    payload: Mapping[str, Any],
    model_path: Path = TUNED_MODEL_PATH,
    metadata_path: Path = TUNED_MODEL_METADATA_PATH,
) -> dict[str, Any]:
    """Convenience helper for single-itinerary prediction."""
    if not isinstance(payload, Mapping):
        raise TypeError("predict_single_airfare expects a single dictionary/mapping.")
    return predict_airfare(payload, model_path=model_path, metadata_path=metadata_path)[0]
