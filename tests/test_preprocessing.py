"""Unit tests for src/preprocessing.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import (
    BASE_FEATURE_COLUMNS,
    CATEGORICAL_NOMINAL_COLUMNS,
    CLASS_ORDER,
    NUMERIC_COLUMNS,
    ORDINAL_COLUMNS,
    STOPS_ORDER,
)
from src.preprocessing import (
    build_preprocessor,
    clean_raw_dataframe,
    make_price_binned_cv_splits,
    make_price_bins,
    split_features_target,
    split_train_test,
)


def _sample_raw_df(n_rows: int = 40) -> pd.DataFrame:
    """Create a deterministic synthetic raw DataFrame matching Clean_Dataset.csv schema."""
    rng = np.random.default_rng(42)
    airlines = ["Vistara", "Air_India", "Indigo", "GO_FIRST", "AirAsia", "SpiceJet"]
    cities = ["Delhi", "Mumbai", "Bangalore", "Kolkata", "Hyderabad", "Chennai"]
    times = ["Early_Morning", "Morning", "Afternoon", "Evening", "Night", "Late_Night"]
    stops = ["zero", "one", "two_or_more"]
    classes = ["Economy", "Business"]

    rows = []
    for i in range(n_rows):
        src = cities[i % len(cities)]
        dst = cities[(i + 1) % len(cities)]
        cls = classes[i % 2]
        base_price = 50000 if cls == "Business" else 5500
        rows.append(
            {
                "Unnamed: 0": i,
                "airline": f" {airlines[i % len(airlines)]} ",
                "flight": f"UK-{100 + i}",
                "source_city": src,
                "departure_time": times[i % len(times)],
                "stops": stops[i % len(stops)],
                "arrival_time": times[(i + 2) % len(times)],
                "destination_city": dst,
                "class": cls,
                "duration": round(float(rng.uniform(1.5, 20.0)), 2),
                "days_left": int((i % 45) + 1),
                "price": int(base_price + i * 150),
            }
        )
    return pd.DataFrame(rows)


def test_clean_raw_dataframe_drops_index_and_flight_and_strips_strings() -> None:
    raw = _sample_raw_df(10)
    cleaned = clean_raw_dataframe(raw, drop_flight=True, require_target=True)
    assert "Unnamed: 0" not in cleaned.columns
    assert "flight" not in cleaned.columns
    assert set(cleaned.columns) == set(BASE_FEATURE_COLUMNS + ["price"])
    assert all(not val.startswith(" ") and not val.endswith(" ") for val in cleaned["airline"])


def test_clean_raw_dataframe_deduplicates_before_dropping_flight() -> None:
    base_row = {
        "Unnamed: 0": 0,
        "airline": "Vistara",
        "flight": "UK-706",
        "source_city": "Delhi",
        "departure_time": "Morning",
        "stops": "zero",
        "arrival_time": "Afternoon",
        "destination_city": "Mumbai",
        "class": "Economy",
        "duration": 2.25,
        "days_left": 7,
        "price": 6000,
    }
    # Distinct flight code UK-720 with identical remaining fields must NOT be dropped;
    # exact duplicate of UK-706 (except Unnamed: 0) MUST be dropped.
    df = pd.DataFrame(
        [
            base_row,
            {**base_row, "Unnamed: 0": 1},  # true duplicate record
            {**base_row, "Unnamed: 0": 2, "flight": "UK-720"},  # distinct flight listing
        ]
    )
    cleaned = clean_raw_dataframe(df, drop_flight=True, require_target=True)
    assert len(cleaned) == 2


def test_clean_raw_dataframe_inference_mode_and_missing_col_error() -> None:
    raw_no_target = _sample_raw_df(4).drop(columns=["price"])
    cleaned = clean_raw_dataframe(raw_no_target, drop_flight=True, require_target=False)
    assert len(cleaned) == 4
    assert "price" not in cleaned.columns

    incomplete = raw_no_target.drop(columns=["days_left"])
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_raw_dataframe(incomplete, require_target=False)


def test_split_train_test_reproducibility_and_stratification() -> None:
    cleaned = clean_raw_dataframe(_sample_raw_df(60))
    X_tr1, X_te1, y_tr1, y_te1 = split_train_test(cleaned, test_size=0.2, random_state=42, stratify_by="price_bins")
    X_tr2, X_te2, y_tr2, y_te2 = split_train_test(cleaned, test_size=0.2, random_state=42, stratify_by="price_bins")

    assert len(X_tr1) == 48
    assert len(X_te1) == 12
    assert set(X_tr1.index).isdisjoint(set(X_te1.index))
    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    pd.testing.assert_frame_equal(X_te1, X_te2)
    pd.testing.assert_series_equal(y_tr1, y_tr2)
    pd.testing.assert_series_equal(y_te1, y_te2)

    X_tr_cls, X_te_cls, _, _ = split_train_test(cleaned, test_size=0.2, random_state=42, stratify_by="class")
    assert pytest.approx(0.5, abs=0.05) == (X_te_cls["class"] == "Business").mean()

    with pytest.raises(ValueError, match="Unsupported stratify_by mode"):
        split_train_test(cleaned, stratify_by="invalid_mode")


def test_make_price_binned_cv_splits_disjoint_and_reproducible() -> None:
    cleaned = clean_raw_dataframe(_sample_raw_df(50))
    X, y = split_features_target(cleaned)
    bins = make_price_bins(y, n_bins=5)
    assert bins.nunique() == 5

    splits_a = make_price_binned_cv_splits(X, y, n_splits=3, n_bins=5, random_state=42)
    splits_b = make_price_binned_cv_splits(X, y, n_splits=3, n_bins=5, random_state=42)
    assert len(splits_a) == 3
    for (tr_a, val_a), (tr_b, val_b) in zip(splits_a, splits_b):
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(val_a, val_b)
        assert set(tr_a).isdisjoint(set(val_a))


def test_preprocessor_encoding_imputation_unknowns_and_no_leakage() -> None:
    cleaned = clean_raw_dataframe(_sample_raw_df(30))
    X_train, X_test, _, _ = split_train_test(cleaned, test_size=0.2, random_state=42)

    preprocessor = build_preprocessor(
        numeric_features=NUMERIC_COLUMNS,
        nominal_features=CATEGORICAL_NOMINAL_COLUMNS,
        ordinal_features=ORDINAL_COLUMNS,
        ordinal_categories=(STOPS_ORDER, CLASS_ORDER),
    )
    X_train_t = preprocessor.fit_transform(X_train)
    feature_names = list(preprocessor.get_feature_names_out())

    assert X_train_t.shape[0] == len(X_train)
    assert X_train_t.shape[1] == len(feature_names)
    assert not np.isnan(X_train_t).any()

    # Verify exact ordinal order: stops zero<one<two_or_more -> 0,1,2 and class Economy<Business -> 0,1
    stops_idx = feature_names.index("stops")
    class_idx = feature_names.index("class")
    ord_probe = X_train.iloc[:3].copy()
    ord_probe["stops"] = ["zero", "one", "two_or_more"]
    ord_probe["class"] = ["Economy", "Business", "Economy"]
    ord_t = preprocessor.transform(ord_probe)
    assert list(ord_t[:, stops_idx]) == [0.0, 1.0, 2.0]
    assert list(ord_t[:, class_idx]) == [0.0, 1.0, 0.0]

    # Verify missing values & unseen categories in test rows are handled without test leakage
    train_median_duration = float(X_train["duration"].median())
    dur_scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    dur_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    assert dur_imputer.statistics_[0] == pytest.approx(train_median_duration)

    dirty_test = X_test.iloc[:2].copy()
    dirty_test.iloc[0, dirty_test.columns.get_loc("duration")] = np.nan
    dirty_test.iloc[0, dirty_test.columns.get_loc("airline")] = "NewUnseenCarrier"
    dirty_test.iloc[1, dirty_test.columns.get_loc("stops")] = "unseen_stops"
    dirty_t = preprocessor.transform(dirty_test)

    assert dirty_t.shape == (2, len(feature_names))
    assert not np.isnan(dirty_t).any()
    # Missing test duration was imputed using TRAIN median, then scaled with TRAIN scaler
    expected_scaled_median = (train_median_duration - dur_scaler.mean_[0]) / dur_scaler.scale_[0]
    dur_idx = feature_names.index("duration")
    assert dirty_t[0, dur_idx] == pytest.approx(expected_scaled_median)
    # Unknown ordinal stops mapped to unknown_value=-1
    assert dirty_t[1, stops_idx] == -1.0
