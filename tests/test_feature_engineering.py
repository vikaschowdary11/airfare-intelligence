"""Unit tests for src/feature_engineering.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    AirfareFeatureEngineer,
    build_feature_and_preprocessing_steps,
    resolve_feature_columns,
)


def _base_df(**overrides) -> pd.DataFrame:
    row = {
        "airline": "Vistara",
        "source_city": "Delhi",
        "departure_time": "Morning",
        "stops": "zero",
        "arrival_time": "Afternoon",
        "destination_city": "Mumbai",
        "class": "Economy",
        "duration": 2.25,
        "days_left": 7,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_duration_minutes_and_duration_per_stop_calculations() -> None:
    df = pd.concat(
        [
            _base_df(stops="zero", duration=2.25),
            _base_df(stops="one", duration=6.5),
            _base_df(stops="two_or_more", duration=15.0),
        ],
        ignore_index=True,
    )
    fe = AirfareFeatureEngineer(convert_duration_to_minutes=True, last_minute_threshold=7)
    out = fe.fit_transform(df)

    assert list(out["duration_minutes"]) == [135.0, 390.0, 900.0]
    assert list(out["duration_per_stop"]) == [135.0, 195.0, 300.0]
    assert list(out["is_nonstop"]) == [1, 0, 0]
    assert list(out["airline_class"]) == ["Vistara_Economy", "Vistara_Economy", "Vistara_Economy"]
    assert list(out.columns) == list(fe.get_feature_names_out())


def test_last_minute_threshold_boundaries_and_inverse_days_left() -> None:
    df = pd.concat(
        [
            _base_df(days_left=1),
            _base_df(days_left=7),
            _base_df(days_left=8),
            _base_df(days_left=40),
        ],
        ignore_index=True,
    )
    fe = AirfareFeatureEngineer(convert_duration_to_minutes=True, last_minute_threshold=7)
    out = fe.fit_transform(df)

    assert list(out["is_last_minute"]) == [1, 1, 0, 0]
    assert list(out["days_left_inv"]) == pytest.approx([1.0, 1.0 / 7.0, 1.0 / 8.0, 1.0 / 40.0])


def test_zero_duration_missing_values_and_invalid_stops() -> None:
    # Zero duration converts cleanly inside FE (input validation rejects <= 0 at API/predict layer)
    zero_dur_fe = AirfareFeatureEngineer(convert_duration_to_minutes=True).fit_transform(
        _base_df(duration=0.0, stops="zero")
    )
    assert zero_dur_fe.iloc[0]["duration_minutes"] == 0.0
    assert zero_dur_fe.iloc[0]["duration_per_stop"] == 0.0

    # Invalid stops string must raise explicit ValueError
    with pytest.raises(ValueError, match="Unexpected stops category values"):
        AirfareFeatureEngineer(convert_duration_to_minutes=True).fit_transform(
            _base_df(stops="three")
        )

    # Missing stops/days_left produce NaN so SimpleImputer handles them downstream
    nan_stops_out = AirfareFeatureEngineer(convert_duration_to_minutes=True).fit_transform(
        _base_df(stops=None)
    )
    assert np.isnan(nan_stops_out.iloc[0]["duration_per_stop"])
    assert np.isnan(nan_stops_out.iloc[0]["is_nonstop"])

    nan_days_out = AirfareFeatureEngineer(convert_duration_to_minutes=True).fit_transform(
        _base_df(days_left=None)
    )
    assert np.isnan(nan_days_out.iloc[0]["is_last_minute"])
    assert np.isnan(nan_days_out.iloc[0]["days_left_inv"])


def test_missing_columns_and_non_dataframe_raise() -> None:
    fe = AirfareFeatureEngineer(convert_duration_to_minutes=True)
    with pytest.raises(TypeError, match="pandas DataFrame"):
        fe.fit([{"airline": "Vistara"}])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Missing required base feature columns"):
        fe.transform(_base_df().drop(columns=["days_left"]))


def test_stateless_fit_ignores_target_and_matches_transform() -> None:
    df = pd.concat([_base_df(days_left=2), _base_df(days_left=25, class_="Business")], ignore_index=True)
    df.loc[1, "class"] = "Business"
    fe1 = AirfareFeatureEngineer(convert_duration_to_minutes=True, last_minute_threshold=7)
    fe2 = AirfareFeatureEngineer(convert_duration_to_minutes=True, last_minute_threshold=7)

    out_no_y = fe1.fit_transform(df)
    out_with_y = fe2.fit(df, y=pd.Series([5000.0, 60000.0])).transform(df)
    pd.testing.assert_frame_equal(out_no_y, out_with_y)


def test_resolve_feature_columns_and_pipeline_steps() -> None:
    with pytest.raises(ValueError, match="Unknown engineered features"):
        resolve_feature_columns(enabled_engineered_features=["nonexistent_feature"])

    steps = build_feature_and_preprocessing_steps(
        convert_duration_to_minutes=True,
        last_minute_threshold=7,
        enabled_engineered_features=("airline_class", "is_nonstop", "is_last_minute", "days_left_inv", "duration_per_stop"),
    )
    assert [name for name, _ in steps] == ["feature_engineering", "preprocessor"]
