"""Integration tests for src/predict.py and frozen Phase 4 pipeline integrity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from config import TUNED_MODEL_METADATA_PATH, TUNED_MODEL_PATH
from src.predict import (
    load_prediction_artifacts,
    predict_airfare,
    predict_single_airfare,
)

ECONOMY_INPUT = {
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

BUSINESS_INPUT = {
    "airline": "Vistara",
    "source_city": "Kolkata",
    "departure_time": "Morning",
    "stops": "one",
    "arrival_time": "Night",
    "destination_city": "Delhi",
    "class": "Business",
    "duration": 13.5,
    "days_left": 3,
}


def test_frozen_phase4_pipeline_and_metadata_integrity() -> None:
    pipeline, metadata = load_prediction_artifacts(TUNED_MODEL_PATH, TUNED_MODEL_METADATA_PATH)

    assert list(pipeline.named_steps.keys()) == ["feature_engineering", "preprocessor", "regressor"]
    fe = pipeline.named_steps["feature_engineering"]
    prep = pipeline.named_steps["preprocessor"]
    reg = pipeline.named_steps["regressor"]

    assert fe.convert_duration_to_minutes is True
    assert fe.last_minute_threshold == 7
    assert tuple(fe.enabled_engineered_features) == (
        "airline_class",
        "is_nonstop",
        "is_last_minute",
        "days_left_inv",
        "duration_per_stop",
    )

    params = reg.get_params()
    assert type(reg).__name__ == "RandomForestRegressor"
    assert params["n_estimators"] == 80
    assert params["max_depth"] == 28
    assert params["min_samples_split"] == 10
    assert params["min_samples_leaf"] == 2
    assert params["max_features"] == 0.8

    transformed_names = list(prep.get_feature_names_out())
    assert len(transformed_names) == 46
    assert metadata["feature_engineering"]["transformed_feature_count"] == 46
    assert metadata["feature_engineering"]["transformed_feature_names"] == transformed_names


def test_predict_single_batch_and_dataframe_inputs() -> None:
    res_econ = predict_single_airfare(ECONOMY_INPUT)
    res_biz = predict_single_airfare(BUSINESS_INPUT)

    for res in (res_econ, res_biz):
        assert res["currency"] == "INR"
        assert isinstance(res["predicted_price_inr"], float)
        assert np.isfinite(res["predicted_price_inr"]) and res["predicted_price_inr"] > 0

    assert res_econ["duration_minutes"] == 135.0
    assert res_biz["duration_minutes"] == 810.0
    assert res_biz["predicted_price_inr"] > res_econ["predicted_price_inr"]

    batch_res = predict_airfare([ECONOMY_INPUT, BUSINESS_INPUT])
    df_res = predict_airfare(pd.DataFrame([ECONOMY_INPUT, BUSINESS_INPUT]))
    assert batch_res == df_res
    assert batch_res[0]["predicted_price_inr"] == res_econ["predicted_price_inr"]
    assert batch_res[1]["predicted_price_inr"] == res_biz["predicted_price_inr"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        {k: v for k, v in ECONOMY_INPUT.items() if k != "airline"},
        {**ECONOMY_INPUT, "airline": "UnknownCarrier"},
        {**ECONOMY_INPUT, "destination_city": "Delhi"},
        {**ECONOMY_INPUT, "duration": 0.0},
        {**ECONOMY_INPUT, "duration": -2.5},
        {**ECONOMY_INPUT, "days_left": 0},
        {**ECONOMY_INPUT, "stops": "three"},
        {**ECONOMY_INPUT, "class": "First"},
        {**ECONOMY_INPUT, "airline": None},
    ],
)
def test_predict_rejects_invalid_inputs(bad_payload: dict) -> None:
    with pytest.raises(ValueError):
        predict_airfare(bad_payload)


def test_predict_missing_artifact_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_prediction_artifacts(tmp_path / "missing.joblib", tmp_path / "missing.json")


def test_predict_matches_fastapi_endpoint_exactly() -> None:
    app = create_app()
    with TestClient(app) as client:
        for payload in (ECONOMY_INPUT, BUSINESS_INPUT):
            direct = predict_single_airfare(payload)
            api_resp = client.post("/predict", json=payload)
            assert api_resp.status_code == 200
            api_json = api_resp.json()
            assert api_json["predicted_price_inr"] == pytest.approx(
                direct["predicted_price_inr"], abs=1e-2
            )
            assert api_json["duration_minutes"] == pytest.approx(direct["duration_minutes"], abs=1e-2)
            assert api_json["currency"] == "INR"
