"""End-to-end ML pipeline, metadata, Phase 5 artifact, and API integration tests."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time

import httpx
import pandas as pd
import pytest

from config import (
    DATASET_PATH,
    MODEL_COMPARISON_PATH,
    PHASE5_REPORTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    TUNED_MODEL_METADATA_PATH,
)
from src.data_loader import load_dataset
from src.evaluate import compute_regression_metrics
from src.predict import load_prediction_artifacts, predict_airfare
from src.preprocessing import clean_raw_dataframe, split_train_test


def test_phase3_phase4_phase5_artifacts_consistency() -> None:
    """Verify frozen Phase 4 model metrics and Phase 3/5 comparison tables remain intact."""
    pipeline, metadata = load_prediction_artifacts()
    p3_df = pd.read_csv(MODEL_COMPARISON_PATH)
    p5_df = pd.read_csv(PHASE5_REPORTS_DIR / "phase5_final_model_comparison.csv")
    p5_imp = pd.read_csv(PHASE5_REPORTS_DIR / "phase5_feature_importance_analysis.csv")
    p5_err = pd.read_csv(PHASE5_REPORTS_DIR / "phase5_error_breakdown.csv")

    assert len(p3_df) == 4
    assert len(p5_df) == 4
    assert len(p5_imp) == 46
    assert (p5_err["segment_type"] == "overall").sum() == 1

    frozen_row = p5_df.loc[p5_df["model_label"] == "Phase 4 Tuned Random Forest (Frozen)"].iloc[0]
    assert int(frozen_row["test_rows"]) == 60031
    assert float(frozen_row["mae_inr"]) == pytest.approx(1124.9562, abs=1e-2)
    assert float(frozen_row["rmse_inr"]) == pytest.approx(2649.3639, abs=1e-2)
    assert float(frozen_row["r2"]) == pytest.approx(0.986404, abs=1e-5)

    # Confirm metadata matches frozen test metrics
    assert metadata["test_metrics"]["mae"] == pytest.approx(float(frozen_row["mae_inr"]), abs=1e-2)
    assert metadata["test_metrics"]["rmse"] == pytest.approx(float(frozen_row["rmse_inr"]), abs=1e-2)
    assert metadata["test_metrics"]["r2"] == pytest.approx(float(frozen_row["r2"]), abs=1e-5)
    assert list(pipeline.named_steps.keys()) == ["feature_engineering", "preprocessor", "regressor"]


def test_regression_on_real_held_out_test_split() -> None:
    """Re-verify exact frozen metrics on the 60,031-row test split without retraining."""
    pipeline, metadata = load_prediction_artifacts()
    raw_df = load_dataset(DATASET_PATH)
    cleaned_df = clean_raw_dataframe(raw_df, drop_flight=True, require_target=True)
    _, X_test, _, y_test = split_train_test(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify_by="class",
    )
    assert len(X_test) == 60031

    y_pred = pipeline.predict(X_test)
    metrics = compute_regression_metrics(y_test, y_pred)
    assert metrics["mae"] == pytest.approx(metadata["test_metrics"]["mae"], abs=1e-3)
    assert metrics["rmse"] == pytest.approx(metadata["test_metrics"]["rmse"], abs=1e-3)
    assert metrics["r2"] == pytest.approx(metadata["test_metrics"]["r2"], abs=1e-6)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_live_uvicorn_end_to_end_contract() -> None:
    """Start a real uvicorn process and verify /health, /metadata, /predict, /predict/batch, /insights."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(60):
            if proc.poll() is not None:
                raise RuntimeError(f"Uvicorn exited early: {proc.stderr.read().decode(errors='ignore')}")
            try:
                r = httpx.get(f"{base}/health", timeout=2.0)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.4)
        else:
            raise RuntimeError("Uvicorn test server failed to respond in time.")

        assert r.json()["status"] == "healthy"
        assert r.json()["model_loaded"] is True

        meta = httpx.get(f"{base}/metadata", timeout=5.0).json()
        raw_meta = json.loads(TUNED_MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        assert meta["supported_airlines"] == raw_meta["input_schema"]["categorical_options"]["airline"]
        assert meta["supported_cities"] == raw_meta["input_schema"]["categorical_options"]["source_city"]

        sample_econ = {
            "airline": "Indigo",
            "source_city": "Delhi",
            "departure_time": "Morning",
            "stops": "zero",
            "arrival_time": "Afternoon",
            "destination_city": "Mumbai",
            "class": "Economy",
            "duration": 2.17,
            "days_left": 15,
        }
        direct_pred = predict_airfare(sample_econ)[0]["predicted_price_inr"]
        api_pred = httpx.post(f"{base}/predict", json=sample_econ, timeout=5.0)
        assert api_pred.status_code == 200
        assert api_pred.json()["predicted_price_inr"] == pytest.approx(direct_pred, abs=1e-2)

        batch_resp = httpx.post(
            f"{base}/predict/batch",
            json={"records": [sample_econ, {**sample_econ, "days_left": 0}]},
            timeout=5.0,
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["succeeded"] == 1
        assert batch_data["failed"] == 1

        insights_resp = httpx.get(f"{base}/insights", timeout=5.0)
        assert insights_resp.status_code == 200
        assert insights_resp.json()["test_rows"] == 60031
    finally:
        proc.terminate()
        proc.wait(timeout=5)
