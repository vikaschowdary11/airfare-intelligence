"""Automated FastAPI backend test suite using TestClient (without modifying production artifacts)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.schemas import (
    BatchPredictionResponse,
    FlightPredictionResponse,
    HealthResponse,
    InsightsResponse,
    MetadataResponse,
)
from api.settings import APISettings, get_api_settings
from config import PHASE5_REPORTS_DIR, TUNED_MODEL_METADATA_PATH, TUNED_MODEL_PATH

VALID_ECONOMY_PAYLOAD = {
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

VALID_BUSINESS_PAYLOAD = {
    "airline": "Air_India",
    "source_city": "Chennai",
    "departure_time": "Early_Morning",
    "stops": "one",
    "arrival_time": "Night",
    "destination_city": "Bangalore",
    "class": "Business",
    "duration": 14.0,
    "days_left": 5,
}


@pytest.fixture(scope="module")
def client():
    """Provide a TestClient initialized with the real lifespan startup."""
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_01_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    parsed = HealthResponse.model_validate(response.json())
    assert parsed.status == "healthy"
    assert parsed.model_loaded is True
    assert parsed.estimator_class == "RandomForestRegressor"
    assert "X-Process-Time-Ms" in response.headers


def test_02_metadata_endpoint(client: TestClient) -> None:
    response = client.get("/metadata")
    assert response.status_code == 200
    parsed = MetadataResponse.model_validate(response.json())
    assert parsed.model_type == "RandomForestRegressor"
    assert parsed.prediction_currency == "INR"
    assert set(parsed.supported_travel_classes) == {"Economy", "Business"}
    assert set(parsed.supported_stops) == {"zero", "one", "two_or_more"}
    assert "Vistara" in parsed.supported_airlines
    assert "Delhi" in parsed.supported_cities
    assert len(parsed.retained_engineered_features) == 5


def test_03_valid_economy_prediction(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_ECONOMY_PAYLOAD)
    assert response.status_code == 200
    parsed = FlightPredictionResponse.model_validate(response.json())
    assert parsed.status == "success"
    assert parsed.currency == "INR"
    assert parsed.predicted_price_inr > 0
    assert parsed.duration_minutes == 135.0


def test_04_valid_business_prediction(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_BUSINESS_PAYLOAD)
    assert response.status_code == 200
    parsed = FlightPredictionResponse.model_validate(response.json())
    assert parsed.status == "success"
    assert parsed.currency == "INR"
    assert parsed.predicted_price_inr > 10000.0
    assert parsed.duration_minutes == 840.0


def test_05_batch_predictions_and_partial_failures(client: TestClient) -> None:
    payload = {
        "records": [
            VALID_ECONOMY_PAYLOAD,
            {**VALID_ECONOMY_PAYLOAD, "airline": "FakeAir"},  # invalid item
            VALID_BUSINESS_PAYLOAD,
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    parsed = BatchPredictionResponse.model_validate(response.json())
    assert parsed.total_records == 3
    assert parsed.succeeded == 2
    assert parsed.failed == 1
    assert parsed.processing_time_ms >= 0.0
    assert parsed.results[0].status == "success"
    assert parsed.results[0].predicted_price_inr is not None
    assert parsed.results[1].status == "error"
    assert parsed.results[1].error is not None
    assert parsed.results[2].status == "success"
    assert parsed.results[2].predicted_price_inr is not None


def test_05b_batch_size_limit_enforced() -> None:
    base = get_api_settings()
    limited_settings = APISettings(
        app_name=base.app_name,
        app_version=base.app_version,
        model_version=base.model_version,
        allowed_origins=base.allowed_origins,
        max_batch_size=2,
        log_level="WARNING",
        model_path=TUNED_MODEL_PATH,
        metadata_path=TUNED_MODEL_METADATA_PATH,
        phase5_reports_dir=PHASE5_REPORTS_DIR,
    )
    app = create_app(limited_settings)
    with TestClient(app) as limited_client:
        resp = limited_client.post(
            "/predict/batch",
            json={"records": [VALID_ECONOMY_PAYLOAD, VALID_ECONOMY_PAYLOAD, VALID_BUSINESS_PAYLOAD]},
        )
        assert resp.status_code == 422


def test_06_missing_input_fields(client: TestClient) -> None:
    incomplete = {k: v for k, v in VALID_ECONOMY_PAYLOAD.items() if k != "days_left"}
    response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_07_invalid_airline(client: TestClient) -> None:
    payload = {**VALID_ECONOMY_PAYLOAD, "airline": "NonExistentAir"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_08_invalid_city(client: TestClient) -> None:
    payload = {**VALID_ECONOMY_PAYLOAD, "destination_city": "Jaipur"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_09_invalid_travel_class(client: TestClient) -> None:
    payload = {**VALID_ECONOMY_PAYLOAD, "class": "FirstClass"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_10_invalid_stop_category(client: TestClient) -> None:
    payload = {**VALID_ECONOMY_PAYLOAD, "stops": "three"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_11_negative_duration(client: TestClient) -> None:
    payload = {**VALID_ECONOMY_PAYLOAD, "duration": -2.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_12_zero_days_left(client: TestClient) -> None:
    payload = {**VALID_ECONOMY_PAYLOAD, "days_left": 0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_13_identical_source_and_destination(client: TestClient) -> None:
    payload = {**VALID_ECONOMY_PAYLOAD, "destination_city": "Delhi"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_14_model_unavailable_handling(tmp_path: Path) -> None:
    base = get_api_settings()
    broken_settings = APISettings(
        app_name=base.app_name,
        app_version=base.app_version,
        model_version=base.model_version,
        allowed_origins=base.allowed_origins,
        max_batch_size=base.max_batch_size,
        log_level="WARNING",
        model_path=tmp_path / "missing_model.joblib",
        metadata_path=tmp_path / "missing_meta.json",
        phase5_reports_dir=PHASE5_REPORTS_DIR,
    )
    app = create_app(broken_settings)
    with TestClient(app) as broken_client:
        health_resp = broken_client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "degraded"
        assert health_data["model_loaded"] is False

        assert broken_client.get("/metadata").status_code == 503
        assert broken_client.post("/predict", json=VALID_ECONOMY_PAYLOAD).status_code == 503
        assert (
            broken_client.post("/predict/batch", json={"records": [VALID_ECONOMY_PAYLOAD]}).status_code
            == 503
        )


def test_15_insights_endpoint(client: TestClient) -> None:
    response = client.get("/insights")
    assert response.status_code == 200
    parsed = InsightsResponse.model_validate(response.json())
    assert parsed.test_rows == 60031
    assert parsed.test_mae_inr > 0
    assert parsed.test_rmse_inr > 0
    assert 0.9 < parsed.test_r2 < 1.0
    assert len(parsed.model_comparison) == 4
    assert len(parsed.top_feature_importance) == 15
    assert len(parsed.cabin_class_errors) == 2
    assert len(parsed.airline_errors) == 6
    assert len(parsed.fare_bracket_errors) == 5


def test_16_docs_and_cors_headers(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    assert client.get("/redoc").status_code == 200
    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    paths = openapi_resp.json()["paths"]
    for route in ("/health", "/metadata", "/predict", "/predict/batch", "/insights"):
        assert route in paths

    cors_resp = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:5500",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert cors_resp.status_code == 200
    assert cors_resp.headers.get("access-control-allow-origin") == "http://localhost:5500"
