"""Pydantic request and response schemas for the Airfare Price Estimation API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class FlightPredictionRequest(BaseModel):
    """Single flight itinerary using the dataset's original nine input fields."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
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
        },
    )

    airline: str = Field(..., min_length=1, description="Operating airline carrier")
    source_city: str = Field(..., min_length=1, description="Departure city")
    departure_time: str = Field(..., min_length=1, description="Departure time-of-day bin")
    stops: str = Field(..., min_length=1, description="Number of stops (zero, one, two_or_more)")
    arrival_time: str = Field(..., min_length=1, description="Arrival time-of-day bin")
    destination_city: str = Field(..., min_length=1, description="Arrival city")
    travel_class: str = Field(..., alias="class", min_length=1, description="Cabin class (Economy or Business)")
    duration: float = Field(..., gt=0.0, le=72.0, description="Total flight duration in decimal hours")
    days_left: int = Field(..., ge=1, le=365, description="Days remaining before departure (>= 1)")

    @field_validator(
        "airline",
        "source_city",
        "departure_time",
        "stops",
        "arrival_time",
        "destination_city",
        "travel_class",
        mode="before",
    )
    @classmethod
    def _strip_strings(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Field must be a non-empty string.")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be blank.")
        return stripped

    @model_validator(mode="after")
    def _check_distinct_cities(self) -> "FlightPredictionRequest":
        if self.source_city == self.destination_city:
            raise ValueError("source_city and destination_city must be different cities.")
        return self


class FlightPredictionResponse(BaseModel):
    """Single flight prediction output."""

    predicted_price_inr: float = Field(..., description="Predicted airfare in Indian Rupees (INR)")
    currency: str = Field(default="INR")
    model_version: str
    status: str = Field(default="success")
    duration_minutes: float = Field(..., description="Converted duration in minutes passed to feature engineering")


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload containing raw flight records."""

    records: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        description="List of flight itineraries (each containing the 9 input fields)",
    )


class BatchPredictionItemResult(BaseModel):
    """Per-item outcome within a batch prediction response."""

    index: int
    status: str
    predicted_price_inr: float | None = None
    currency: str | None = None
    duration_minutes: float | None = None
    error: str | None = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response including per-item results and processing timing."""

    model_version: str
    total_records: int
    succeeded: int
    failed: int
    processing_time_ms: float
    results: list[BatchPredictionItemResult]


class HealthResponse(BaseModel):
    """Service and model health status."""

    status: str
    model_loaded: bool
    model_version: str
    application_version: str
    estimator_class: str | None = None


class MetadataResponse(BaseModel):
    """Model metadata and supported input categories derived from training artifacts."""

    model_version: str
    model_type: str
    model_configuration: dict[str, Any]
    supported_airlines: list[str]
    supported_cities: list[str]
    supported_travel_classes: list[str]
    supported_stops: list[str]
    departure_time_categories: list[str]
    arrival_time_categories: list[str]
    duration_input_format: str
    numeric_ranges: dict[str, Any]
    prediction_currency: str = "INR"
    retained_engineered_features: list[str]


class InsightsResponse(BaseModel):
    """Verified Phase 5 evaluation metrics, comparisons, importance, and error breakdowns."""

    model_version: str
    test_rows: int
    test_mae_inr: float
    test_rmse_inr: float
    test_r2: float
    model_comparison: list[dict[str, Any]]
    top_feature_importance: list[dict[str, Any]]
    cabin_class_errors: list[dict[str, Any]]
    airline_errors: list[dict[str, Any]]
    fare_bracket_errors: list[dict[str, Any]]
