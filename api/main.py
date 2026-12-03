"""FastAPI application entrypoint for Airfare Price Estimation."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    FlightPredictionRequest,
    FlightPredictionResponse,
    HealthResponse,
    InsightsResponse,
    MetadataResponse,
)
from api.service import AirfareModelService
from api.settings import APISettings, get_api_settings
from config import FRONTEND_DIR

logger = logging.getLogger("airfare_api")


def _configure_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def create_app(settings: APISettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application with cached model lifecycle."""
    app_settings = settings or get_api_settings()
    _configure_logging(app_settings.log_level)
    service = AirfareModelService(app_settings)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        logger.info(
            "Starting %s v%s (model_version=%s)",
            app_settings.app_name,
            app_settings.app_version,
            app_settings.model_version,
        )
        service.startup_load()
        app_instance.state.service = service
        yield
        logger.info("Shutting down %s", app_settings.app_name)

    app = FastAPI(
        title=app_settings.app_name,
        description=(
            "Production REST API for Indian domestic airfare price estimation in INR, "
            "powered by the frozen Phase 4 Scikit-learn Pipeline (RandomForestRegressor)."
        ),
        version=app_settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def log_request_timing(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            "%s %s -> status=%d duration_ms=%.2f",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error while processing %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Health Check",
        description="Returns API health, cached model readiness, model version, and application version.",
        tags=["System"],
    )
    def health(request: Request) -> HealthResponse:
        svc: AirfareModelService = request.app.state.service
        estimator = (
            svc.metadata.get("estimator_class") if svc.model_loaded and svc.metadata else None
        )
        return HealthResponse(
            status="healthy" if svc.model_loaded else "degraded",
            model_loaded=svc.model_loaded,
            model_version=app_settings.model_version,
            application_version=app_settings.app_version,
            estimator_class=estimator,
        )

    @app.get(
        "/metadata",
        response_model=MetadataResponse,
        summary="Model Metadata & Supported Inputs",
        description="Returns model configuration, supported categorical options, and numeric bounds.",
        tags=["Model"],
    )
    def metadata(request: Request) -> MetadataResponse:
        svc: AirfareModelService = request.app.state.service
        return svc.get_metadata()

    @app.post(
        "/predict",
        response_model=FlightPredictionResponse,
        summary="Predict Single Flight Airfare",
        description="Predicts airfare in INR from the raw nine-column flight itinerary.",
        tags=["Prediction"],
    )
    def predict(payload: FlightPredictionRequest, request: Request) -> FlightPredictionResponse:
        svc: AirfareModelService = request.app.state.service
        t0 = time.perf_counter()
        result = svc.predict_single(payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Single prediction served: airline=%s class=%s stops=%s price_inr=%.2f elapsed_ms=%.2f",
            payload.airline,
            payload.travel_class,
            payload.stops,
            result.predicted_price_inr,
            elapsed_ms,
        )
        return result

    @app.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        summary="Predict Batch of Flight Airfares",
        description=(
            "Validates each record independently so invalid rows return per-item errors "
            "without failing valid records in the same batch."
        ),
        tags=["Prediction"],
    )
    def predict_batch(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
        svc: AirfareModelService = request.app.state.service
        return svc.predict_batch(payload.records)

    @app.get(
        "/insights",
        response_model=InsightsResponse,
        summary="Verified Phase 5 Model Insights",
        description="Serves verified Phase 5 held-out test metrics, comparisons, feature importance, and error breakdowns.",
        tags=["Insights"],
    )
    def insights(request: Request) -> InsightsResponse:
        svc: AirfareModelService = request.app.state.service
        return svc.get_insights()

    if FRONTEND_DIR.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(FRONTEND_DIR), html=True),
            name="frontend",
        )

    return app


app = create_app()
