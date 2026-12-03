"""Backend service layer bridging FastAPI endpoints with src/predict.py and Phase 5 reports."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException, status
from pydantic import ValidationError

from api.schemas import (
    BatchPredictionItemResult,
    BatchPredictionResponse,
    FlightPredictionRequest,
    FlightPredictionResponse,
    InsightsResponse,
    MetadataResponse,
)
from api.settings import APISettings
from src.predict import (
    load_prediction_artifacts,
    predict_airfare,
    validate_and_prepare_inputs,
)

logger = logging.getLogger("airfare_api")


class AirfareModelService:
    """Manages cached model/metadata state, validation, batch inference, and Phase 5 insights."""

    def __init__(self, settings: APISettings) -> None:
        self.settings = settings
        self.pipeline: Any = None
        self.metadata: dict[str, Any] | None = None
        self.insights_cache: InsightsResponse | None = None
        self.model_loaded: bool = False
        self.load_error: str | None = None

    def startup_load(self) -> None:
        """Load the frozen Phase 4 pipeline, metadata, and verified Phase 5 insights once."""
        logger.info("Loading frozen Phase 4 model from %s", self.settings.model_path)
        try:
            self.pipeline, self.metadata = load_prediction_artifacts(
                str(self.settings.model_path),
                str(self.settings.metadata_path),
            )
            self.model_loaded = True
            self.load_error = None
            logger.info(
                "Model loaded successfully: %s (%s)",
                self.metadata.get("selected_configuration"),
                self.metadata.get("estimator_class"),
            )
        except Exception as exc:
            self.pipeline = None
            self.metadata = None
            self.model_loaded = False
            self.load_error = str(exc)
            logger.error("Failed to load model during startup: %s", exc)

        self.insights_cache = self._load_insights_safely()

    def _require_model(self) -> tuple[Any, dict[str, Any]]:
        if not self.model_loaded or self.pipeline is None or self.metadata is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Airfare prediction model is currently unavailable.",
            )
        return self.pipeline, self.metadata

    def get_metadata(self) -> MetadataResponse:
        _, metadata = self._require_model()
        cat_opts = metadata["input_schema"]["categorical_options"]
        fe_meta = metadata["feature_engineering"]
        return MetadataResponse(
            model_version=self.settings.model_version,
            model_type=str(metadata["estimator_class"]),
            model_configuration={
                "selected_configuration": metadata.get("selected_configuration"),
                "estimator_params": metadata.get("estimator_params", {}),
                "compress_level": metadata.get("compress_level"),
                "saved_size_mb": metadata.get("saved_size_mb"),
                "convert_duration_to_minutes": fe_meta.get("convert_duration_to_minutes"),
                "last_minute_threshold_days": fe_meta.get("last_minute_threshold"),
            },
            supported_airlines=list(cat_opts["airline"]),
            supported_cities=list(cat_opts["source_city"]),
            supported_travel_classes=list(cat_opts["class"]),
            supported_stops=list(cat_opts["stops"]),
            departure_time_categories=list(cat_opts["departure_time"]),
            arrival_time_categories=list(cat_opts["arrival_time"]),
            duration_input_format=(
                "Decimal hours (e.g., 2.25 for 2h 15m); automatically converted to minutes inside pipeline."
            ),
            numeric_ranges=metadata["input_schema"].get("numeric_ranges_hours", {}),
            prediction_currency="INR",
            retained_engineered_features=list(fe_meta["retained_engineered_features"]),
        )

    def predict_single(self, request: FlightPredictionRequest) -> FlightPredictionResponse:
        self._require_model()
        payload = request.model_dump(by_alias=True)
        try:
            prediction = predict_airfare(
                payload,
                model_path=self.settings.model_path,
                metadata_path=self.settings.metadata_path,
            )[0]
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Airfare prediction model is currently unavailable.",
            ) from exc

        return FlightPredictionResponse(
            predicted_price_inr=prediction["predicted_price_inr"],
            currency=prediction["currency"],
            model_version=self.settings.model_version,
            status="success",
            duration_minutes=prediction["duration_minutes"],
        )

    def predict_batch(self, raw_records: list[dict[str, Any]]) -> BatchPredictionResponse:
        self._require_model()
        if len(raw_records) > self.settings.max_batch_size:
            raise HTTPException(
                status_code=422,
                detail=f"Batch size {len(raw_records)} exceeds maximum limit of {self.settings.max_batch_size}.",
            )

        t0 = time.perf_counter()
        validated_indices: list[int] = []
        validated_payloads: list[dict[str, Any]] = []
        item_results: list[BatchPredictionItemResult | None] = [None] * len(raw_records)

        for idx, raw_item in enumerate(raw_records):
            try:
                parsed = FlightPredictionRequest.model_validate(raw_item)
                payload = parsed.model_dump(by_alias=True)
                validate_and_prepare_inputs(payload, self.metadata)  # type: ignore[arg-type]
                validated_indices.append(idx)
                validated_payloads.append(payload)
            except ValidationError as exc:
                msg = "; ".join(
                    f"{'.'.join(str(part) for part in err['loc']) or 'record'}: {err['msg']}"
                    for err in exc.errors()
                )
                item_results[idx] = BatchPredictionItemResult(
                    index=idx,
                    status="error",
                    error=msg,
                )
            except ValueError as exc:
                item_results[idx] = BatchPredictionItemResult(
                    index=idx,
                    status="error",
                    error=str(exc),
                )

        if validated_payloads:
            try:
                predictions = predict_airfare(
                    validated_payloads,
                    model_path=self.settings.model_path,
                    metadata_path=self.settings.metadata_path,
                )
                for orig_idx, pred in zip(validated_indices, predictions):
                    item_results[orig_idx] = BatchPredictionItemResult(
                        index=orig_idx,
                        status="success",
                        predicted_price_inr=pred["predicted_price_inr"],
                        currency=pred["currency"],
                        duration_minutes=pred["duration_minutes"],
                    )
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Airfare prediction model is currently unavailable.",
                ) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        final_results = [r for r in item_results if r is not None]
        succeeded = sum(1 for r in final_results if r.status == "success")
        failed = len(final_results) - succeeded

        logger.info(
            "Batch prediction finished: total=%d succeeded=%d failed=%d elapsed_ms=%.2f",
            len(final_results),
            succeeded,
            failed,
            elapsed_ms,
        )
        return BatchPredictionResponse(
            model_version=self.settings.model_version,
            total_records=len(final_results),
            succeeded=succeeded,
            failed=failed,
            processing_time_ms=elapsed_ms,
            results=final_results,
        )

    def _load_insights_safely(self) -> InsightsResponse | None:
        reports_dir = self.settings.phase5_reports_dir
        comp_path = reports_dir / "phase5_final_model_comparison.csv"
        imp_path = reports_dir / "phase5_feature_importance_analysis.csv"
        err_path = reports_dir / "phase5_error_breakdown.csv"

        if not (comp_path.exists() and imp_path.exists() and err_path.exists()):
            logger.warning("One or more Phase 5 report CSVs are missing in %s", reports_dir)
            return None

        comp_df = pd.read_csv(comp_path)
        imp_df = pd.read_csv(imp_path)
        err_df = pd.read_csv(err_path)

        frozen_row = comp_df.loc[
            comp_df["model_label"] == "Phase 4 Tuned Random Forest (Frozen)"
        ].iloc[0]

        def _clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
            return frame.where(pd.notna(frame), None).to_dict(orient="records")

        return InsightsResponse(
            model_version=self.settings.model_version,
            test_rows=int(frozen_row["test_rows"]),
            test_mae_inr=float(frozen_row["mae_inr"]),
            test_rmse_inr=float(frozen_row["rmse_inr"]),
            test_r2=float(frozen_row["r2"]),
            model_comparison=_clean_records(comp_df),
            top_feature_importance=_clean_records(imp_df.head(15)),
            cabin_class_errors=_clean_records(err_df[err_df["segment_type"] == "class"]),
            airline_errors=_clean_records(err_df[err_df["segment_type"] == "airline"]),
            fare_bracket_errors=_clean_records(err_df[err_df["segment_type"] == "fare_range"]),
        )

    def get_insights(self) -> InsightsResponse:
        if self.insights_cache is None:
            self.insights_cache = self._load_insights_safely()
        if self.insights_cache is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Verified Phase 5 insights reports are unavailable.",
            )
        return self.insights_cache
