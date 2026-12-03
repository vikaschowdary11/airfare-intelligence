"""Phase 5: Realistic raw nine-column prediction scenario & validation testing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import PHASE5_REPORTS_DIR
from src.predict import (
    load_prediction_artifacts,
    predict_airfare,
    validate_and_prepare_inputs,
)


def build_realistic_scenarios() -> list[dict[str, Any]]:
    """Return diverse 9-column raw scenarios covering all airlines, classes, stops, cities, and windows."""
    return [
        {
            "scenario_id": "S01_short_economy_nonstop_midwindow",
            "airline": "Indigo",
            "source_city": "Delhi",
            "departure_time": "Morning",
            "stops": "zero",
            "arrival_time": "Afternoon",
            "destination_city": "Mumbai",
            "class": "Economy",
            "duration": 2.17,
            "days_left": 15,
        },
        {
            "scenario_id": "S02_short_economy_nonstop_last_minute",
            "airline": "Indigo",
            "source_city": "Delhi",
            "departure_time": "Morning",
            "stops": "zero",
            "arrival_time": "Afternoon",
            "destination_city": "Mumbai",
            "class": "Economy",
            "duration": 2.17,
            "days_left": 2,
        },
        {
            "scenario_id": "S03_short_economy_nonstop_early_bird",
            "airline": "AirAsia",
            "source_city": "Bangalore",
            "departure_time": "Early_Morning",
            "stops": "zero",
            "arrival_time": "Morning",
            "destination_city": "Hyderabad",
            "class": "Economy",
            "duration": 1.25,
            "days_left": 45,
        },
        {
            "scenario_id": "S04_economy_one_stop_long_duration",
            "airline": "SpiceJet",
            "source_city": "Kolkata",
            "departure_time": "Evening",
            "stops": "one",
            "arrival_time": "Night",
            "destination_city": "Bangalore",
            "class": "Economy",
            "duration": 12.5,
            "days_left": 10,
        },
        {
            "scenario_id": "S05_economy_two_stops_very_long",
            "airline": "GO_FIRST",
            "source_city": "Chennai",
            "departure_time": "Night",
            "stops": "two_or_more",
            "arrival_time": "Evening",
            "destination_city": "Delhi",
            "class": "Economy",
            "duration": 24.5,
            "days_left": 20,
        },
        {
            "scenario_id": "S06_economy_late_night_red_eye",
            "airline": "Air_India",
            "source_city": "Mumbai",
            "departure_time": "Late_Night",
            "stops": "zero",
            "arrival_time": "Early_Morning",
            "destination_city": "Chennai",
            "class": "Economy",
            "duration": 2.0,
            "days_left": 7,
        },
        {
            "scenario_id": "S07_economy_vistara_one_stop",
            "airline": "Vistara",
            "source_city": "Hyderabad",
            "departure_time": "Afternoon",
            "stops": "one",
            "arrival_time": "Evening",
            "destination_city": "Kolkata",
            "class": "Economy",
            "duration": 8.75,
            "days_left": 28,
        },
        {
            "scenario_id": "S08_business_nonstop_vistara_urgent",
            "airline": "Vistara",
            "source_city": "Delhi",
            "departure_time": "Morning",
            "stops": "zero",
            "arrival_time": "Morning",
            "destination_city": "Mumbai",
            "class": "Business",
            "duration": 2.25,
            "days_left": 1,
        },
        {
            "scenario_id": "S09_business_nonstop_vistara_early",
            "airline": "Vistara",
            "source_city": "Delhi",
            "departure_time": "Morning",
            "stops": "zero",
            "arrival_time": "Morning",
            "destination_city": "Mumbai",
            "class": "Business",
            "duration": 2.25,
            "days_left": 40,
        },
        {
            "scenario_id": "S10_business_one_stop_air_india",
            "airline": "Air_India",
            "source_city": "Chennai",
            "departure_time": "Early_Morning",
            "stops": "one",
            "arrival_time": "Night",
            "destination_city": "Bangalore",
            "class": "Business",
            "duration": 14.0,
            "days_left": 5,
        },
        {
            "scenario_id": "S11_business_two_stops_long_haul",
            "airline": "Vistara",
            "source_city": "Kolkata",
            "departure_time": "Evening",
            "stops": "two_or_more",
            "arrival_time": "Night",
            "destination_city": "Chennai",
            "class": "Business",
            "duration": 26.0,
            "days_left": 12,
        },
        {
            "scenario_id": "S12_business_late_night_arrival",
            "airline": "Air_India",
            "source_city": "Bangalore",
            "departure_time": "Afternoon",
            "stops": "one",
            "arrival_time": "Late_Night",
            "destination_city": "Delhi",
            "class": "Business",
            "duration": 9.5,
            "days_left": 30,
        },
    ]


def verify_invalid_input_handling() -> list[dict[str, Any]]:
    """Confirm predict_airfare rejects malformed or invalid payloads with explicit errors."""
    valid_base = {
        "airline": "Vistara",
        "source_city": "Delhi",
        "departure_time": "Morning",
        "stops": "zero",
        "arrival_time": "Afternoon",
        "destination_city": "Mumbai",
        "class": "Economy",
        "duration": 2.25,
        "days_left": 10,
    }
    invalid_cases: list[tuple[str, dict[str, Any]]] = [
        ("missing_column", {k: v for k, v in valid_base.items() if k != "days_left"}),
        ("same_source_destination", {**valid_base, "destination_city": "Delhi"}),
        ("unknown_airline", {**valid_base, "airline": "UnknownCarrier"}),
        ("negative_duration", {**valid_base, "duration": -1.5}),
        ("zero_days_left", {**valid_base, "days_left": 0}),
        ("null_stops", {**valid_base, "stops": None}),
    ]

    checks: list[dict[str, Any]] = []
    for case_name, payload in invalid_cases:
        try:
            predict_airfare(payload)
            raise AssertionError(f"Expected ValueError for invalid case '{case_name}', but prediction succeeded.")
        except ValueError as exc:
            checks.append({"case": case_name, "rejected_cleanly": True, "error": str(exc)})
    return checks


def run_phase5_prediction_scenarios(
    output_csv: Path = PHASE5_REPORTS_DIR / "phase5_prediction_scenarios.csv",
) -> dict[str, Any]:
    """Execute scenario predictions, verify FE consistency, and check invalid-input validation."""
    pipeline, metadata = load_prediction_artifacts()
    scenarios = build_realistic_scenarios()
    scenario_ids = [s["scenario_id"] for s in scenarios]
    raw_inputs = [{k: v for k, v in s.items() if k != "scenario_id"} for s in scenarios]

    validated_df = validate_and_prepare_inputs(raw_inputs, metadata)
    fe_transformed = pipeline.named_steps["feature_engineering"].transform(validated_df)
    results = predict_airfare(raw_inputs)

    records: list[dict[str, Any]] = []
    for sid, raw_in, fe_row, res in zip(scenario_ids, raw_inputs, fe_transformed.to_dict(orient="records"), results):
        expected_mins = round(float(raw_in["duration"]) * 60.0, 2)
        actual_fe_mins = round(float(fe_row["duration_minutes"]), 2)
        if abs(expected_mins - actual_fe_mins) > 1e-6:
            raise AssertionError(f"Duration conversion mismatch in {sid}: {actual_fe_mins} vs {expected_mins}")
        if not np.isfinite(res["predicted_price_inr"]) or res["predicted_price_inr"] <= 0:
            raise AssertionError(f"Invalid prediction in {sid}: {res['predicted_price_inr']}")

        records.append(
            {
                "scenario_id": sid,
                **raw_in,
                "duration_minutes": actual_fe_mins,
                "airline_class": fe_row["airline_class"],
                "is_nonstop": int(fe_row["is_nonstop"]),
                "is_last_minute_7d": int(fe_row["is_last_minute"]),
                "days_left_inv": round(float(fe_row["days_left_inv"]), 4),
                "duration_per_stop_min": round(float(fe_row["duration_per_stop"]), 2),
                "predicted_price_inr": res["predicted_price_inr"],
                "finite_numeric_ok": True,
            }
        )

    scenarios_df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scenarios_df.to_csv(output_csv, index=False)

    validation_checks = verify_invalid_input_handling()
    return {
        "scenarios_df": scenarios_df,
        "validation_checks": validation_checks,
        "output_csv": output_csv,
    }


if __name__ == "__main__":
    out = run_phase5_prediction_scenarios()
    print(out["scenarios_df"][[
        "scenario_id", "airline", "source_city", "destination_city",
        "stops", "class", "duration", "duration_minutes", "days_left", "predicted_price_inr"
    ]].to_string(index=False))
    print(f"\nInvalid-input rejection checks passed: {len(out['validation_checks'])}/{len(out['validation_checks'])}")
