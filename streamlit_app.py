"""AirFare Intelligence — Streamlit Deployment App backed by the frozen Phase 4 pipeline."""

from __future__ import annotations

from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from config import PHASE5_REPORTS_DIR, TUNED_MODEL_METADATA_PATH, TUNED_MODEL_PATH
from src.predict import load_prediction_artifacts, predict_airfare

st.set_page_config(
    page_title="AirFare Intelligence | Domestic Airfare Estimator",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

STOP_LABELS = {
    "zero": "Non-stop (zero)",
    "one": "1 Stop (one)",
    "two_or_more": "2+ Stops (two_or_more)",
}


def format_inr(amount: float) -> str:
    """Format numeric fare in Indian Rupee grouping (e.g., ₹5,993.87)."""
    whole, dec = f"{float(amount):.2f}".split(".")
    if len(whole) <= 3:
        grouped = whole
    else:
        last_three = whole[-3:]
        rest = whole[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        grouped = ",".join(reversed(parts)) + "," + last_three
    return f"₹{grouped}.{dec}"


@st.cache_resource(show_spinner="Loading frozen Phase 4 Random Forest pipeline...")
def get_cached_model_bundle() -> tuple[Any, dict[str, Any]]:
    """Load the frozen Joblib pipeline and metadata once per Streamlit worker."""
    return load_prediction_artifacts(TUNED_MODEL_PATH, TUNED_MODEL_METADATA_PATH)


@st.cache_data(show_spinner=False)
def get_verified_insights() -> dict[str, pd.DataFrame]:
    """Load verified Phase 5 evaluation CSV tables."""
    return {
        "comparison": pd.read_csv(PHASE5_REPORTS_DIR / "phase5_final_model_comparison.csv"),
        "importance": pd.read_csv(PHASE5_REPORTS_DIR / "phase5_feature_importance_analysis.csv"),
        "errors": pd.read_csv(PHASE5_REPORTS_DIR / "phase5_error_breakdown.csv"),
    }


def render_prediction_advisory(travel_class: str, airline: str, price_inr: float) -> None:
    """Display transparent uncertainty advisories matching Phase 5/7 guidelines."""
    if price_inr >= 70000.0:
        st.warning(
            "**High-Fare Uncertainty Advisory (> ₹70,000):** Historical fares above ₹70,000 "
            "exhibit elevated dispersion due to sparse upper-tail observations and dynamic "
            "airline pricing buckets. Treat this estimate with caution."
        )
    elif travel_class == "Business" and airline == "Vistara":
        st.info(
            "**Business-Class Dispersion Note (Vistara Business):** Vistara Business listings "
            "carry wider historical residual spread than Economy routes because dynamic cabin "
            "fare-bucket jumps are not captured by coarse time-of-day bins."
        )
    elif travel_class == "Business":
        st.info(
            "**Business-Class Dispersion Note:** Business-class estimates reflect wider "
            "historical fare ranges than Economy fares."
        )


def run_batch_with_isolation(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Validate and score each record independently so bad rows do not hide valid predictions."""
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        try:
            pred = predict_airfare(rec)[0]
            rows.append(
                {
                    "Row": idx,
                    "Airline": rec.get("airline"),
                    "Route": f"{rec.get('source_city')} → {rec.get('destination_city')}",
                    "Class": rec.get("class"),
                    "Stops": rec.get("stops"),
                    "Duration (hrs)": rec.get("duration"),
                    "Days Left": rec.get("days_left"),
                    "Predicted Fare": format_inr(pred["predicted_price_inr"]),
                    "Status": "success",
                    "Validation Error": "—",
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "Row": idx,
                    "Airline": rec.get("airline"),
                    "Route": f"{rec.get('source_city')} → {rec.get('destination_city')}",
                    "Class": rec.get("class"),
                    "Stops": rec.get("stops"),
                    "Duration (hrs)": rec.get("duration"),
                    "Days Left": rec.get("days_left"),
                    "Predicted Fare": "—",
                    "Status": "error",
                    "Validation Error": str(exc),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    try:
        _, metadata = get_cached_model_bundle()
    except Exception as exc:
        st.error(f"Could not load frozen Phase 4 model artifacts: {exc}")
        st.stop()

    try:
        insights = get_verified_insights()
    except Exception as exc:
        st.error(f"Could not load verified Phase 5 reports: {exc}")
        st.stop()

    comp_df = insights["comparison"]
    imp_df = insights["importance"]
    err_df = insights["errors"]
    frozen_row = comp_df.loc[comp_df["model_label"] == "Phase 4 Tuned Random Forest (Frozen)"].iloc[0]

    cat_opts = metadata["input_schema"]["categorical_options"]
    fe_meta = metadata["feature_engineering"]
    est_params = metadata["estimator_params"]

    # Sidebar Summary
    with st.sidebar:
        st.markdown("### ✈️ AirFare Intelligence")
        st.success(f"Model Ready · `{metadata['estimator_class']}`")
        st.caption(
            f"Artifact: `{metadata['selected_configuration']}` "
            f"({metadata['saved_size_mb']} MiB)"
        )
        st.divider()
        st.metric("Test MAE", format_inr(frozen_row["mae_inr"]))
        st.metric("Test RMSE", format_inr(frozen_row["rmse_inr"]))
        st.metric("Test R²", f"{float(frozen_row['r2']):.6f}")
        st.metric("Held-Out Samples", f"{int(frozen_row['test_rows']):,}")
        st.divider()
        st.caption(
            "Predictions estimate historical INR fares from Kaggle data and are not live airline quotes."
        )

    st.title("AirFare Intelligence")
    st.caption(
        "ML-Powered Indian Domestic Airfare Estimation · Frozen Phase 4 Random Forest Pipeline"
    )

    tab_predict, tab_batch, tab_analytics, tab_model = st.tabs(
        ["Fare Prediction", "Batch Comparison", "Verified Analytics", "Model & Limitations"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Single Flight Fare Prediction
    # ------------------------------------------------------------------
    with tab_predict:
        col_form, col_result = st.columns([1.35, 1.0], gap="large")

        airlines = cat_opts["airline"]
        cities = cat_opts["source_city"]
        dep_times = cat_opts["departure_time"]
        arr_times = cat_opts["arrival_time"]
        stops_list = cat_opts["stops"]
        classes = cat_opts["class"]

        with col_form:
            st.subheader("Flight Itinerary Inputs")
            preset_col1, preset_col2, _ = st.columns([1, 1, 1.5])
            if preset_col1.button("Load Economy Sample", use_container_width=True):
                st.session_state["sp_airline"] = "Vistara"
                st.session_state["sp_class"] = "Economy"
                st.session_state["sp_src"] = "Delhi"
                st.session_state["sp_dst"] = "Mumbai"
                st.session_state["sp_dep"] = "Morning"
                st.session_state["sp_arr"] = "Afternoon"
                st.session_state["sp_stops"] = "zero"
                st.session_state["sp_dur"] = 2.25
                st.session_state["sp_days"] = 7
            if preset_col2.button("Load Business Sample", use_container_width=True):
                st.session_state["sp_airline"] = "Vistara"
                st.session_state["sp_class"] = "Business"
                st.session_state["sp_src"] = "Kolkata"
                st.session_state["sp_dst"] = "Delhi"
                st.session_state["sp_dep"] = "Morning"
                st.session_state["sp_arr"] = "Night"
                st.session_state["sp_stops"] = "one"
                st.session_state["sp_dur"] = 13.5
                st.session_state["sp_days"] = 3

            with st.form("single_prediction_form"):
                c1, c2, c3 = st.columns(3)
                airline = c1.selectbox(
                    "Airline",
                    airlines,
                    index=airlines.index(st.session_state.get("sp_airline", "Vistara")),
                )
                travel_class = c2.selectbox(
                    "Travel Class",
                    classes,
                    index=classes.index(st.session_state.get("sp_class", "Economy")),
                )
                stops = c3.selectbox(
                    "Stops",
                    stops_list,
                    index=stops_list.index(st.session_state.get("sp_stops", "zero")),
                    format_func=lambda s: STOP_LABELS.get(s, s),
                )

                c4, c5, c6 = st.columns(3)
                source_city = c4.selectbox(
                    "Source City",
                    cities,
                    index=cities.index(st.session_state.get("sp_src", "Delhi")),
                )
                destination_city = c5.selectbox(
                    "Destination City",
                    cities,
                    index=cities.index(st.session_state.get("sp_dst", "Mumbai")),
                )
                departure_time = c6.selectbox(
                    "Departure Time",
                    dep_times,
                    index=dep_times.index(st.session_state.get("sp_dep", "Morning")),
                )

                c7, c8, c9 = st.columns(3)
                arrival_time = c7.selectbox(
                    "Arrival Time",
                    arr_times,
                    index=arr_times.index(st.session_state.get("sp_arr", "Afternoon")),
                )
                duration = c8.number_input(
                    "Duration (Decimal Hours)",
                    min_value=0.10,
                    max_value=72.00,
                    value=float(st.session_state.get("sp_dur", 2.25)),
                    step=0.25,
                    help="Training range: 0.83–47.75 hrs. Automatically converted to minutes inside pipeline.",
                )
                days_left = c9.number_input(
                    "Days Left Before Departure",
                    min_value=1,
                    max_value=365,
                    value=int(st.session_state.get("sp_days", 7)),
                    step=1,
                    help="Training range: 1–49 days (≤ 7 days triggers last-minute indicator).",
                )

                st.caption(
                    f"Pipeline duration conversion preview: **{duration * 60:.1f} minutes** · "
                    f"Booking window: **{'Last-Minute (≤ 7d)' if days_left <= 7 else 'Standard (> 7d)'}**"
                )
                submitted = st.form_submit_button("Predict Airfare", type="primary", use_container_width=True)

        with col_result:
            st.subheader("Estimated Fare")
            if submitted:
                payload = {
                    "airline": airline,
                    "source_city": source_city,
                    "departure_time": departure_time,
                    "stops": stops,
                    "arrival_time": arrival_time,
                    "destination_city": destination_city,
                    "class": travel_class,
                    "duration": float(duration),
                    "days_left": int(days_left),
                }
                try:
                    res = predict_airfare(payload)[0]
                    st.metric(
                        label=f"{source_city} → {destination_city} ({travel_class})",
                        value=format_inr(res["predicted_price_inr"]),
                        delta=f"{res['duration_minutes']:.1f} min · {days_left}d left",
                    )
                    st.write(
                        {
                            "Airline": airline.replace("_", " "),
                            "Route": f"{source_city} → {destination_city}",
                            "Time Window": f"{departure_time} → {arrival_time}",
                            "Stops": STOP_LABELS.get(stops, stops),
                            "Model": res["model"],
                            "Currency": res["currency"],
                        }
                    )
                    render_prediction_advisory(travel_class, airline, res["predicted_price_inr"])
                    st.caption(
                        "Predicted airfare is an estimate based on historical training data. Actual fares may vary."
                    )
                except ValueError as exc:
                    st.error(f"Validation error: {exc}")
            else:
                st.info("Configure an itinerary on the left and click **Predict Airfare**.")

    # ------------------------------------------------------------------
    # Tab 2: Batch Prediction & CSV Upload
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Fare Prediction & Partial-Error Isolation")
        st.write(
            "Test multiple itineraries at once or upload a CSV containing the nine raw input columns "
            "(`airline`, `source_city`, `departure_time`, `stops`, `arrival_time`, `destination_city`, "
            "`class`, `duration`, `days_left`)."
        )

        uploaded_csv = st.file_uploader("Optional: Upload CSV of flight itineraries", type=["csv"])
        if uploaded_csv is not None:
            batch_records = pd.read_csv(uploaded_csv).to_dict(orient="records")
        else:
            batch_records = [
                {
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
                    "airline": "Vistara",
                    "source_city": "Kolkata",
                    "departure_time": "Morning",
                    "stops": "one",
                    "arrival_time": "Night",
                    "destination_city": "Delhi",
                    "class": "Business",
                    "duration": 13.5,
                    "days_left": 3,
                },
                {
                    "airline": "InvalidCarrier",
                    "source_city": "Delhi",
                    "departure_time": "Morning",
                    "stops": "zero",
                    "arrival_time": "Afternoon",
                    "destination_city": "Delhi",
                    "class": "Economy",
                    "duration": -1.0,
                    "days_left": 0,
                },
            ]

        if st.button("Run Batch Prediction", type="primary"):
            results_df = run_batch_with_isolation(batch_records)
            succeeded = int((results_df["Status"] == "success").sum())
            failed = int((results_df["Status"] == "error").sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Records", len(results_df))
            m2.metric("Succeeded", succeeded)
            m3.metric("Failed (Isolated)", failed)
            st.dataframe(results_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Tab 3: Verified Phase 5 Analytics
    # ------------------------------------------------------------------
    with tab_analytics:
        st.subheader("Verified Held-Out Evaluation & Error Analytics (60,031 Rows)")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test MAE", format_inr(frozen_row["mae_inr"]))
        k2.metric("Test RMSE", format_inr(frozen_row["rmse_inr"]))
        k3.metric("Test R²", f"{float(frozen_row['r2']):.6f}")
        k4.metric("Test Samples", f"{int(frozen_row['test_rows']):,}")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Baseline vs. Tuned Model Error (INR)**")
            comp_melt = comp_df.melt(
                id_vars="model_label",
                value_vars=["mae_inr", "rmse_inr"],
                var_name="Metric",
                value_name="INR",
            )
            comp_melt["Metric"] = comp_melt["Metric"].map({"mae_inr": "MAE", "rmse_inr": "RMSE"})
            chart_comp = (
                alt.Chart(comp_melt)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("model_label:N", title="Model", axis=alt.Axis(labelAngle=-18)),
                    y=alt.Y("INR:Q", title="Error (INR)"),
                    xOffset="Metric:N",
                    color=alt.Color("Metric:N", scale=alt.Scale(range=["#0284c7", "#0f766e"])),
                    tooltip=["model_label", "Metric", alt.Tooltip("INR:Q", format=",.2f")],
                )
                .properties(height=320)
            )
            st.altair_chart(chart_comp, use_container_width=True)

        with c_right:
            st.markdown("**Top 10 Validation Permutation Feature Importances**")
            top10 = imp_df.head(10).copy()
            chart_imp = (
                alt.Chart(top10)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("transformed_feature:N", sort="-x", title="Transformed Feature"),
                    x=alt.X("importance_rmse_increase:Q", title="RMSE Increase on Permutation (INR)"),
                    color=alt.Color(
                        "feature_origin:N",
                        title="Origin",
                        scale=alt.Scale(domain=["original", "engineered"], range=["#0284c7", "#f59e0b"]),
                    ),
                    tooltip=[
                        "transformed_feature",
                        "feature_origin",
                        "encoding_type",
                        alt.Tooltip("importance_rmse_increase:Q", format=",.2f"),
                        "importance_share_pct",
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(chart_imp, use_container_width=True)

        e1, e2, e3 = st.columns(3)
        for col_ui, seg_type, title in [
            (e1, "class", "Cabin-Class Errors (MAE & RMSE)"),
            (e2, "airline", "Airline-Level Errors (MAE & RMSE)"),
            (e3, "fare_range", "Fare-Bracket Errors (MAE & RMSE)"),
        ]:
            with col_ui:
                st.markdown(f"**{title}**")
                sub = err_df[err_df["segment_type"] == seg_type].melt(
                    id_vars="segment_value",
                    value_vars=["mae_inr", "rmse_inr"],
                    var_name="Metric",
                    value_name="INR",
                )
                sub["Metric"] = sub["Metric"].map({"mae_inr": "MAE", "rmse_inr": "RMSE"})
                ch = (
                    alt.Chart(sub)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("segment_value:N", title="", axis=alt.Axis(labelAngle=-22)),
                        y=alt.Y("INR:Q", title="INR"),
                        xOffset="Metric:N",
                        color=alt.Color("Metric:N", scale=alt.Scale(range=["#0ea5e9", "#0f766e"])),
                        tooltip=["segment_value", "Metric", alt.Tooltip("INR:Q", format=",.2f")],
                    )
                    .properties(height=280)
                )
                st.altair_chart(ch, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 4: Model Info & Limitations
    # ------------------------------------------------------------------
    with tab_model:
        col_m1, col_m2 = st.columns(2, gap="large")
        with col_m1:
            st.subheader("Frozen Phase 4 Pipeline Configuration")
            st.json(
                {
                    "selected_configuration": metadata["selected_configuration"],
                    "estimator_class": metadata["estimator_class"],
                    "n_estimators": est_params["n_estimators"],
                    "max_depth": est_params["max_depth"],
                    "min_samples_split": est_params["min_samples_split"],
                    "min_samples_leaf": est_params["min_samples_leaf"],
                    "max_features": est_params["max_features"],
                    "convert_duration_to_minutes": fe_meta["convert_duration_to_minutes"],
                    "last_minute_threshold_days": fe_meta["last_minute_threshold"],
                    "retained_engineered_features": fe_meta["retained_engineered_features"],
                    "transformed_feature_count": fe_meta["transformed_feature_count"],
                    "saved_size_mb": metadata["saved_size_mb"],
                }
            )
            st.info(
                "**Ordinal Encoding Caveat:** `class` (Economy → 0, Business → 1) and `stops` "
                "(zero → 0, one → 1, two_or_more → 2) use `OrdinalEncoder` to preserve category "
                "order for tree splits; they do not represent equal numerical distances."
            )

        with col_m2:
            st.subheader("Model Limitations & Advisory")
            st.markdown(
                """
                - **Higher Business-Class Error:** Business fares (`MAE ₹2,125.94`, `RMSE ₹4,249.99`) span a much wider range (`₹12,000–₹123,071`) than Economy fares (`MAE ₹672.14`, `RMSE ₹1,422.47`).
                - **Vistara Business Variance:** `Vistara_Business` shows higher error dispersion (`MAE ₹2,815.55`, `RMSE ₹4,963.59`) than `Air_India_Business` (`MAE ₹856.23`).
                - **High-Fare Uncertainty (> ₹70,000):** Rare fares above `₹70,000` (`2.11%` of test rows) show `MAE ₹8,237.39` and systematic under-prediction (`mean residual +₹7,237.60`) due to tree leaf averaging and missing flight-code/calendar-date attributes.
                - **Historical Snapshot:** Estimates reflect patterns observed in Kaggle `Clean_Dataset.csv` (`days_left` `1–49`) and are not guaranteed intervals or live airline ticket quotes.
                """
            )


if __name__ == "__main__":
    main()
