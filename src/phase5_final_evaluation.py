"""Phase 5: Frozen Phase 4 Random Forest verification and final held-out test evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    BEST_MODEL_PATH,
    DATASET_PATH,
    MODEL_COMPARISON_PATH,
    PHASE4_REPORTS_DIR,
    PHASE5_FIGURES_DIR,
    PHASE5_REPORTS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    TUNED_MODEL_METADATA_PATH,
    TUNED_MODEL_PATH,
)
from src.data_loader import load_dataset
from src.evaluate import compute_regression_metrics
from src.preprocessing import clean_raw_dataframe, split_train_test

EXPECTED_RF_PARAMS = {
    "n_estimators": 80,
    "max_depth": 28,
    "min_samples_split": 10,
    "min_samples_leaf": 2,
    "max_features": 0.8,
}
EXPECTED_ENGINEERED = (
    "airline_class",
    "is_nonstop",
    "is_last_minute",
    "days_left_inv",
    "duration_per_stop",
)


def verify_frozen_phase4_artifact(
    model_path: Path = TUNED_MODEL_PATH,
    metadata_path: Path = TUNED_MODEL_METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load and verify the frozen Phase 4 pipeline matches approved specifications."""
    pipeline = joblib.load(model_path)
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    expected_steps = ["feature_engineering", "preprocessor", "regressor"]
    if list(pipeline.named_steps.keys()) != expected_steps:
        raise ValueError(f"Unexpected pipeline steps: {list(pipeline.named_steps.keys())}")

    fe = pipeline.named_steps["feature_engineering"]
    reg = pipeline.named_steps["regressor"]
    reg_params = reg.get_params()

    for key, expected_val in EXPECTED_RF_PARAMS.items():
        if reg_params.get(key) != expected_val:
            raise ValueError(f"Frozen RF param mismatch for {key}: {reg_params.get(key)} != {expected_val}")

    if not getattr(fe, "convert_duration_to_minutes", False):
        raise ValueError("Frozen pipeline must have convert_duration_to_minutes=True.")
    if getattr(fe, "last_minute_threshold", None) != 7:
        raise ValueError("Frozen pipeline must have last_minute_threshold=7.")
    if tuple(getattr(fe, "enabled_engineered_features", ())) != EXPECTED_ENGINEERED:
        raise ValueError("Frozen pipeline engineered features do not match approved set.")

    meta_fe = metadata["feature_engineering"]
    if (
        meta_fe["convert_duration_to_minutes"] is not True
        or meta_fe["last_minute_threshold"] != 7
        or tuple(meta_fe["retained_engineered_features"]) != EXPECTED_ENGINEERED
        or int(metadata.get("compress_level", -1)) != 6
    ):
        raise ValueError("Metadata feature/compression settings do not match serialized pipeline.")

    return pipeline, metadata


def run_phase5_final_evaluation(
    dataset_path: Path = DATASET_PATH,
    output_csv: Path = PHASE5_REPORTS_DIR / "phase5_final_model_comparison.csv",
    comparison_fig_path: Path = PHASE5_FIGURES_DIR / "03_phase5_model_comparison.png",
) -> dict[str, Any]:
    """Evaluate frozen Phase 4 pipeline on all 60,031 test rows and build comparison table."""
    pipeline, metadata = verify_frozen_phase4_artifact()

    raw_df = load_dataset(dataset_path)
    cleaned_df = clean_raw_dataframe(raw_df, drop_flight=True, require_target=True)
    X_train, X_test, _, y_test = split_train_test(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify_by="class",
    )
    if len(X_test) != 60031:
        raise ValueError(f"Expected 60,031 test rows, observed {len(X_test)}.")

    t0 = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    pred_ms = (time.perf_counter() - t0) * 1000.0
    metrics = compute_regression_metrics(y_test, y_pred)

    meta_metrics = metadata["test_metrics"]
    for m_key in ("mae", "rmse", "r2"):
        if abs(metrics[m_key] - float(meta_metrics[m_key])) > 1e-3:
            raise ValueError(
                f"Metric verification mismatch for {m_key}: {metrics[m_key]} vs metadata {meta_metrics[m_key]}"
            )

    tuned_bytes = TUNED_MODEL_PATH.stat().st_size
    tuned_mib = tuned_bytes / (1024 * 1024)
    p3_rf_bytes = BEST_MODEL_PATH.stat().st_size if BEST_MODEL_PATH.exists() else None
    p3_rf_mib = p3_rf_bytes / (1024 * 1024) if p3_rf_bytes is not None else np.nan

    p3_df = pd.read_csv(MODEL_COMPARISON_PATH)
    p4_df = pd.read_csv(PHASE4_REPORTS_DIR / "baseline_vs_tuned_comparison.csv")

    p3_rf = p3_df.loc[p3_df["model"] == "Random Forest"].iloc[0]
    p3_dt = p3_df.loc[p3_df["model"] == "Decision Tree"].iloc[0]
    p4_dt = p4_df.loc[p4_df["label"] == "P4 Tuned Decision Tree"].iloc[0]

    rows = [
        {
            "model_label": "Phase 4 Tuned Random Forest (Frozen)",
            "phase": "Phase 4/5",
            "estimator": "RandomForestRegressor",
            "test_rows": int(len(X_test)),
            "mae_inr": round(metrics["mae"], 4),
            "rmse_inr": round(metrics["rmse"], 4),
            "r2": round(metrics["r2"], 6),
            "train_time_sec": float(meta_metrics["train_time_sec"]),
            "predict_ms_total": round(pred_ms, 2),
            "predict_ms_per_1k": round(pred_ms / (len(X_test) / 1000.0), 3),
            "artifact_size_bytes": int(tuned_bytes),
            "artifact_size_mib": round(tuned_mib, 2),
        },
        {
            "model_label": "Phase 3 Baseline Random Forest",
            "phase": "Phase 3",
            "estimator": "RandomForestRegressor",
            "test_rows": int(len(X_test)),
            "mae_inr": float(p3_rf["mae"]),
            "rmse_inr": float(p3_rf["rmse"]),
            "r2": float(p3_rf["r2"]),
            "train_time_sec": float(p3_rf["train_time_sec"]),
            "predict_ms_total": np.nan,
            "predict_ms_per_1k": np.nan,
            "artifact_size_bytes": int(p3_rf_bytes) if p3_rf_bytes is not None else np.nan,
            "artifact_size_mib": round(p3_rf_mib, 2) if p3_rf_bytes is not None else np.nan,
        },
        {
            "model_label": "Phase 4 Tuned Decision Tree",
            "phase": "Phase 4",
            "estimator": "DecisionTreeRegressor",
            "test_rows": int(len(X_test)),
            "mae_inr": float(p4_dt["test_mae"]),
            "rmse_inr": float(p4_dt["test_rmse"]),
            "r2": float(p4_dt["test_r2"]),
            "train_time_sec": float(p4_dt["train_time_sec"]),
            "predict_ms_total": float(p4_dt["predict_ms_total"]),
            "predict_ms_per_1k": round(float(p4_dt["predict_ms_total"]) / (len(X_test) / 1000.0), 3),
            "artifact_size_bytes": np.nan,
            "artifact_size_mib": np.nan,
        },
        {
            "model_label": "Phase 3 Baseline Decision Tree",
            "phase": "Phase 3",
            "estimator": "DecisionTreeRegressor",
            "test_rows": int(len(X_test)),
            "mae_inr": float(p3_dt["mae"]),
            "rmse_inr": float(p3_dt["rmse"]),
            "r2": float(p3_dt["r2"]),
            "train_time_sec": float(p3_dt["train_time_sec"]),
            "predict_ms_total": np.nan,
            "predict_ms_per_1k": np.nan,
            "artifact_size_bytes": np.nan,
            "artifact_size_mib": np.nan,
        },
    ]

    comp_df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(output_csv, index=False)

    # Comparison Visualization
    comparison_fig_path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    palette = ["#0f766e", "#0284c7", "#7c3aed", "#64748b"]

    for ax, col, title, fmt in [
        (axes[0], "mae_inr", "Held-Out Test MAE (INR) - Lower is Better", "{:,.2f}"),
        (axes[1], "rmse_inr", "Held-Out Test RMSE (INR) - Lower is Better", "{:,.2f}"),
        (axes[2], "r2", "Held-Out Test R² - Higher is Better", "{:.4f}"),
    ]:
        bars = ax.bar(comp_df["model_label"], comp_df[col], color=palette)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=22)
        for bar, val in zip(bars, comp_df[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    axes[2].set_ylim(0.96, 0.995)
    plt.tight_layout()
    fig.savefig(comparison_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "comparison_df": comp_df,
        "test_metrics": metrics,
        "predict_ms_total": round(pred_ms, 2),
        "artifact_bytes": tuned_bytes,
        "artifact_mib": round(tuned_mib, 2),
        "output_csv": output_csv,
        "figure": comparison_fig_path,
    }


if __name__ == "__main__":
    res = run_phase5_final_evaluation()
    print(res["comparison_df"].to_string(index=False))
    print(
        f"\nVerified frozen artifact: {res['artifact_mib']} MiB ({res['artifact_bytes']} bytes) | "
        f"Test predict={res['predict_ms_total']} ms"
    )
