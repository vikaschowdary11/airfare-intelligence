from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from config import (
    BASE_FEATURE_COLUMNS,
    BEST_MODEL_PATH,
    CATEGORICAL_NOMINAL_COLUMNS,
    CLASS_ORDER,
    DATASET_PATH,
    FIGURES_DIR,
    MODEL_COMPARISON_PATH,
    MODEL_METADATA_PATH,
    ORDINAL_COLUMNS,
    RANDOM_STATE,
    STOPS_ORDER,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_dataset
from src.evaluate import (
    compute_regression_metrics,
    plot_actual_vs_predicted_and_residuals,
    plot_model_comparison,
    save_model_comparison,
)
from src.feature_engineering import (
    ENGINEERED_FEATURE_COLUMNS,
    ENGINEERED_NOMINAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    build_feature_and_preprocessing_steps,
)
from src.preprocessing import clean_raw_dataframe, split_train_test


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Return the four baseline regression estimators for Phase 3 comparison."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=random_state,
        ),
    }


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Wrap feature engineering, ColumnTransformer preprocessing, and regressor in a Pipeline."""
    steps = build_feature_and_preprocessing_steps()
    steps.append(("regressor", estimator))
    return Pipeline(steps=steps)


def save_model_artifacts(
    best_pipeline: Pipeline,
    best_model_name: str,
    comparison_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_path: Path = BEST_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[Path, Path]:
    """Persist fitted Scikit-learn Pipeline via Joblib and write metadata JSON."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_path, compress=3)

    regressor = best_pipeline.named_steps["regressor"]
    preprocessor = best_pipeline.named_steps["preprocessor"]
    best_row = comparison_df.loc[comparison_df["model"] == best_model_name].iloc[0]

    categorical_options = {
        col: sorted(X_train[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_NOMINAL_COLUMNS
    }
    categorical_options["stops"] = list(STOPS_ORDER)
    categorical_options["class"] = list(CLASS_ORDER)

    numeric_ranges = {
        "duration": {
            "min": float(X_train["duration"].min()),
            "max": float(X_train["duration"].max()),
        },
        "days_left": {
            "min": int(X_train["days_left"].min()),
            "max": int(X_train["days_left"].max()),
        },
    }

    metadata = {
        "phase": "Phase 3 - Baseline Regression Comparison",
        "best_model_name": best_model_name,
        "estimator_class": type(regressor).__name__,
        "estimator_params": regressor.get_params(),
        "selection_criterion": "Lowest held-out test RMSE (tie-breaker: lowest MAE, highest R2)",
        "best_test_metrics": {
            "mae": float(best_row["mae"]),
            "rmse": float(best_row["rmse"]),
            "r2": float(best_row["r2"]),
        },
        "all_model_results": comparison_df.to_dict(orient="records"),
        "dataset_split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified_by": "class",
        },
        "features": {
            "target_column": TARGET_COLUMN,
            "base_features": list(BASE_FEATURE_COLUMNS),
            "engineered_features": list(ENGINEERED_FEATURE_COLUMNS),
            "engineered_nominal_features": list(ENGINEERED_NOMINAL_COLUMNS),
            "engineered_numeric_features": list(ENGINEERED_NUMERIC_COLUMNS),
            "ordinal_features": list(ORDINAL_COLUMNS),
            "ordinal_orders": {
                "stops": list(STOPS_ORDER),
                "class": list(CLASS_ORDER),
            },
            "transformed_feature_count": int(len(preprocessor.get_feature_names_out())),
            "transformed_feature_names": preprocessor.get_feature_names_out().tolist(),
        },
        "input_schema": {
            "categorical_options": categorical_options,
            "numeric_ranges": numeric_ranges,
        },
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return model_path, metadata_path


def run_training_pipeline(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    """Execute end-to-end Phase 3 training, evaluation, plotting, and model persistence."""
    raw_df = load_dataset(dataset_path)
    cleaned_df = clean_raw_dataframe(raw_df, drop_flight=True, require_target=True)
    X_train, X_test, y_train, y_test = split_train_test(
        cleaned_df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify_by_class=True,
    )

    candidates = get_candidate_models(random_state=RANDOM_STATE)
    fitted_pipelines: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}
    results: list[dict[str, Any]] = []

    for model_name, estimator in candidates.items():
        print(f"Training {model_name}...")
        start_time = time.perf_counter()
        pipeline = build_model_pipeline(estimator)
        pipeline.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start_time

        y_pred = pipeline.predict(X_test)
        metrics = compute_regression_metrics(y_test, y_pred)

        fitted_pipelines[model_name] = pipeline
        predictions[model_name] = y_pred
        results.append(
            {
                "model": model_name,
                "mae": round(metrics["mae"], 4),
                "rmse": round(metrics["rmse"], 4),
                "r2": round(metrics["r2"], 6),
                "train_time_sec": round(train_seconds, 2),
            }
        )
        print(
            f"  {model_name}: MAE={metrics['mae']:,.2f} | "
            f"RMSE={metrics['rmse']:,.2f} | R2={metrics['r2']:.6f} "
            f"({train_seconds:.2f}s)"
        )

    comparison_df = save_model_comparison(results, output_path=MODEL_COMPARISON_PATH)
    best_model_name = str(comparison_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_model_name]

    comparison_plot = plot_model_comparison(
        comparison_df,
        output_path=FIGURES_DIR / "06_model_comparison.png",
    )
    actual_pred_plot, residuals_plot = plot_actual_vs_predicted_and_residuals(
        predictions_by_model=predictions,
        y_test=y_test,
        actual_vs_pred_path=FIGURES_DIR / "07_actual_vs_predicted.png",
        residuals_path=FIGURES_DIR / "08_residual_plots.png",
    )

    model_path, metadata_path = save_model_artifacts(
        best_pipeline=best_pipeline,
        best_model_name=best_model_name,
        comparison_df=comparison_df,
        X_train=X_train,
        X_test=X_test,
    )

    return {
        "comparison_df": comparison_df,
        "best_model_name": best_model_name,
        "model_path": model_path,
        "metadata_path": metadata_path,
        "figures": [comparison_plot, actual_pred_plot, residuals_plot],
    }


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("\nModel Comparison (Test Set):")
    print(summary["comparison_df"].to_string(index=False))
    print(f"\nBest Model: {summary['best_model_name']}")
    print(f"Saved model to: {summary['model_path']}")
    print(f"Saved metadata to: {summary['metadata_path']}")
