from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from config import (
    BASE_FEATURE_COLUMNS,
    CATEGORICAL_NOMINAL_COLUMNS,
    CLASS_ORDER,
    HIGH_CARDINALITY_ID_COLUMNS,
    INDEX_COLUMNS,
    NUMERIC_COLUMNS,
    ORDINAL_COLUMNS,
    RANDOM_STATE,
    STOPS_ORDER,
    TARGET_COLUMN,
    TEST_SIZE,
)


def clean_raw_dataframe(
    df: pd.DataFrame,
    drop_flight: bool = True,
    require_target: bool = True,
) -> pd.DataFrame:
    """Clean and validate a raw airfare DataFrame without altering target semantics.

    Parameters
    ----------
    df:
        Input DataFrame matching Clean_Dataset.csv columns.
    drop_flight:
        Whether to drop the high-cardinality ``flight`` code column (1,561 unique codes).
    require_target:
        Set to False when validating inference payloads that omit ``price``.
    """
    cleaned = df.copy()

    # Drop CSV export index column first so deduplication reflects true flight records
    index_cols_present = [col for col in INDEX_COLUMNS if col in cleaned.columns]
    if index_cols_present:
        cleaned = cleaned.drop(columns=index_cols_present)

    if require_target:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if drop_flight:
        flight_cols_present = [
            col for col in HIGH_CARDINALITY_ID_COLUMNS if col in cleaned.columns
        ]
        if flight_cols_present:
            cleaned = cleaned.drop(columns=flight_cols_present)

    required_cols = list(BASE_FEATURE_COLUMNS)
    if require_target:
        required_cols.append(TARGET_COLUMN)

    missing_cols = [col for col in required_cols if col not in cleaned.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Strip accidental leading/trailing whitespace on string columns
    for col in CATEGORICAL_NOMINAL_COLUMNS + ORDINAL_COLUMNS:
        cleaned[col] = cleaned[col].astype("string").str.strip()

    # Coerce numeric columns explicitly and validate
    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise")

    if require_target:
        cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="raise")

    return cleaned


def split_features_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictor columns from the target column."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame.")
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def make_price_bins(y: pd.Series, n_bins: int = 10) -> pd.Series:
    """Discretize continuous airfare target into quantile bins for stratified splitting."""
    return pd.qcut(y, q=n_bins, labels=False, duplicates="drop")


def make_price_binned_cv_splits(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 3,
    n_bins: int = 10,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate reproducible StratifiedKFold splits over fare-price quantile bins."""
    bins = make_price_bins(y, n_bins=n_bins)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(X, bins))


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    stratify_by_class: bool = True,
    stratify_by: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split cleaned DataFrame into reproducible train and test sets.

    Supports ``stratify_by='price_bins'`` (10-quantile fare bins),
    ``stratify_by='class'`` (default for Phase 3 parity), or ``'none'``.
    """
    X, y = split_features_target(df)
    mode = stratify_by if stratify_by is not None else ("class" if stratify_by_class else "none")
    if mode == "price_bins":
        stratify = make_price_bins(y, n_bins=10)
    elif mode == "class" and "class" in X.columns:
        stratify = X["class"]
    elif mode == "none":
        stratify = None
    else:
        raise ValueError(f"Unsupported stratify_by mode: {mode!r}")

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def build_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_COLUMNS,
    nominal_features: Sequence[str] = CATEGORICAL_NOMINAL_COLUMNS,
    ordinal_features: Sequence[str] = ORDINAL_COLUMNS,
    ordinal_categories: Sequence[Sequence[str]] = (STOPS_ORDER, CLASS_ORDER),
) -> ColumnTransformer:
    """Build a Scikit-learn ColumnTransformer for numeric, ordinal, and nominal features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[list(cats) for cats in ordinal_categories],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_features:
        transformers.append(("num", numeric_pipeline, list(numeric_features)))
    if ordinal_features:
        transformers.append(("ord", ordinal_pipeline, list(ordinal_features)))
    if nominal_features:
        transformers.append(("cat", nominal_pipeline, list(nominal_features)))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
