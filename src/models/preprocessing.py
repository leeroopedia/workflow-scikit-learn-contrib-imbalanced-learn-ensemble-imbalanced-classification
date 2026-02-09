"""
Preprocessing utilities for ensemble classifiers.

Tree-based ensembles require only ordinal encoding for categorical features.
This module provides helpers to build appropriate ColumnTransformer pipelines.
"""

import logging
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder

logger = logging.getLogger(__name__)


def build_preprocessor(X_train: Any) -> ColumnTransformer:
    """Build a ColumnTransformer suited for tree-based ensemble classifiers.

    Numerical columns receive mean imputation. Categorical columns receive
    constant imputation followed by ordinal encoding.

    Args:
        X_train: Training data (DataFrame or array). If a DataFrame with
            mixed dtypes, categorical and numerical columns are auto-detected.

    Returns:
        A fitted-ready ColumnTransformer instance.
    """
    has_categories = hasattr(X_train, "dtypes") and any(
        str(dt) == "category" or str(dt) == "object"
        for dt in X_train.dtypes
    )

    if has_categories:
        logger.info("Mixed-type data detected; building column transformer.")
        num_pipe = make_pipeline(
            SimpleImputer(strategy="mean", add_indicator=True),
        )
        cat_pipe = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ("num", num_pipe, selector(dtype_include="number")),
                ("cat", cat_pipe, selector(dtype_include=["category", "object"])),
            ],
            n_jobs=2,
        )
    else:
        logger.info("Numerical-only data detected; using simple imputation.")
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    SimpleImputer(strategy="mean"),
                    selector(dtype_include="number") if hasattr(X_train, "dtypes") else list(range(X_train.shape[1])),
                ),
            ],
            remainder="passthrough",
        )

    return preprocessor


def build_pipeline(preprocessor: ColumnTransformer, classifier: Any) -> Pipeline:
    """Combine a preprocessor and classifier into a scikit-learn Pipeline.

    Args:
        preprocessor: A ColumnTransformer for feature preprocessing.
        classifier: An imbalanced-learn ensemble classifier.

    Returns:
        A scikit-learn Pipeline ready for fitting.
    """
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
