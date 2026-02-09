"""
Imbalance-aware ensemble classifier construction and configuration.

Provides a registry of available ensemble classifiers from imbalanced-learn
and a factory function for building them with user-specified parameters.
"""

import logging
from typing import Any, Dict, Optional

from imblearn.ensemble import (
    BalancedBaggingClassifier,
    BalancedRandomForestClassifier,
    EasyEnsembleClassifier,
    RUSBoostClassifier,
)

logger = logging.getLogger(__name__)

CLASSIFIER_REGISTRY: Dict[str, type] = {
    "balanced_random_forest": BalancedRandomForestClassifier,
    "balanced_bagging": BalancedBaggingClassifier,
    "easy_ensemble": EasyEnsembleClassifier,
    "rusboost": RUSBoostClassifier,
}


def build_classifier(
    name: str = "balanced_random_forest",
    params: Optional[Dict[str, Any]] = None,
) -> Any:
    """Build and return a configured ensemble classifier.

    Args:
        name: One of 'balanced_random_forest', 'balanced_bagging',
            'easy_ensemble', or 'rusboost'.
        params: Optional dict of keyword arguments passed to the classifier
            constructor, overriding defaults.

    Returns:
        An unfitted imbalanced-learn ensemble classifier instance.

    Raises:
        ValueError: If the classifier name is not in the registry.
    """
    if name not in CLASSIFIER_REGISTRY:
        raise ValueError(
            f"Unknown classifier '{name}'. "
            f"Available: {list(CLASSIFIER_REGISTRY.keys())}"
        )

    defaults = _get_defaults(name)
    if params:
        defaults.update(params)

    cls = CLASSIFIER_REGISTRY[name]
    logger.info("Building classifier: %s with params: %s", name, defaults)
    return cls(**defaults)


def _get_defaults(name: str) -> Dict[str, Any]:
    """Return sensible default parameters for each classifier."""
    if name == "balanced_random_forest":
        return {
            "n_estimators": 100,
            "sampling_strategy": "all",
            "replacement": True,
            "bootstrap": False,
            "random_state": 42,
            "n_jobs": -1,
        }
    elif name == "balanced_bagging":
        return {
            "n_estimators": 50,
            "random_state": 42,
            "n_jobs": -1,
        }
    elif name == "easy_ensemble":
        return {
            "n_estimators": 10,
            "random_state": 42,
            "n_jobs": -1,
        }
    elif name == "rusboost":
        return {
            "n_estimators": 50,
            "learning_rate": 1.0,
            "random_state": 42,
        }
    return {}
