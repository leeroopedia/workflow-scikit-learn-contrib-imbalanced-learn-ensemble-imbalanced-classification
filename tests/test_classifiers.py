"""Tests for ensemble classifier construction and evaluation."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from src.models.classifiers import build_classifier, CLASSIFIER_REGISTRY
from src.evaluation.metrics import evaluate_model


@pytest.fixture
def imbalanced_data():
    """Generate a small imbalanced dataset for testing."""
    X, y = make_classification(
        n_samples=500,
        n_features=10,
        n_informative=5,
        weights=[0.9, 0.1],
        random_state=42,
    )
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


class TestBuildClassifier:
    def test_all_classifiers_build(self):
        """Every registered classifier should be constructable."""
        for name in CLASSIFIER_REGISTRY:
            clf = build_classifier(name)
            assert clf is not None
            assert hasattr(clf, "fit")
            assert hasattr(clf, "predict")

    def test_unknown_classifier_raises(self):
        with pytest.raises(ValueError, match="Unknown classifier"):
            build_classifier("nonexistent_classifier")

    def test_custom_params(self):
        clf = build_classifier(
            "balanced_random_forest",
            params={"n_estimators": 5, "random_state": 0},
        )
        assert clf.n_estimators == 5
        assert clf.random_state == 0


class TestEvaluateModel:
    def test_evaluate_returns_scores(self, imbalanced_data):
        X_train, X_test, y_train, y_test = imbalanced_data
        clf = build_classifier(
            "balanced_random_forest",
            params={"n_estimators": 5, "random_state": 42},
        )
        clf.fit(X_train, y_train)
        scores = evaluate_model(clf, X_test, y_test)

        assert "balanced_accuracy" in scores
        assert "geometric_mean" in scores
        assert 0.0 <= scores["balanced_accuracy"] <= 1.0
        assert 0.0 <= scores["geometric_mean"] <= 1.0
