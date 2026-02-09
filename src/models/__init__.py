"""Ensemble classifier construction and configuration."""

from .classifiers import build_classifier, CLASSIFIER_REGISTRY

__all__ = ["build_classifier", "CLASSIFIER_REGISTRY"]
