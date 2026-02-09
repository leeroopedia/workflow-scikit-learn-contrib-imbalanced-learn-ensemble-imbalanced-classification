#!/usr/bin/env python3
"""
Evaluate a trained ensemble classifier with detailed imbalanced metrics.

Produces balanced accuracy, geometric mean score, and a full imbalanced
classification report (per-class sensitivity, specificity, geometric mean,
IBA, and support).

Usage:
    python scripts/evaluate.py --dataset satimage --classifier balanced_random_forest
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.metrics import balanced_accuracy_score

from imblearn.metrics import (
    classification_report_imbalanced,
    geometric_mean_score,
)

from src.data.loader import load_benchmark_dataset
from src.models.classifiers import build_classifier, CLASSIFIER_REGISTRY
from src.models.preprocessing import build_preprocessor, build_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default="balanced_random_forest",
        choices=list(CLASSIFIER_REGISTRY.keys()),
        help="Classifier to evaluate (default: balanced_random_forest).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="satimage",
        help="Benchmark dataset name (default: satimage).",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Number of base estimators (default: 100).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()

    # Load data
    logger.info("Loading dataset '%s'...", args.dataset)
    X_train, X_test, y_train, y_test = load_benchmark_dataset(
        name=args.dataset,
        random_state=args.random_state,
    )

    # Build and train
    logger.info("Building and training %s...", args.classifier)
    preprocessor = build_preprocessor(X_train)
    classifier = build_classifier(
        name=args.classifier,
        params={"n_estimators": args.n_estimators, "random_state": args.random_state},
    )
    pipeline = build_pipeline(preprocessor, classifier)
    pipeline.fit(X_train, y_train)

    # Predict
    y_pred = pipeline.predict(X_test)

    # Metrics
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    geo_mean = geometric_mean_score(y_test, y_pred)

    print(f"\n{'=' * 60}")
    print(f"Classifier: {args.classifier}")
    print(f"Dataset:    {args.dataset}")
    print(f"{'=' * 60}")
    print(f"Balanced Accuracy: {bal_acc:.4f}")
    print(f"Geometric Mean:    {geo_mean:.4f}")
    print(f"\n{'Imbalanced Classification Report':^60}")
    print("-" * 60)
    print(classification_report_imbalanced(y_test, y_pred))

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
