#!/usr/bin/env python3
"""
Train a single imbalanced-aware ensemble classifier.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --classifier balanced_random_forest --dataset satimage
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_benchmark_dataset, load_dataset
from src.evaluation.metrics import evaluate_model
from src.models.classifiers import build_classifier, CLASSIFIER_REGISTRY
from src.models.preprocessing import build_preprocessor, build_pipeline
from src.utils.config import load_config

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
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file.",
    )
    parser.add_argument(
        "--classifier",
        type=str,
        default="balanced_random_forest",
        choices=list(CLASSIFIER_REGISTRY.keys()),
        help="Ensemble classifier to train (default: balanced_random_forest).",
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
        default=None,
        help="Number of base estimators (overrides config).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of data for testing (default: 0.25).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()

    # Load config if provided
    if args.config:
        config = load_config(args.config)
    else:
        config = {}

    # Resolve settings (CLI overrides config)
    data_cfg = config.get("data", {})
    clf_cfg = config.get("classifier", {})
    eval_cfg = config.get("evaluation", {})

    dataset_name = data_cfg.get("name", args.dataset)
    test_size = data_cfg.get("test_size", args.test_size)
    random_state = data_cfg.get("random_state", args.random_state)
    source = data_cfg.get("source", "benchmark")

    clf_name = clf_cfg.get("name", args.classifier)
    clf_params = clf_cfg.get("params", {})
    if args.n_estimators is not None:
        clf_params["n_estimators"] = args.n_estimators

    # Step 1: Data Loading and Splitting
    logger.info("Step 1: Loading dataset '%s'...", dataset_name)
    if source == "benchmark":
        X_train, X_test, y_train, y_test = load_benchmark_dataset(
            name=dataset_name,
            test_size=test_size,
            random_state=random_state,
        )
    else:
        X_train, X_test, y_train, y_test = load_dataset(
            source=source,
            name=dataset_name,
            test_size=test_size,
            random_state=random_state,
        )

    # Step 2: Preprocessing
    logger.info("Step 2: Building preprocessor...")
    preprocessor = build_preprocessor(X_train)

    # Step 3: Classifier Selection and Configuration
    logger.info("Step 3: Configuring classifier '%s'...", clf_name)
    classifier = build_classifier(name=clf_name, params=clf_params if clf_params else None)

    # Build full pipeline
    pipeline = build_pipeline(preprocessor, classifier)

    # Step 4: Training
    logger.info("Step 4: Training...")
    pipeline.fit(X_train, y_train)
    logger.info("Training complete.")

    # Step 5: Evaluation
    logger.info("Step 5: Evaluating on test set...")
    scores = evaluate_model(pipeline, X_test, y_test, classifier_name=clf_name)

    print(f"\nResults for {clf_name}:")
    print(f"  Balanced Accuracy: {scores['balanced_accuracy']:.4f}")
    print(f"  Geometric Mean:    {scores['geometric_mean']:.4f}")

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
