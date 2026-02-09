#!/usr/bin/env python3
"""
Compare all imbalanced-learn ensemble classifiers against standard baselines.

Trains each ensemble classifier and a standard scikit-learn baseline on the
same dataset, then prints a comparison table of balanced accuracy and
geometric mean scores.

Usage:
    python scripts/compare.py --config config/compare_all.yaml
    python scripts/compare.py --dataset satimage
    python scripts/compare.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    RandomForestClassifier,
)
from sklearn.tree import DecisionTreeClassifier

from src.data.loader import load_benchmark_dataset
from src.evaluation.metrics import compare_classifiers
from src.models.classifiers import build_classifier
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
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="satimage",
        help="Benchmark dataset name (default: satimage).",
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
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate confusion matrix plots.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for saving plots (default: outputs).",
    )
    args = parser.parse_args()

    # Load config if provided
    if args.config:
        config = load_config(args.config)
    else:
        config = {}

    data_cfg = config.get("data", {})
    classifiers_cfg = config.get("classifiers", {})
    eval_cfg = config.get("evaluation", {})

    dataset_name = data_cfg.get("name", args.dataset)
    test_size = data_cfg.get("test_size", args.test_size)
    random_state = data_cfg.get("random_state", args.random_state)
    plot = eval_cfg.get("plot_confusion_matrix", args.plot)
    output_dir = eval_cfg.get("output_dir", args.output_dir)

    # Load data
    logger.info("Loading dataset '%s'...", dataset_name)
    X_train, X_test, y_train, y_test = load_benchmark_dataset(
        name=dataset_name,
        test_size=test_size,
        random_state=random_state,
    )

    # Build classifiers: baselines + balanced ensembles
    classifiers = {}

    # Baselines (standard scikit-learn)
    classifiers["Decision Tree (baseline)"] = DecisionTreeClassifier(
        random_state=random_state
    )
    classifiers["Random Forest (baseline)"] = RandomForestClassifier(
        n_estimators=100, random_state=random_state, n_jobs=-1
    )
    classifiers["Bagging (baseline)"] = BaggingClassifier(
        n_estimators=50, random_state=random_state, n_jobs=-1
    )

    # Balanced ensembles
    for name in ["balanced_random_forest", "balanced_bagging", "easy_ensemble", "rusboost"]:
        params = classifiers_cfg.get(name)
        clf = build_classifier(name=name, params=params)
        display_name = name.replace("_", " ").title()
        classifiers[display_name] = clf

    # Train and evaluate all
    results = compare_classifiers(
        classifiers=classifiers,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        plot_confusion=plot,
        output_path=output_dir if plot else None,
    )

    # Final summary
    print("\n" + "=" * 62)
    print(f"{'Classifier':<35} {'Bal. Acc.':>12} {'Geo. Mean':>12}")
    print("-" * 62)
    for r in results:
        print(f"{r['name']:<35} {r['balanced_accuracy']:>12.4f} {r['geometric_mean']:>12.4f}")
    print("=" * 62)

    logger.info("Comparison complete.")


if __name__ == "__main__":
    main()
