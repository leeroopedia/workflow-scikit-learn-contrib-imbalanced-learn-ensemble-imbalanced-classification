"""
Evaluation metrics for imbalanced classification.

Uses balanced accuracy, geometric mean score, and confusion matrix
visualization to assess classifiers trained on imbalanced datasets.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import balanced_accuracy_score, ConfusionMatrixDisplay

from imblearn.metrics import geometric_mean_score

logger = logging.getLogger(__name__)


def evaluate_model(
    classifier: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    classifier_name: str = "classifier",
) -> Dict[str, float]:
    """Evaluate a fitted classifier on a test set.

    Computes balanced accuracy and geometric mean score.

    Args:
        classifier: A fitted classifier (or Pipeline) with a predict method.
        X_test: Test features.
        y_test: True test labels.
        classifier_name: Human-readable name for logging.

    Returns:
        Dict with 'balanced_accuracy' and 'geometric_mean' scores.
    """
    y_pred = classifier.predict(X_test)

    bal_acc = balanced_accuracy_score(y_test, y_pred)
    geo_mean = geometric_mean_score(y_test, y_pred)

    logger.info(
        "%s - Balanced Accuracy: %.4f | Geometric Mean: %.4f",
        classifier_name,
        bal_acc,
        geo_mean,
    )

    return {
        "balanced_accuracy": bal_acc,
        "geometric_mean": geo_mean,
    }


def compare_classifiers(
    classifiers: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    plot_confusion: bool = False,
    output_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Train and evaluate multiple classifiers, returning a comparison table.

    Args:
        classifiers: Dict mapping classifier names to unfitted estimators.
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: True test labels.
        plot_confusion: Whether to generate confusion matrix plots.
        output_path: Directory to save confusion matrix images (if plotting).

    Returns:
        List of dicts with 'name', 'balanced_accuracy', and 'geometric_mean'.
    """
    results = []

    for name, clf in classifiers.items():
        logger.info("Training %s...", name)
        clf.fit(X_train, y_train)

        scores = evaluate_model(clf, X_test, y_test, classifier_name=name)
        results.append({"name": name, **scores})

        if plot_confusion:
            _plot_confusion_matrix(clf, X_test, y_test, name, output_path)

    # Print summary table
    logger.info("=" * 60)
    logger.info("%-35s %12s %12s", "Classifier", "Bal. Acc.", "Geo. Mean")
    logger.info("-" * 60)
    for r in results:
        logger.info(
            "%-35s %12.4f %12.4f",
            r["name"],
            r["balanced_accuracy"],
            r["geometric_mean"],
        )
    logger.info("=" * 60)

    return results


def _plot_confusion_matrix(
    clf: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    name: str,
    output_path: Optional[str] = None,
) -> None:
    """Generate and optionally save a confusion matrix plot."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay.from_estimator(clf, X_test, y_test, ax=ax, colorbar=False)
        ax.set_title(name)
        fig.tight_layout()

        if output_path:
            from pathlib import Path
            out_dir = Path(output_path)
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = out_dir / f"confusion_matrix_{name.replace(' ', '_')}.png"
            fig.savefig(filename, dpi=150)
            logger.info("Saved confusion matrix to %s", filename)

        plt.close(fig)
    except ImportError:
        logger.warning("matplotlib not available; skipping confusion matrix plot.")
