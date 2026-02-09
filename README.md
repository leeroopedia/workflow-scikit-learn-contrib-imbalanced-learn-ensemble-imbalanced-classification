# Ensemble Imbalanced Classification

> Train imbalance-aware ensemble classifiers that internally balance each bootstrap sample or boosting iteration, eliminating the need for a separate resampling step.

## Overview

### What is this?

This workflow demonstrates how to use **imbalanced-learn**'s ensemble classifiers as drop-in replacements for scikit-learn's standard ensemble methods. Instead of manually resampling data before training, these classifiers integrate under-sampling directly into the ensemble learning process — each base learner trains on a balanced subset of the data.

### Why use this?

Standard classifiers trained on imbalanced datasets are biased toward predicting the majority class. While you *can* add a separate resampling step (e.g., SMOTE) before training, imbalanced-learn's ensemble classifiers handle this automatically. Each base estimator in the ensemble sees a different balanced view of the data, producing diverse learners that collectively reduce majority-class bias. This approach is simpler than building a full resampling pipeline and often generalizes better.

### When to use this?

Use this workflow when:

- Your dataset has significant class imbalance (e.g., 10:1 or worse)
- You want a self-contained classifier that handles imbalance internally
- Tree-based or boosting models are appropriate for your problem
- You need to compare multiple ensemble strategies on imbalanced data

**Example use cases:**

- Fraud detection where fraudulent transactions are rare
- Medical diagnosis with low-prevalence conditions
- Manufacturing defect detection
- Satellite image classification with rare land-cover types

---

## Quick Start

### Prerequisites

- Python 3.10+
- No special hardware required (CPU-only)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-scikit-learn-contrib-imbalanced-learn-ensemble-imbalanced-classification.git
cd workflow-scikit-learn-contrib-imbalanced-learn-ensemble-imbalanced-classification
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train a single classifier with default settings (BalancedRandomForest on satimage)
python scripts/train.py

# Train with a config file
python scripts/train.py --config config/default.yaml

# Compare all ensemble classifiers against baselines
python scripts/compare.py --dataset satimage

# Get a detailed evaluation report
python scripts/evaluate.py --classifier balanced_random_forest --dataset satimage
```

---

## Project Structure

```
workflow-...-ensemble-imbalanced-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default single-classifier config
│   └── compare_all.yaml          # Config for comparing all classifiers
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py             # Dataset loading (Zenodo benchmarks, OpenML, synthetic)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── classifiers.py        # Classifier registry and factory
│   │   └── preprocessing.py      # ColumnTransformer construction
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py            # Balanced accuracy, geometric mean, comparison
│   └── utils/
│       ├── __init__.py
│       └── config.py             # YAML config loading
├── scripts/
│   ├── train.py                  # Train a single ensemble classifier
│   ├── compare.py                # Compare all classifiers against baselines
│   └── evaluate.py               # Detailed evaluation with classification report
└── tests/
    ├── __init__.py
    └── test_classifiers.py       # Unit tests for classifier construction and evaluation
```

**Why this structure?** This is an ML training/evaluation workflow, so the code is organized by responsibility: data loading, model construction, and evaluation. The `scripts/` directory provides clear entry points for each stage of the workflow. Configuration is separated from code so experiments can be reproduced by swapping config files.

---

## Configuration

Configuration files live in `config/` and use YAML format. You can also override settings via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.source` | Dataset source: `benchmark`, `openml`, or `synthetic` | `benchmark` |
| `data.name` | Dataset name (e.g., `satimage`, `oil`, `letter_img`) | `satimage` |
| `data.test_size` | Fraction of data reserved for testing | `0.25` |
| `classifier.name` | Ensemble classifier to use | `balanced_random_forest` |
| `classifier.params.n_estimators` | Number of base estimators in the ensemble | `100` |
| `classifier.params.sampling_strategy` | How to balance classes (`all`, `auto`, or dict) | `all` |
| `classifier.params.n_jobs` | Number of parallel jobs (`-1` = all cores) | `-1` |

---

## Detailed Usage

### Available Classifiers

| Classifier | Description | Best For |
|------------|-------------|----------|
| `balanced_random_forest` | Random forest with per-tree under-sampling | General purpose; best speed/performance balance |
| `balanced_bagging` | Bagging with per-bag resampling; any base estimator | When you need a custom base estimator |
| `easy_ensemble` | Bag of AdaBoost classifiers on balanced subsets | Boosting-based approach |
| `rusboost` | AdaBoost with per-iteration random under-sampling | Boosting with explicit RUS integration |

### Step-by-Step Guide

**1. Data Loading and Splitting**

```bash
# Use a benchmark dataset from imblearn's Zenodo repository
python scripts/train.py --dataset satimage

# Or specify in config
# data:
#   source: benchmark
#   name: satimage
```

**2. Training a Single Classifier**

```bash
# Train BalancedRandomForest with 200 estimators
python scripts/train.py --classifier balanced_random_forest --n-estimators 200

# Train RUSBoost
python scripts/train.py --classifier rusboost --n-estimators 50
```

**3. Comparing Classifiers**

```bash
# Compare all balanced classifiers against standard baselines
python scripts/compare.py --dataset satimage

# With confusion matrix plots
python scripts/compare.py --dataset satimage --plot --output-dir outputs/
```

**4. Detailed Evaluation**

```bash
# Get per-class sensitivity, specificity, geometric mean, and IBA
python scripts/evaluate.py --classifier balanced_random_forest --dataset satimage
```

### Advanced Options

All scripts support `--help` for full option listing:

```bash
python scripts/train.py --help
python scripts/compare.py --help
python scripts/evaluate.py --help
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

The project follows standard Python conventions with type hints on all function signatures.

---

## References

- [imbalanced-learn documentation](https://imbalanced-learn.org/stable/)
- [imbalanced-learn ensemble module](https://imbalanced-learn.org/stable/references/ensemble.html)
- [scikit-learn ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html)
- [imbalanced-learn GitHub repository](https://github.com/scikit-learn-contrib/imbalanced-learn)

---

## License

MIT
