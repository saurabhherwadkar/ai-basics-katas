# =============================================================================
# Classification Main Entry Point
# =============================================================================
# Demonstrates logistic regression, KNN, and decision tree classification
# using synthetic datasets.
# =============================================================================

import numpy as np
from sklearn.datasets import make_classification, make_moons
from sklearn.model_selection import train_test_split

from src.logger_setup import setup_logger
from src.classification.logistic_classifier import LogisticClassifier
from src.classification.knn_classifier import KNNClassifier
from src.classification.decision_tree_classifier import DecisionTreeBuilder

# Initialize module-level logger
logger = setup_logger(__name__)


def generate_binary_data(n_samples=300):
    """
    Generate a binary classification dataset.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test) arrays.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=4,
        n_informative=3,
        n_redundant=1,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    logger.info("Generated binary dataset: %d train, %d test", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


def generate_multiclass_data(n_samples=400, n_classes=3):
    """
    Generate a multiclass classification dataset.

    Parameters
    ----------
    n_samples : int
        Number of samples.
    n_classes : int
        Number of classes.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test) arrays.
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=5,
        n_informative=4,
        n_redundant=1,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    logger.info("Generated multiclass dataset: %d train, %d test", len(X_train), len(X_test))
    return X_train, X_test, y_train, y_test


def run_logistic_regression_demo():
    """Demonstrate logistic regression classification."""
    logger.info("=" * 60)
    logger.info("LOGISTIC REGRESSION DEMO")
    logger.info("=" * 60)

    X_train, X_test, y_train, y_test = generate_binary_data()

    # Train classifier
    classifier = LogisticClassifier(C=1.0)
    classifier.fit(X_train, y_train)

    # Evaluate
    results = classifier.evaluate(X_test, y_test)
    logger.info("Accuracy: %.4f", results["accuracy"])

    # Demonstrate threshold tuning
    for threshold in [0.3, 0.5, 0.7]:
        preds = classifier.predict_with_threshold(X_test, threshold=threshold)
        acc = np.mean(preds == y_test)
        logger.info("Threshold=%.1f: accuracy=%.4f", threshold, acc)

    return results


def run_knn_demo():
    """Demonstrate KNN classification and k-optimization."""
    logger.info("=" * 60)
    logger.info("K-NEAREST NEIGHBORS DEMO")
    logger.info("=" * 60)

    X_train, X_test, y_train, y_test = generate_binary_data()

    # Train with default k
    knn = KNNClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    accuracy = knn.evaluate(X_test, y_test)
    logger.info("Default k=5 accuracy: %.4f", accuracy)

    # Find optimal k
    optimal_result = knn.find_optimal_k(X_train, y_train, cv=5)
    logger.info("Optimal k: %d", optimal_result["best_k"])

    return optimal_result


def run_decision_tree_demo():
    """Demonstrate decision tree classification."""
    logger.info("=" * 60)
    logger.info("DECISION TREE DEMO")
    logger.info("=" * 60)

    X_train, X_test, y_train, y_test = generate_multiclass_data()

    # Train with controlled depth
    tree = DecisionTreeBuilder(max_depth=5)
    feature_names = ["feat_1", "feat_2", "feat_3", "feat_4", "feat_5"]
    tree.fit(X_train, y_train, feature_names=feature_names)

    # Evaluate
    predictions = tree.predict(X_test)
    accuracy = np.mean(predictions == y_test)
    logger.info("Decision tree accuracy: %.4f", accuracy)

    # Feature importances
    importances = tree.get_feature_importances()
    for entry in importances:
        logger.info("  %s: %.4f", entry["feature"], entry["importance"])

    # Tree stats
    stats = tree.get_tree_stats()
    logger.info("Tree depth: %d, leaves: %d", stats["depth"], stats["n_leaves"])

    # Optimal depth search
    optimal = tree.find_optimal_depth(X_train, y_train, cv=5)
    logger.info("Optimal depth: %d", optimal["best_depth"])

    return importances


def main():
    """Run all classification demonstrations."""
    logger.info("Starting Classification module")

    run_logistic_regression_demo()
    run_knn_demo()
    run_decision_tree_demo()

    logger.info("Classification module complete")


if __name__ == "__main__":
    main()
