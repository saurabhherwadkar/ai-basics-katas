# =============================================================================
# Model Evaluation Main Entry Point
# =============================================================================
# Demonstrates regression metrics, classification metrics, and
# cross-validation strategies.
# =============================================================================

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

from src.logger_setup import setup_logger
from src.model_evaluation.regression_metrics import RegressionMetrics
from src.model_evaluation.classification_metrics import ClassificationMetrics
from src.model_evaluation.cross_validator import CrossValidator

# Initialize module-level logger
logger = setup_logger(__name__)


def run_regression_metrics_demo():
    """Demonstrate regression metric computation."""
    logger.info("=" * 60)
    logger.info("REGRESSION METRICS DEMO")
    logger.info("=" * 60)

    # Generate regression data
    X, y = make_regression(
        n_samples=200, n_features=5, noise=10.0, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Fit a model
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Compute metrics
    metrics = RegressionMetrics()
    report = metrics.full_report(y_test, y_pred, n_features=5)

    logger.info("MSE: %.4f", report["mse"])
    logger.info("RMSE: %.4f", report["rmse"])
    logger.info("MAE: %.4f", report["mae"])
    logger.info("R-squared: %.4f", report["r_squared"])
    logger.info("Adjusted R-squared: %.4f", report["adjusted_r_squared"])
    if report["mape"] is not None:
        logger.info("MAPE: %.2f%%", report["mape"])

    return report


def run_classification_metrics_demo():
    """Demonstrate classification metric computation from scratch."""
    logger.info("=" * 60)
    logger.info("CLASSIFICATION METRICS DEMO")
    logger.info("=" * 60)

    # Generate classification data
    X, y = make_classification(
        n_samples=300, n_features=4, n_classes=3,
        n_informative=3, n_redundant=1,
        n_clusters_per_class=1, random_state=42
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Fit a model
    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Compute metrics
    metrics = ClassificationMetrics()
    report = metrics.full_report(y_test, y_pred, average="macro")

    logger.info("Accuracy: %.4f", report["accuracy"])
    logger.info("Precision (macro): %.4f", report["precision"])
    logger.info("Recall (macro): %.4f", report["recall"])
    logger.info("F1 (macro): %.4f", report["f1_score"])
    logger.info("Confusion matrix:\n%s", report["confusion_matrix"]["matrix"])

    return report


def run_cross_validation_demo():
    """Demonstrate cross-validation strategies."""
    logger.info("=" * 60)
    logger.info("CROSS-VALIDATION DEMO")
    logger.info("=" * 60)

    # Generate data
    X, y = make_classification(
        n_samples=200, n_features=4, n_informative=3,
        n_redundant=1, random_state=42
    )

    cv = CrossValidator(random_state=42)
    estimator = LogisticRegression(max_iter=200, random_state=42)

    # K-Fold
    kfold_result = cv.kfold_validate(estimator, X, y, n_splits=5)
    logger.info("K-Fold: %.4f (+/- %.4f)", kfold_result["mean"], kfold_result["std"])

    # Stratified K-Fold
    skf_result = cv.stratified_kfold_validate(estimator, X, y, n_splits=5)
    logger.info("Stratified: %.4f (+/- %.4f)", skf_result["mean"], skf_result["std"])

    # Learning curve
    lc_result = cv.compute_learning_curve(estimator, X, y, n_splits=5)
    logger.info("Learning curve diagnosis: %s", lc_result["diagnosis"])

    # Compare models
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5)
    }
    comparison = cv.compare_models(estimators, X, y, n_splits=5)
    for entry in comparison:
        logger.info(
            "  %s: %.4f (+/- %.4f)",
            entry["model"], entry["mean_score"], entry["std_score"]
        )

    return comparison


def main():
    """Run all model evaluation demonstrations."""
    logger.info("Starting Model Evaluation module")

    run_regression_metrics_demo()
    run_classification_metrics_demo()
    run_cross_validation_demo()

    logger.info("Model Evaluation module complete")


if __name__ == "__main__":
    main()
