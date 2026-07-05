# =============================================================================
# Logistic Classifier Module
# =============================================================================
# Single Responsibility: Binary and multiclass logistic regression.
# Demonstrates probability estimation and decision thresholds.
# =============================================================================

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class LogisticClassifier:
    """
    Wraps scikit-learn LogisticRegression for classification exercises.

    Provides methods for training, prediction, probability estimation,
    and threshold tuning for binary classification.
    """

    def __init__(self, max_iter=200, random_state=42, C=1.0):
        """
        Initialize the logistic classifier.

        Parameters
        ----------
        max_iter : int
            Maximum iterations for solver convergence.
        random_state : int
            Seed for reproducibility.
        C : float
            Inverse regularization strength.
        """
        self.model = LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            C=C
        )
        self.is_fitted = False
        self.classes = None
        logger.info(
            "Initializing LogisticClassifier (max_iter=%d, C=%.2f)",
            max_iter, C
        )

    def fit(self, X, y):
        """
        Fit the logistic regression model.

        Parameters
        ----------
        X : numpy.ndarray
            Training feature matrix.
        y : numpy.ndarray
            Training labels.

        Returns
        -------
        LogisticClassifier
            Self reference for method chaining.
        """
        self.model.fit(X, y)
        self.is_fitted = True
        self.classes = self.model.classes_
        logger.info(
            "Logistic model fitted: %d classes, %d features",
            len(self.classes), X.shape[1]
        )
        return self

    def predict(self, X):
        """
        Predict class labels for input samples.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix for prediction.

        Returns
        -------
        numpy.ndarray
            Predicted class labels.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot predict: model not fitted")
            raise RuntimeError("Model must be fitted before prediction")

        predictions = self.model.predict(X)
        logger.debug("Predicted %d samples", len(predictions))
        return predictions

    def predict_proba(self, X):
        """
        Predict class probabilities for input samples.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.

        Returns
        -------
        numpy.ndarray
            Probability estimates with shape (n_samples, n_classes).

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot predict probabilities: model not fitted")
            raise RuntimeError("Model must be fitted before prediction")

        probabilities = self.model.predict_proba(X)
        logger.debug("Computed probabilities for %d samples", len(probabilities))
        return probabilities

    def predict_with_threshold(self, X, threshold=0.5):
        """
        Predict binary class using a custom probability threshold.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        threshold : float
            Probability threshold for positive class prediction.

        Returns
        -------
        numpy.ndarray
            Binary predictions based on threshold.

        Raises
        ------
        ValueError
            If model is not binary (more than 2 classes).
        """
        if len(self.classes) != 2:
            logger.error("Threshold prediction requires binary classification")
            raise ValueError("Custom threshold only supported for binary classification")

        probabilities = self.predict_proba(X)
        # Use probability of positive class (index 1)
        positive_proba = probabilities[:, 1]
        predictions = (positive_proba >= threshold).astype(int)

        logger.info(
            "Threshold=%.2f: %d positive, %d negative",
            threshold, predictions.sum(), len(predictions) - predictions.sum()
        )
        return predictions

    def evaluate(self, X, y_true):
        """
        Evaluate classification performance.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        y_true : numpy.ndarray
            True class labels.

        Returns
        -------
        dict
            Dictionary with accuracy and classification_report.
        """
        y_pred = self.predict(X)
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True)

        logger.info("Evaluation accuracy: %.4f", accuracy)
        return {
            "accuracy": accuracy,
            "classification_report": report
        }
