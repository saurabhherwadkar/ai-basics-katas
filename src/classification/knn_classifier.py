# =============================================================================
# K-Nearest Neighbors Classifier Module
# =============================================================================
# Single Responsibility: Classification using k-nearest neighbors.
# Demonstrates distance-based classification and the effect of k.
# =============================================================================

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class KNNClassifier:
    """
    Wraps scikit-learn KNeighborsClassifier for classification exercises.

    Provides methods for training, prediction, and hyperparameter
    tuning of the number of neighbors k.
    """

    def __init__(self, n_neighbors=5, metric="minkowski"):
        """
        Initialize the KNN classifier.

        Parameters
        ----------
        n_neighbors : int
            Number of neighbors to use for classification.
        metric : str
            Distance metric (e.g., 'minkowski', 'euclidean', 'manhattan').
        """
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric)
        self.is_fitted = False
        logger.info(
            "Initializing KNNClassifier (k=%d, metric=%s)",
            n_neighbors, metric
        )

    def fit(self, X, y):
        """
        Fit the KNN model by storing training data.

        Parameters
        ----------
        X : numpy.ndarray
            Training feature matrix.
        y : numpy.ndarray
            Training labels.

        Returns
        -------
        KNNClassifier
            Self reference for method chaining.
        """
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info("KNN model fitted with %d training samples", len(y))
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
            logger.error("Cannot predict: KNN model not fitted")
            raise RuntimeError("Model must be fitted before prediction")

        predictions = self.model.predict(X)
        logger.debug("KNN predicted %d samples", len(predictions))
        return predictions

    def evaluate(self, X, y_true):
        """
        Evaluate KNN classification accuracy.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        y_true : numpy.ndarray
            True labels.

        Returns
        -------
        float
            Classification accuracy.
        """
        y_pred = self.predict(X)
        accuracy = accuracy_score(y_true, y_pred)
        logger.info("KNN accuracy: %.4f", accuracy)
        return accuracy

    def find_optimal_k(self, X, y, k_range=None, cv=5):
        """
        Find the optimal number of neighbors using cross-validation.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target labels.
        k_range : list of int, optional
            Values of k to evaluate. Defaults to [1, 3, 5, 7, 9, 11, 15, 21].
        cv : int
            Number of cross-validation folds.

        Returns
        -------
        dict
            Results with 'k_scores' list and 'best_k' value.
        """
        if k_range is None:
            k_range = [1, 3, 5, 7, 9, 11, 15, 21]

        k_scores = []
        for k in k_range:
            knn = KNeighborsClassifier(n_neighbors=k, metric=self.metric)
            scores = cross_val_score(knn, X, y, cv=cv, scoring="accuracy")
            k_scores.append({
                "k": k,
                "mean_accuracy": np.mean(scores),
                "std_accuracy": np.std(scores)
            })
            logger.debug("k=%d: accuracy=%.4f (+/- %.4f)", k, np.mean(scores), np.std(scores))

        # Find the best k
        best_entry = max(k_scores, key=lambda x: x["mean_accuracy"])
        logger.info(
            "Optimal k=%d with accuracy=%.4f",
            best_entry["k"], best_entry["mean_accuracy"]
        )

        return {
            "k_scores": k_scores,
            "best_k": best_entry["k"]
        }
