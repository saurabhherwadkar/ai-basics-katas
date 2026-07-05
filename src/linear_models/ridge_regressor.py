# =============================================================================
# Ridge Regressor Module
# =============================================================================
# Single Responsibility: Train and evaluate Ridge (L2) regularized regression.
# Demonstrates the effect of regularization strength on model complexity.
# =============================================================================

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class RidgeRegressor:
    """
    Wraps scikit-learn Ridge regression with cross-validation support.

    Provides methods to fit with different alpha values, compare
    regularization strengths, and select optimal hyperparameters.
    """

    def __init__(self, alpha=1.0):
        """
        Initialize the Ridge regressor.

        Parameters
        ----------
        alpha : float
            Regularization strength. Higher values enforce simpler models.
        """
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)
        self.is_fitted = False
        logger.info("Initializing RidgeRegressor (alpha=%.4f)", alpha)

    def fit(self, X, y):
        """
        Fit the Ridge regression model.

        Parameters
        ----------
        X : numpy.ndarray
            Training feature matrix.
        y : numpy.ndarray
            Training target vector.

        Returns
        -------
        RidgeRegressor
            Self reference for method chaining.
        """
        self.model.fit(X, y)
        self.is_fitted = True
        logger.info("Ridge model fitted with alpha=%.4f", self.alpha)
        return self

    def predict(self, X):
        """
        Generate predictions using the fitted Ridge model.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix for prediction.

        Returns
        -------
        numpy.ndarray
            Predicted values.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot predict: Ridge model not fitted")
            raise RuntimeError("Model must be fitted before prediction")

        predictions = self.model.predict(X)
        logger.debug("Generated %d predictions", len(predictions))
        return predictions

    def cross_validate(self, X, y, cv=5, scoring="r2"):
        """
        Evaluate the model using k-fold cross-validation.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target vector.
        cv : int
            Number of cross-validation folds.
        scoring : str
            Scoring metric name (e.g., 'r2', 'neg_mean_squared_error').

        Returns
        -------
        dict
            Dictionary with 'scores', 'mean', and 'std' keys.
        """
        scores = cross_val_score(self.model, X, y, cv=cv, scoring=scoring)

        result = {
            "scores": scores,
            "mean": np.mean(scores),
            "std": np.std(scores)
        }

        logger.info(
            "Cross-validation (cv=%d, scoring=%s): mean=%.4f, std=%.4f",
            cv, scoring, result["mean"], result["std"]
        )
        return result

    @staticmethod
    def compare_alphas(X, y, alphas, cv=5):
        """
        Compare multiple regularization strengths via cross-validation.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target vector.
        alphas : list of float
            Alpha values to compare.
        cv : int
            Number of cross-validation folds.

        Returns
        -------
        list of dict
            Results for each alpha with keys: 'alpha', 'mean_score', 'std_score'.
        """
        results = []

        for alpha in alphas:
            model = Ridge(alpha=alpha)
            scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
            results.append({
                "alpha": alpha,
                "mean_score": np.mean(scores),
                "std_score": np.std(scores)
            })
            logger.debug("Alpha=%.4f: R2=%.4f (+/- %.4f)", alpha, np.mean(scores), np.std(scores))

        # Identify the best alpha
        best = max(results, key=lambda r: r["mean_score"])
        logger.info("Best alpha=%.4f with mean R2=%.4f", best["alpha"], best["mean_score"])

        return results
