# =============================================================================
# Linear Regressor Module
# =============================================================================
# Single Responsibility: Train and evaluate a simple linear regression model.
# Demonstrates ordinary least squares regression using scikit-learn.
# =============================================================================

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class LinearRegressor:
    """
    Wraps scikit-learn LinearRegression with training and evaluation utilities.

    Provides methods for data splitting, model fitting, prediction,
    coefficient inspection, and residual analysis.
    """

    def __init__(self, test_size=0.2, random_state=42):
        """
        Initialize the linear regressor.

        Parameters
        ----------
        test_size : float
            Fraction of data reserved for testing.
        random_state : int
            Seed for reproducible train/test splits.
        """
        self.test_size = test_size
        self.random_state = random_state
        self.model = LinearRegression()
        self.is_fitted = False
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        logger.info(
            "Initializing LinearRegressor (test_size=%.2f, random_state=%d)",
            test_size, random_state
        )

    def split_data(self, X, y):
        """
        Split feature matrix and target vector into train and test sets.

        Parameters
        ----------
        X : numpy.ndarray or pandas.DataFrame
            Feature matrix with shape (n_samples, n_features).
        y : numpy.ndarray or pandas.Series
            Target vector with shape (n_samples,).

        Returns
        -------
        tuple
            (X_train, X_test, y_train, y_test) arrays.
        """
        # Perform the train/test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

        logger.info(
            "Data split: train=%d samples, test=%d samples",
            len(self.X_train), len(self.X_test)
        )

        return self.X_train, self.X_test, self.y_train, self.y_test

    def fit(self, X=None, y=None):
        """
        Fit the linear regression model on training data.

        Parameters
        ----------
        X : numpy.ndarray, optional
            Training features. Uses stored X_train if None.
        y : numpy.ndarray, optional
            Training target. Uses stored y_train if None.

        Returns
        -------
        LinearRegressor
            Self reference for method chaining.

        Raises
        ------
        ValueError
            If no training data is available.
        """
        # Use stored data if not provided
        X_fit = X if X is not None else self.X_train
        y_fit = y if y is not None else self.y_train

        if X_fit is None or y_fit is None:
            logger.error("No training data available for fitting")
            raise ValueError("Must provide training data or call split_data first")

        # Fit the model
        self.model.fit(X_fit, y_fit)
        self.is_fitted = True

        logger.info("Model fitted successfully with %d features", X_fit.shape[1])
        return self

    def predict(self, X=None):
        """
        Generate predictions using the fitted model.

        Parameters
        ----------
        X : numpy.ndarray, optional
            Features to predict on. Uses stored X_test if None.

        Returns
        -------
        numpy.ndarray
            Predicted values.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        """
        if not self.is_fitted:
            logger.error("Cannot predict: model not fitted")
            raise RuntimeError("Model must be fitted before prediction")

        X_pred = X if X is not None else self.X_test
        predictions = self.model.predict(X_pred)

        logger.debug("Generated %d predictions", len(predictions))
        return predictions

    def get_coefficients(self):
        """
        Retrieve the model coefficients and intercept.

        Returns
        -------
        dict
            Dictionary with keys 'coefficients' and 'intercept'.

        Raises
        ------
        RuntimeError
            If the model has not been fitted yet.
        """
        if not self.is_fitted:
            logger.error("Cannot get coefficients: model not fitted")
            raise RuntimeError("Model must be fitted before accessing coefficients")

        result = {
            "coefficients": self.model.coef_,
            "intercept": self.model.intercept_
        }

        logger.debug(
            "Coefficients: %s, Intercept: %.4f",
            self.model.coef_, self.model.intercept_
        )
        return result

    def compute_residuals(self, X=None, y=None):
        """
        Compute residuals (actual - predicted) for evaluation.

        Parameters
        ----------
        X : numpy.ndarray, optional
            Features. Uses stored X_test if None.
        y : numpy.ndarray, optional
            True targets. Uses stored y_test if None.

        Returns
        -------
        numpy.ndarray
            Residual values for each sample.
        """
        X_eval = X if X is not None else self.X_test
        y_eval = y if y is not None else self.y_test

        predictions = self.predict(X_eval)
        residuals = np.array(y_eval) - predictions

        logger.debug(
            "Residuals computed: mean=%.4f, std=%.4f",
            np.mean(residuals), np.std(residuals)
        )
        return residuals
