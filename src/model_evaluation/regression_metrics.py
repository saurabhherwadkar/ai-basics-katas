# =============================================================================
# Regression Metrics Module
# =============================================================================
# Single Responsibility: Compute and compare regression evaluation metrics.
# Demonstrates MSE, RMSE, MAE, R-squared, and adjusted R-squared.
# =============================================================================

import numpy as np

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class RegressionMetrics:
    """
    Computes standard regression evaluation metrics.

    Provides methods for MSE, RMSE, MAE, R-squared, adjusted R-squared,
    and MAPE (Mean Absolute Percentage Error).
    """

    def __init__(self):
        """Initialize the regression metrics calculator."""
        logger.info("Initializing RegressionMetrics")

    def mean_squared_error(self, y_true, y_pred):
        """
        Compute Mean Squared Error.

        Parameters
        ----------
        y_true : numpy.ndarray
            True target values.
        y_pred : numpy.ndarray
            Predicted values.

        Returns
        -------
        float
            Mean squared error value.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        mse = np.mean((y_true - y_pred) ** 2)
        logger.debug("MSE: %.6f", mse)
        return float(mse)

    def root_mean_squared_error(self, y_true, y_pred):
        """
        Compute Root Mean Squared Error.

        Parameters
        ----------
        y_true : numpy.ndarray
            True target values.
        y_pred : numpy.ndarray
            Predicted values.

        Returns
        -------
        float
            Root mean squared error value.
        """
        mse = self.mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        logger.debug("RMSE: %.6f", rmse)
        return float(rmse)

    def mean_absolute_error(self, y_true, y_pred):
        """
        Compute Mean Absolute Error.

        Parameters
        ----------
        y_true : numpy.ndarray
            True target values.
        y_pred : numpy.ndarray
            Predicted values.

        Returns
        -------
        float
            Mean absolute error value.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        mae = np.mean(np.abs(y_true - y_pred))
        logger.debug("MAE: %.6f", mae)
        return float(mae)

    def r_squared(self, y_true, y_pred):
        """
        Compute R-squared (coefficient of determination).

        Parameters
        ----------
        y_true : numpy.ndarray
            True target values.
        y_pred : numpy.ndarray
            Predicted values.

        Returns
        -------
        float
            R-squared value (1.0 is perfect, can be negative for bad models).
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

        if ss_tot == 0:
            logger.warning("Total sum of squares is zero (constant target)")
            return 0.0

        r2 = 1 - (ss_res / ss_tot)
        logger.debug("R-squared: %.6f", r2)
        return float(r2)

    def adjusted_r_squared(self, y_true, y_pred, n_features):
        """
        Compute Adjusted R-squared that penalizes extra features.

        Parameters
        ----------
        y_true : numpy.ndarray
            True target values.
        y_pred : numpy.ndarray
            Predicted values.
        n_features : int
            Number of features used in the model.

        Returns
        -------
        float
            Adjusted R-squared value.

        Raises
        ------
        ValueError
            If not enough samples for the number of features.
        """
        n_samples = len(y_true)
        if n_samples <= n_features + 1:
            logger.error(
                "Not enough samples (%d) for %d features",
                n_samples, n_features
            )
            raise ValueError("Need more samples than features + 1")

        r2 = self.r_squared(y_true, y_pred)
        adj_r2 = 1 - (1 - r2) * (n_samples - 1) / (n_samples - n_features - 1)

        logger.debug("Adjusted R-squared: %.6f (n_features=%d)", adj_r2, n_features)
        return float(adj_r2)

    def mean_absolute_percentage_error(self, y_true, y_pred):
        """
        Compute Mean Absolute Percentage Error (MAPE).

        Parameters
        ----------
        y_true : numpy.ndarray
            True target values (should not contain zeros).
        y_pred : numpy.ndarray
            Predicted values.

        Returns
        -------
        float
            MAPE as a percentage (e.g., 5.0 means 5%).

        Raises
        ------
        ValueError
            If y_true contains zero values.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        if np.any(y_true == 0):
            logger.error("MAPE undefined when y_true contains zeros")
            raise ValueError("y_true must not contain zero values for MAPE")

        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        logger.debug("MAPE: %.2f%%", mape)
        return float(mape)

    def full_report(self, y_true, y_pred, n_features=None):
        """
        Compute all regression metrics in one call.

        Parameters
        ----------
        y_true : numpy.ndarray
            True target values.
        y_pred : numpy.ndarray
            Predicted values.
        n_features : int, optional
            Number of features (needed for adjusted R-squared).

        Returns
        -------
        dict
            Dictionary with all computed metrics.
        """
        report = {
            "mse": self.mean_squared_error(y_true, y_pred),
            "rmse": self.root_mean_squared_error(y_true, y_pred),
            "mae": self.mean_absolute_error(y_true, y_pred),
            "r_squared": self.r_squared(y_true, y_pred),
        }

        if n_features is not None:
            report["adjusted_r_squared"] = self.adjusted_r_squared(
                y_true, y_pred, n_features
            )

        # Attempt MAPE (may fail if zeros in y_true)
        try:
            report["mape"] = self.mean_absolute_percentage_error(y_true, y_pred)
        except ValueError:
            report["mape"] = None
            logger.warning("MAPE not computed (zeros in y_true)")

        logger.info("Full regression report: R2=%.4f, RMSE=%.4f", report["r_squared"], report["rmse"])
        return report
