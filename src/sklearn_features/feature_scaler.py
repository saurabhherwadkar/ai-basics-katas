# =============================================================================
# Feature Scaler Module
# =============================================================================
# Single Responsibility: Scale numeric features to normalized ranges.
# Uses scikit-learn's MinMaxScaler for [0, 1] normalization.
# =============================================================================

import pandas as pd  # Pandas for DataFrame operations
from sklearn.preprocessing import MinMaxScaler  # Sklearn scaler

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class FeatureScaler:
    """
    Scales numeric features using MinMax normalization.

    Transforms feature values to a [0, 1] range while preserving
    the relative distribution of values within each column.
    """

    def __init__(self):
        """Initialize the feature scaler with a MinMaxScaler instance."""
        # Create the sklearn MinMaxScaler instance
        self._scaler = MinMaxScaler()
        # Log initialization
        logger.info("Initializing FeatureScaler with MinMaxScaler")

    def scale_columns(self, dataframe, columns):
        """
        Apply MinMax scaling to specified columns in-place.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing columns to scale.
        columns : list
            List of column names to apply scaling to.

        Returns
        -------
        pandas.DataFrame
            DataFrame with specified columns scaled to [0, 1].

        Raises
        ------
        KeyError
            If any specified column does not exist in the DataFrame.
        ValueError
            If columns list is empty.
        """
        # Validate that columns list is not empty
        if not columns:
            logger.error("Empty columns list provided to scale_columns")
            raise ValueError("Columns list cannot be empty")

        # Validate that all specified columns exist
        for column in columns:
            if column not in dataframe.columns:
                logger.error("Column '%s' not found for scaling", column)
                raise KeyError(f"Column '{column}' not found in DataFrame")

        # Log the scaling operation
        logger.info("Scaling columns: %s", columns)

        # Log the original value ranges before scaling
        for column in columns:
            logger.debug(
                "Column '%s' range before scaling: [%.4f, %.4f]",
                column,
                dataframe[column].min(),
                dataframe[column].max()
            )

        # Apply MinMax scaling and assign back to the same columns
        dataframe[columns] = self._scaler.fit_transform(dataframe[columns])

        # Log the scaled value ranges after transformation
        for column in columns:
            logger.debug(
                "Column '%s' range after scaling: [%.4f, %.4f]",
                column,
                dataframe[column].min(),
                dataframe[column].max()
            )

        # Log successful scaling completion
        logger.info("MinMax scaling applied to %d columns", len(columns))

        # Return the scaled DataFrame
        return dataframe

    def get_scaler_params(self):
        """
        Retrieve the fitted scaler parameters.

        Returns
        -------
        dict
            Dictionary with data_min and data_max arrays, or empty if unfitted.
        """
        # Check if the scaler has been fitted
        if hasattr(self._scaler, 'data_min_'):
            # Return the fitted parameters
            return {
                "data_min": self._scaler.data_min_.tolist(),
                "data_max": self._scaler.data_max_.tolist()
            }
        # Return empty dict if scaler has not been fitted
        logger.debug("Scaler has not been fitted yet")
        return {}
