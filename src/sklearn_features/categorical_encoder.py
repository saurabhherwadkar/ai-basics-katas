# =============================================================================
# Categorical Encoder Module
# =============================================================================
# Single Responsibility: Encode categorical variables into numeric format.
# Supports one-hot encoding (dummy variables) using pandas.
# =============================================================================

import pandas as pd  # Pandas for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class CategoricalEncoder:
    """
    Encodes categorical columns into one-hot (dummy) variables.

    Converts string/categorical columns into binary indicator columns
    suitable for machine learning model input.
    """

    def __init__(self):
        """Initialize the categorical encoder."""
        # Log initialization
        logger.info("Initializing CategoricalEncoder")

    def one_hot_encode(self, dataframe, columns):
        """
        Apply one-hot encoding to specified categorical columns.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing categorical columns.
        columns : list
            List of column names to one-hot encode.

        Returns
        -------
        pandas.DataFrame
            New DataFrame with encoded dummy columns.

        Raises
        ------
        KeyError
            If any specified column does not exist.
        ValueError
            If columns list is empty.
        """
        # Validate that columns list is not empty
        if not columns:
            logger.error("Empty columns list provided for encoding")
            raise ValueError("Columns list cannot be empty")

        # Validate that all specified columns exist
        for column in columns:
            if column not in dataframe.columns:
                logger.error("Column '%s' not found for encoding", column)
                raise KeyError(f"Column '{column}' not found in DataFrame")

        # Log the encoding operation
        logger.info("One-hot encoding columns: %s", columns)

        # Apply pandas get_dummies for one-hot encoding
        encoded_dataframe = pd.get_dummies(dataframe[columns])

        # Log the resulting shape after encoding
        logger.debug(
            "Encoded result: %d columns from %d original",
            len(encoded_dataframe.columns),
            len(columns)
        )

        # Return the encoded DataFrame
        return encoded_dataframe

    def encode_and_merge(self, dataframe, columns, drop_original=True):
        """
        One-hot encode columns and merge back into the original DataFrame.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame to augment with encoded columns.
        columns : list
            List of column names to encode.
        drop_original : bool, optional
            Whether to drop the original categorical columns. Default True.

        Returns
        -------
        pandas.DataFrame
            DataFrame with encoded columns merged in.
        """
        # Log the encode-and-merge operation
        logger.info("Encoding and merging columns: %s (drop=%s)", columns, drop_original)

        # Generate the one-hot encoded columns
        encoded = pd.get_dummies(dataframe[columns])

        # Concatenate encoded columns with the original DataFrame
        result = pd.concat([dataframe, encoded], axis=1)

        # Drop original categorical columns if requested
        if drop_original:
            result = result.drop(columns=columns)
            logger.debug("Dropped original columns: %s", columns)

        # Log the final DataFrame shape
        logger.debug("Merged DataFrame shape: %s", result.shape)

        # Return the merged DataFrame
        return result
