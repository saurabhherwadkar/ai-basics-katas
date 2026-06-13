# =============================================================================
# Feature Transformer Module
# =============================================================================
# Single Responsibility: Apply mathematical transformations to features.
# Supports logarithmic, square, and polynomial transforms.
# =============================================================================

import numpy as np  # NumPy for mathematical operations
import pandas as pd  # Pandas for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class FeatureTransformer:
    """
    Applies mathematical transformations to DataFrame columns.

    Supports log transformation (with offset), squaring, and
    other common feature engineering transformations.
    """

    def __init__(self):
        """Initialize the feature transformer."""
        # Log initialization of the transformer
        logger.info("Initializing FeatureTransformer")

    def apply_log_transform(self, dataframe, column, offset=1):
        """
        Apply natural logarithm transformation to a column.

        Uses log(x + offset) to handle zero values safely.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing the column to transform.
        column : str
            Name of the column to transform.
        offset : float, optional
            Value added before log to avoid log(0). Default is 1.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new log-transformed column appended.

        Raises
        ------
        KeyError
            If the specified column does not exist.
        ValueError
            If the column contains values that would result in log of negative.
        """
        # Validate that the column exists in the DataFrame
        if column not in dataframe.columns:
            logger.error("Column '%s' not found for log transform", column)
            raise KeyError(f"Column '{column}' not found in DataFrame")

        # Check for values that would produce invalid log results
        min_value = dataframe[column].min()
        if min_value + offset <= 0:
            logger.error(
                "Column '%s' contains values producing log(<=0) with offset %s",
                column, offset
            )
            raise ValueError(
                f"Column '{column}' min value {min_value} + offset {offset} <= 0"
            )

        # Generate the new column name with log prefix
        new_column_name = f"log_{column.lower().replace(' ', '_')}"

        # Log the transformation operation
        logger.info("Applying log transform to '%s' (offset=%s)", column, offset)

        # Apply the natural logarithm with offset
        dataframe[new_column_name] = np.log(dataframe[column] + offset)

        # Log successful transformation
        logger.debug("Log transform complete: new column '%s'", new_column_name)

        # Return the augmented DataFrame
        return dataframe

    def apply_square_transform(self, dataframe, column):
        """
        Apply squaring transformation to a column.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing the column to transform.
        column : str
            Name of the column to square.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new squared column appended.

        Raises
        ------
        KeyError
            If the specified column does not exist.
        """
        # Validate that the column exists in the DataFrame
        if column not in dataframe.columns:
            logger.error("Column '%s' not found for square transform", column)
            raise KeyError(f"Column '{column}' not found in DataFrame")

        # Generate the new column name with squared suffix
        new_column_name = f"{column.lower().replace(' ', '_')}_squared"

        # Log the transformation operation
        logger.info("Applying square transform to '%s'", column)

        # Apply the squaring operation using numpy
        dataframe[new_column_name] = np.square(dataframe[column])

        # Log successful transformation
        logger.debug("Square transform complete: new column '%s'", new_column_name)

        # Return the augmented DataFrame
        return dataframe

    def apply_interaction(self, dataframe, column_one, column_two):
        """
        Create an interaction feature by multiplying two columns.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing both columns.
        column_one : str
            Name of the first column.
        column_two : str
            Name of the second column.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new interaction column appended.

        Raises
        ------
        KeyError
            If either column does not exist.
        """
        # Validate that both columns exist
        for col in [column_one, column_two]:
            if col not in dataframe.columns:
                logger.error("Column '%s' not found for interaction", col)
                raise KeyError(f"Column '{col}' not found in DataFrame")

        # Generate descriptive name for the interaction column
        col1_clean = column_one.lower().replace(' ', '_')
        col2_clean = column_two.lower().replace(' ', '_')
        new_column_name = f"{col1_clean}_x_{col2_clean}"

        # Log the interaction creation
        logger.info("Creating interaction: '%s' * '%s'", column_one, column_two)

        # Compute the element-wise product of the two columns
        dataframe[new_column_name] = dataframe[column_one] * dataframe[column_two]

        # Log successful interaction creation
        logger.debug("Interaction feature created: '%s'", new_column_name)

        # Return the augmented DataFrame
        return dataframe
