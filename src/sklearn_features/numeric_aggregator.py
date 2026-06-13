# =============================================================================
# Numeric Aggregator Module
# =============================================================================
# Single Responsibility: Compute group-level numeric aggregations.
# Handles mean, std, and count transformations by group.
# =============================================================================

import numpy as np  # NumPy for numerical operations
import pandas as pd  # Pandas for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility
from src.config_loader import load_settings, get_setting  # Config access

# Initialize module-level logger instance
logger = setup_logger(__name__)


class NumericAggregator:
    """
    Computes group-level numeric aggregations on DataFrames.

    Supports mean, standard deviation, and count transformations
    using pandas groupby and transform operations.
    """

    def __init__(self, settings=None):
        """
        Initialize the numeric aggregator with configuration.

        Parameters
        ----------
        settings : dict, optional
            Pre-loaded settings dictionary. Loads from file if not provided.
        """
        # Load settings from configuration file if not provided
        if settings is None:
            settings = load_settings()

        # Store settings reference
        self._settings = settings

        # Retrieve the groupby column from settings
        self._groupby_column = get_setting(
            settings, "feature_engineering", "groupby_column", default="Branch"
        )

        # Log successful initialization
        logger.info("NumericAggregator initialized (group_by=%s)", self._groupby_column)

    def add_group_mean(self, dataframe, columns, groupby_column=None):
        """
        Add group mean columns to the DataFrame.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame to augment with mean columns.
        columns : list
            Column names to compute group means for.
        groupby_column : str, optional
            Column to group by. Uses configured default if not provided.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new mean columns appended.

        Raises
        ------
        KeyError
            If groupby_column or target columns don't exist.
        """
        # Use configured default if no groupby column specified
        if groupby_column is None:
            groupby_column = self._groupby_column

        # Validate that the groupby column exists
        if groupby_column not in dataframe.columns:
            logger.error("Groupby column '%s' not found", groupby_column)
            raise KeyError(f"Column '{groupby_column}' not found in DataFrame")

        # Log the aggregation operation
        logger.info("Computing group mean for columns: %s", columns)

        # Create the grouped DataFrame object
        grouped = dataframe.groupby(groupby_column)

        # Compute and assign mean transformation for each column
        for column in columns:
            # Validate that the target column exists
            if column not in dataframe.columns:
                logger.error("Target column '%s' not found", column)
                raise KeyError(f"Column '{column}' not found in DataFrame")
            # Generate descriptive name for the new column
            new_column_name = f"{column.lower().replace(' ', '_')}_mean"
            # Compute group mean using transform
            dataframe[new_column_name] = grouped[column].transform('mean')
            # Log the column addition
            logger.debug("Added column: %s", new_column_name)

        # Return the augmented DataFrame
        return dataframe

    def add_group_std(self, dataframe, columns, groupby_column=None):
        """
        Add group standard deviation columns to the DataFrame.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame to augment with std columns.
        columns : list
            Column names to compute group std for.
        groupby_column : str, optional
            Column to group by. Uses configured default if not provided.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new std columns appended.
        """
        # Use configured default if no groupby column specified
        if groupby_column is None:
            groupby_column = self._groupby_column

        # Log the aggregation operation
        logger.info("Computing group std for columns: %s", columns)

        # Create the grouped DataFrame object
        grouped = dataframe.groupby(groupby_column)

        # Compute and assign std transformation for each column
        for column in columns:
            # Generate descriptive name for the new column
            new_column_name = f"{column.lower().replace(' ', '_')}_std"
            # Compute group standard deviation using transform
            dataframe[new_column_name] = grouped[column].transform('std')
            # Log the column addition
            logger.debug("Added column: %s", new_column_name)

        # Return the augmented DataFrame
        return dataframe

    def add_group_count(self, dataframe, columns, groupby_column=None):
        """
        Add group count columns to the DataFrame.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame to augment with count columns.
        columns : list
            Column names to compute group counts for.
        groupby_column : str, optional
            Column to group by. Uses configured default if not provided.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new count columns appended.
        """
        # Use configured default if no groupby column specified
        if groupby_column is None:
            groupby_column = self._groupby_column

        # Log the aggregation operation
        logger.info("Computing group count for columns: %s", columns)

        # Create the grouped DataFrame object
        grouped = dataframe.groupby(groupby_column)

        # Compute and assign count transformation for each column
        for column in columns:
            # Generate descriptive name for the new column
            new_column_name = f"{column.lower().replace(' ', '_')}_count"
            # Compute group count using transform
            dataframe[new_column_name] = grouped[column].transform('count')
            # Log the column addition
            logger.debug("Added column: %s", new_column_name)

        # Return the augmented DataFrame
        return dataframe

    def add_binary_indicator(self, dataframe, column, threshold):
        """
        Add a binary indicator column based on a threshold comparison.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame to augment.
        column : str
            Column name to compare against the threshold.
        threshold : float
            Value above which the indicator is set to 1.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new binary indicator column.
        """
        # Generate descriptive name for the indicator column
        indicator_column_name = f"{column.lower().replace(' ', '_')}_above_{int(threshold)}"

        # Log the binary indicator creation
        logger.info("Creating binary indicator: %s > %s", column, threshold)

        # Create binary indicator using numpy where condition
        dataframe[indicator_column_name] = np.where(
            dataframe[column] > threshold, 1, 0
        )

        # Log the new column addition
        logger.debug("Added binary indicator column: %s", indicator_column_name)

        # Return the augmented DataFrame
        return dataframe
