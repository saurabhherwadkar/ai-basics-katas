# =============================================================================
# Missing Value Analyzer Module
# =============================================================================
# Single Responsibility: Analyze and report on missing values in DataFrames.
# Computes missing value proportions and provides summary statistics.
# =============================================================================

import pandas as pd  # Pandas library for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class MissingValueAnalyzer:
    """
    Analyzes missing (null/NaN) values within pandas DataFrames.

    Provides detailed reports on missing data proportions per column
    and overall dataset completeness metrics.
    """

    def __init__(self):
        """Initialize the missing value analyzer."""
        # Log initialization of the analyzer
        logger.info("Initializing MissingValueAnalyzer")

    def compute_missing_proportions(self, dataframe):
        """
        Compute the proportion of missing values for each column.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to analyze for missing values.

        Returns
        -------
        pandas.Series
            Series indexed by column name with missing proportions (0.0 to 1.0).

        Raises
        ------
        TypeError
            If the input is not a pandas DataFrame.
        ValueError
            If the DataFrame is empty.
        """
        # Validate the input type
        if not isinstance(dataframe, pd.DataFrame):
            logger.error("Expected DataFrame, received %s", type(dataframe).__name__)
            raise TypeError("Input must be a pandas DataFrame")

        # Validate that the DataFrame is not empty
        if dataframe.empty:
            logger.error("Cannot analyze missing values in empty DataFrame")
            raise ValueError("DataFrame cannot be empty")

        # Compute the mean of null indicators (gives proportion)
        missing_proportions = dataframe.isnull().mean()

        # Log the analysis results
        logger.info("Missing value analysis complete for %d columns", len(missing_proportions))

        # Log columns with significant missing data (> 10%)
        high_missing = missing_proportions[missing_proportions > 0.1]
        if len(high_missing) > 0:
            logger.warning(
                "Columns with >10%% missing: %s",
                high_missing.index.tolist()
            )

        # Return the missing proportions series
        return missing_proportions

    def get_complete_columns(self, dataframe):
        """
        Identify columns with zero missing values.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to analyze.

        Returns
        -------
        list
            List of column names with no missing values.
        """
        # Compute null sum for each column
        null_sums = dataframe.isnull().sum()

        # Filter to columns with zero nulls
        complete_columns = null_sums[null_sums == 0].index.tolist()

        # Log the count of complete columns
        logger.debug("Found %d complete columns out of %d total",
                     len(complete_columns), len(dataframe.columns))

        # Return the list of complete column names
        return complete_columns

    def get_incomplete_columns(self, dataframe):
        """
        Identify columns that contain missing values.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to analyze.

        Returns
        -------
        list
            List of column names with at least one missing value.
        """
        # Compute null sum for each column
        null_sums = dataframe.isnull().sum()

        # Filter to columns with at least one null
        incomplete_columns = null_sums[null_sums > 0].index.tolist()

        # Log the count of incomplete columns
        logger.debug("Found %d incomplete columns", len(incomplete_columns))

        # Return the list of incomplete column names
        return incomplete_columns

    def generate_summary_report(self, dataframe):
        """
        Generate a comprehensive missing value summary report.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to generate the report for.

        Returns
        -------
        dict
            Dictionary with keys: total_cells, total_missing,
            completeness_ratio, column_details.
        """
        # Calculate total number of cells in the DataFrame
        total_cells = dataframe.shape[0] * dataframe.shape[1]

        # Calculate total number of missing cells
        total_missing = int(dataframe.isnull().sum().sum())

        # Compute the completeness ratio
        completeness_ratio = 1.0 - (total_missing / total_cells) if total_cells > 0 else 0.0

        # Build per-column detail dictionary
        column_details = {}
        for column in dataframe.columns:
            # Count missing values in this column
            missing_count = int(dataframe[column].isnull().sum())
            # Compute missing proportion for this column
            missing_ratio = missing_count / len(dataframe) if len(dataframe) > 0 else 0.0
            # Store the column details
            column_details[column] = {
                "missing_count": missing_count,
                "missing_ratio": round(missing_ratio, 4)
            }

        # Assemble the complete summary report
        report = {
            "total_cells": total_cells,
            "total_missing": total_missing,
            "completeness_ratio": round(completeness_ratio, 4),
            "column_details": column_details
        }

        # Log the report summary
        logger.info(
            "Summary report: %d/%d cells missing (%.1f%% complete)",
            total_missing, total_cells, completeness_ratio * 100
        )

        # Return the complete summary report
        return report
