# =============================================================================
# Data Validator Module
# =============================================================================
# Single Responsibility: Validate input DataFrames for data quality.
# Checks for structural integrity, data types, and basic constraints.
# =============================================================================

import pandas as pd  # Pandas library for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class DataValidator:
    """
    Validates pandas DataFrames for structural and data quality issues.

    Provides methods to check DataFrame shape, column presence,
    data types, and value constraints before processing.
    """

    def __init__(self):
        """Initialize the data validator."""
        # Log initialization of the validator
        logger.info("Initializing DataValidator")

    def validate_dataframe(self, dataframe):
        """
        Perform comprehensive validation on a DataFrame.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to validate.

        Returns
        -------
        dict
            Validation results with keys: is_valid, row_count,
            column_count, issues.

        Raises
        ------
        TypeError
            If the input is not a pandas DataFrame.
        """
        # Validate the input type
        if not isinstance(dataframe, pd.DataFrame):
            logger.error("Expected DataFrame, received %s", type(dataframe).__name__)
            raise TypeError("Input must be a pandas DataFrame")

        # Initialize the validation results dictionary
        validation_results = {
            "is_valid": True,
            "row_count": len(dataframe),
            "column_count": len(dataframe.columns),
            "issues": []
        }

        # Check if the DataFrame is empty
        if dataframe.empty:
            # Record the empty DataFrame issue
            validation_results["issues"].append("DataFrame is empty")
            # Mark as invalid
            validation_results["is_valid"] = False
            # Log the warning
            logger.warning("Validation failed: DataFrame is empty")

        # Check for duplicate rows
        duplicate_count = dataframe.duplicated().sum()
        # Record duplicate rows if found
        if duplicate_count > 0:
            validation_results["issues"].append(
                f"Found {duplicate_count} duplicate rows"
            )
            # Log the duplicate warning
            logger.warning("Found %d duplicate rows", duplicate_count)

        # Log the validation outcome
        logger.info(
            "Validation complete: valid=%s, rows=%d, columns=%d",
            validation_results["is_valid"],
            validation_results["row_count"],
            validation_results["column_count"]
        )

        # Return the complete validation results
        return validation_results

    def validate_columns_exist(self, dataframe, required_columns):
        """
        Verify that all required columns exist in the DataFrame.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to check.
        required_columns : list
            List of column names that must be present.

        Returns
        -------
        dict
            Result with keys: all_present, missing_columns.
        """
        # Convert DataFrame columns to a set for fast lookup
        existing_columns = set(dataframe.columns)

        # Find columns that are required but not present
        missing_columns = [
            col for col in required_columns
            if col not in existing_columns
        ]

        # Build the result dictionary
        result = {
            "all_present": len(missing_columns) == 0,
            "missing_columns": missing_columns
        }

        # Log warning if columns are missing
        if missing_columns:
            logger.warning("Missing columns: %s", missing_columns)

        # Return the column validation result
        return result

    def validate_no_nulls(self, dataframe, columns=None):
        """
        Check for null values in specified columns or entire DataFrame.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to check for null values.
        columns : list, optional
            Specific columns to check. Checks all if None.

        Returns
        -------
        dict
            Result with keys: has_nulls, null_counts.
        """
        # Determine which columns to check
        if columns is not None:
            # Filter to only specified columns
            check_df = dataframe[columns]
        else:
            # Check all columns in the DataFrame
            check_df = dataframe

        # Compute null counts for each column
        null_counts = check_df.isnull().sum()

        # Filter to only columns with null values
        columns_with_nulls = null_counts[null_counts > 0]

        # Build the result dictionary
        result = {
            "has_nulls": len(columns_with_nulls) > 0,
            "null_counts": columns_with_nulls.to_dict()
        }

        # Log if nulls were found
        if result["has_nulls"]:
            logger.warning("Null values found in %d columns", len(columns_with_nulls))

        # Return the null validation result
        return result
