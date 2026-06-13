# =============================================================================
# Datetime Decomposer Module
# =============================================================================
# Single Responsibility: Extract date/time components from datetime columns.
# Decomposes datetime into year, month, day, and other temporal features.
# =============================================================================

import pandas as pd  # Pandas for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class DatetimeDecomposer:
    """
    Decomposes datetime columns into individual temporal components.

    Extracts year, month, day, day-of-week, and other time features
    from datetime-typed columns in a DataFrame.
    """

    def __init__(self):
        """Initialize the datetime decomposer."""
        # Log initialization
        logger.info("Initializing DatetimeDecomposer")

    def convert_to_datetime(self, dataframe, column):
        """
        Convert a column to pandas datetime type.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing the column to convert.
        column : str
            Name of the column to convert to datetime.

        Returns
        -------
        pandas.DataFrame
            DataFrame with the specified column converted to datetime.

        Raises
        ------
        KeyError
            If the specified column does not exist.
        ValueError
            If the column cannot be parsed as datetime.
        """
        # Validate that the column exists
        if column not in dataframe.columns:
            logger.error("Column '%s' not found for datetime conversion", column)
            raise KeyError(f"Column '{column}' not found in DataFrame")

        # Log the conversion operation
        logger.info("Converting column '%s' to datetime", column)

        try:
            # Convert the column to datetime using pandas
            dataframe[column] = pd.to_datetime(dataframe[column])
            # Log successful conversion
            logger.debug("Column '%s' converted to datetime successfully", column)
        except (ValueError, TypeError) as conversion_error:
            # Log the conversion failure
            logger.error("Failed to convert '%s' to datetime: %s", column, conversion_error)
            # Re-raise for caller handling
            raise ValueError(
                f"Cannot convert column '{column}' to datetime: {conversion_error}"
            )

        # Return the DataFrame with converted column
        return dataframe

    def decompose_datetime(self, dataframe, column):
        """
        Extract year, month, and day components from a datetime column.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing the datetime column.
        column : str
            Name of the datetime column to decompose.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new Year, Month, and Day columns added.

        Raises
        ------
        KeyError
            If the specified column does not exist.
        TypeError
            If the column is not a datetime type.
        """
        # Validate that the column exists
        if column not in dataframe.columns:
            logger.error("Column '%s' not found for decomposition", column)
            raise KeyError(f"Column '{column}' not found in DataFrame")

        # Validate that the column is datetime type
        if not pd.api.types.is_datetime64_any_dtype(dataframe[column]):
            logger.error("Column '%s' is not datetime type", column)
            raise TypeError(f"Column '{column}' must be datetime type")

        # Log the decomposition operation
        logger.info("Decomposing datetime column '%s'", column)

        # Extract the year component
        dataframe['Year'] = dataframe[column].dt.year
        logger.debug("Extracted Year component")

        # Extract the month component
        dataframe['Month'] = dataframe[column].dt.month
        logger.debug("Extracted Month component")

        # Extract the day component
        dataframe['Day'] = dataframe[column].dt.day
        logger.debug("Extracted Day component")

        # Log successful decomposition
        logger.info("Datetime decomposition complete for '%s'", column)

        # Return the augmented DataFrame
        return dataframe

    def add_day_of_week(self, dataframe, column):
        """
        Add a day-of-week feature from a datetime column.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            Input DataFrame containing the datetime column.
        column : str
            Name of the datetime column.

        Returns
        -------
        pandas.DataFrame
            DataFrame with new DayOfWeek column (0=Monday, 6=Sunday).
        """
        # Validate that the column exists and is datetime
        if column not in dataframe.columns:
            logger.error("Column '%s' not found", column)
            raise KeyError(f"Column '{column}' not found in DataFrame")

        # Log the operation
        logger.info("Extracting day of week from '%s'", column)

        # Extract the day of week (Monday=0, Sunday=6)
        dataframe['DayOfWeek'] = dataframe[column].dt.dayofweek

        # Log successful extraction
        logger.debug("DayOfWeek column added successfully")

        # Return the augmented DataFrame
        return dataframe
