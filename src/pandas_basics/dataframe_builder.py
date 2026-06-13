# =============================================================================
# DataFrame Builder Module
# =============================================================================
# Single Responsibility: Construct pandas DataFrames from raw data dictionaries.
# Handles the transformation of nested dictionaries into tabular format.
# =============================================================================

import pandas as pd  # Pandas library for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility

# Initialize module-level logger instance
logger = setup_logger(__name__)


class DataFrameBuilder:
    """
    Constructs pandas DataFrames from dictionary-based data sources.

    This class encapsulates the DataFrame creation logic, providing
    a clean interface for building DataFrames from various data formats.
    """

    def __init__(self):
        """Initialize the DataFrame builder."""
        # Log initialization of the builder
        logger.info("Initializing DataFrameBuilder")

    def build_from_dict(self, data_dict):
        """
        Build a transposed DataFrame from a nested dictionary.

        The input dictionary should have outer keys as row indices
        and inner dictionaries as column values.

        Parameters
        ----------
        data_dict : dict
            Nested dictionary with structure {row_key: {col: value}}.

        Returns
        -------
        pandas.DataFrame
            Transposed DataFrame with outer keys as row indices.

        Raises
        ------
        ValueError
            If the input data dictionary is empty or None.
        TypeError
            If the input is not a dictionary type.
        """
        # Validate that input is not None
        if data_dict is None:
            logger.error("Cannot build DataFrame from None data")
            raise ValueError("Input data dictionary cannot be None")

        # Validate that input is a dictionary type
        if not isinstance(data_dict, dict):
            logger.error("Expected dict, received %s", type(data_dict).__name__)
            raise TypeError("Input must be a dictionary")

        # Validate that the dictionary is not empty
        if len(data_dict) == 0:
            logger.error("Cannot build DataFrame from empty dictionary")
            raise ValueError("Input data dictionary cannot be empty")

        # Log the DataFrame construction attempt
        logger.info("Building DataFrame from dictionary with %d entries", len(data_dict))

        # Create DataFrame from dictionary and transpose rows/columns
        dataframe = pd.DataFrame(data=data_dict).T

        # Log successful DataFrame creation with dimensions
        logger.debug(
            "DataFrame created with shape: %d rows x %d columns",
            dataframe.shape[0],
            dataframe.shape[1]
        )

        # Return the constructed DataFrame
        return dataframe

    def display_dataframe(self, dataframe):
        """
        Display the DataFrame contents to standard output.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to display.

        Returns
        -------
        str
            String representation of the DataFrame.

        Raises
        ------
        TypeError
            If the input is not a pandas DataFrame.
        """
        # Validate that input is a DataFrame
        if not isinstance(dataframe, pd.DataFrame):
            logger.error("Expected DataFrame, received %s", type(dataframe).__name__)
            raise TypeError("Input must be a pandas DataFrame")

        # Log the display operation
        logger.info("Displaying DataFrame with shape %s", dataframe.shape)

        # Convert DataFrame to string representation
        output_string = dataframe.to_string()

        # Print the DataFrame to console
        print(output_string)

        # Return the string for further use
        return output_string
