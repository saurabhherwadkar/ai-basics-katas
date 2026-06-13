# =============================================================================
# Data Loader Module
# =============================================================================
# Single Responsibility: Load CSV data files into pandas DataFrames.
# Handles file path resolution, existence validation, and encoding.
# =============================================================================

import os  # Operating system path utilities

import pandas as pd  # Pandas library for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility
from src.config_loader import load_settings, get_setting, PROJECT_ROOT  # Config access

# Initialize module-level logger instance
logger = setup_logger(__name__)


class DataLoader:
    """
    Loads data from CSV files into pandas DataFrames.

    Provides a centralized, validated approach to file loading
    with configurable paths from the settings file.
    """

    def __init__(self, settings=None):
        """
        Initialize the data loader with configuration settings.

        Parameters
        ----------
        settings : dict, optional
            Pre-loaded settings dictionary. Loads from file if not provided.
        """
        # Load settings from configuration file if not provided
        if settings is None:
            settings = load_settings()

        # Store settings reference for path resolution
        self._settings = settings

        # Retrieve the input data directory from settings
        self._input_directory = get_setting(
            settings, "data", "input_directory", default="data"
        )

        # Log successful initialization
        logger.info("DataLoader initialized with input directory: %s", self._input_directory)

    def load_csv(self, filename=None, filepath=None):
        """
        Load a CSV file into a pandas DataFrame.

        Parameters
        ----------
        filename : str, optional
            Filename within the configured input directory.
        filepath : str, optional
            Full absolute or relative path to the CSV file.
            Takes precedence over filename if both provided.

        Returns
        -------
        pandas.DataFrame
            DataFrame containing the loaded CSV data.

        Raises
        ------
        FileNotFoundError
            If the specified file does not exist.
        ValueError
            If neither filename nor filepath is provided.
        """
        # Validate that at least one path parameter is provided
        if filename is None and filepath is None:
            logger.error("No filename or filepath provided to load_csv")
            raise ValueError("Either filename or filepath must be provided")

        # Determine the full file path to load
        if filepath is not None:
            # Use the provided absolute or relative path
            full_path = filepath
        else:
            # Construct path from input directory and filename
            full_path = os.path.join(PROJECT_ROOT, self._input_directory, filename)

        # Validate that the file exists on disk
        if not os.path.exists(full_path):
            logger.error("CSV file not found: %s", full_path)
            raise FileNotFoundError(f"CSV file not found: {full_path}")

        # Log the file loading operation
        logger.info("Loading CSV file: %s", full_path)

        # Read the CSV file into a DataFrame with UTF-8 encoding
        dataframe = pd.read_csv(full_path, encoding="utf-8")

        # Log the loaded DataFrame dimensions
        logger.info(
            "CSV loaded successfully: %d rows x %d columns",
            dataframe.shape[0],
            dataframe.shape[1]
        )

        # Return the loaded DataFrame
        return dataframe

    def load_supermarket_sales(self):
        """
        Load the supermarket sales dataset using configured filename.

        Returns
        -------
        pandas.DataFrame
            DataFrame containing the supermarket sales data.
        """
        # Retrieve the supermarket sales filename from settings
        filename = get_setting(
            self._settings, "data", "supermarket_sales_file",
            default="supermarket_sales.csv"
        )

        # Log the specific dataset being loaded
        logger.info("Loading supermarket sales dataset: %s", filename)

        # Delegate to the generic CSV loader
        return self.load_csv(filename=filename)
