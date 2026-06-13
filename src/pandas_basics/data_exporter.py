# =============================================================================
# Data Exporter Module
# =============================================================================
# Single Responsibility: Export pandas DataFrames to various file formats.
# Supports CSV and Excel output with configurable file paths.
# =============================================================================

import os  # Operating system path utilities

import pandas as pd  # Pandas library for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility
from src.config_loader import load_settings, get_setting, PROJECT_ROOT  # Config access

# Initialize module-level logger instance
logger = setup_logger(__name__)


class DataExporter:
    """
    Exports pandas DataFrames to CSV and Excel file formats.

    This class handles all file output operations, ensuring proper
    directory creation and error handling during export.
    """

    def __init__(self, settings=None):
        """
        Initialize the data exporter with configuration settings.

        Parameters
        ----------
        settings : dict, optional
            Pre-loaded settings dictionary. Loads from file if not provided.
        """
        # Load settings from configuration file if not provided
        if settings is None:
            settings = load_settings()

        # Store settings for later use
        self._settings = settings

        # Retrieve output directory from settings
        self._output_directory = get_setting(
            settings, "data", "output_directory", default="output"
        )

        # Construct the full output directory path
        self._output_path = os.path.join(PROJECT_ROOT, self._output_directory)

        # Ensure the output directory exists on disk
        os.makedirs(self._output_path, exist_ok=True)

        # Log successful initialization
        logger.info("DataExporter initialized with output path: %s", self._output_path)

    def export_to_csv(self, dataframe, filename=None):
        """
        Export a DataFrame to CSV format.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to export.
        filename : str, optional
            Output filename. Uses settings default if not provided.

        Returns
        -------
        str
            The absolute file path of the exported CSV file.

        Raises
        ------
        TypeError
            If the input is not a pandas DataFrame.
        IOError
            If the file cannot be written to disk.
        """
        # Validate the input DataFrame type
        if not isinstance(dataframe, pd.DataFrame):
            logger.error("Cannot export non-DataFrame to CSV")
            raise TypeError("Input must be a pandas DataFrame")

        # Use default filename from settings if none provided
        if filename is None:
            filename = get_setting(
                self._settings, "pandas", "output_csv_filename",
                default="country_data.csv"
            )

        # Construct the full file path for output
        file_path = os.path.join(self._output_path, filename)

        # Log the export operation
        logger.info("Exporting DataFrame to CSV: %s", file_path)

        try:
            # Write the DataFrame to CSV format
            dataframe.to_csv(file_path, encoding="utf-8")
            # Log successful export
            logger.info("CSV export successful: %s", file_path)
        except IOError as io_error:
            # Log the IO error with details
            logger.error("Failed to export CSV: %s", str(io_error))
            # Re-raise the exception for caller handling
            raise

        # Return the path of the exported file
        return file_path

    def export_to_excel(self, dataframe, filename=None):
        """
        Export a DataFrame to Excel (.xlsx) format.

        Parameters
        ----------
        dataframe : pandas.DataFrame
            The DataFrame to export.
        filename : str, optional
            Output filename. Uses settings default if not provided.

        Returns
        -------
        str
            The absolute file path of the exported Excel file.

        Raises
        ------
        TypeError
            If the input is not a pandas DataFrame.
        IOError
            If the file cannot be written to disk.
        """
        # Validate the input DataFrame type
        if not isinstance(dataframe, pd.DataFrame):
            logger.error("Cannot export non-DataFrame to Excel")
            raise TypeError("Input must be a pandas DataFrame")

        # Use default filename from settings if none provided
        if filename is None:
            filename = get_setting(
                self._settings, "pandas", "output_excel_filename",
                default="country_data.xlsx"
            )

        # Construct the full file path for output
        file_path = os.path.join(self._output_path, filename)

        # Log the export operation
        logger.info("Exporting DataFrame to Excel: %s", file_path)

        try:
            # Write the DataFrame to Excel format using openpyxl engine
            dataframe.to_excel(file_path, engine="openpyxl")
            # Log successful export
            logger.info("Excel export successful: %s", file_path)
        except IOError as io_error:
            # Log the IO error with details
            logger.error("Failed to export Excel: %s", str(io_error))
            # Re-raise the exception for caller handling
            raise

        # Return the path of the exported file
        return file_path
