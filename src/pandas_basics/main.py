# =============================================================================
# Pandas Basics - Main Entry Point
# =============================================================================
# Orchestrates the pandas basics workflow: load data, build DataFrame,
# display results, and export to CSV and Excel formats.
# =============================================================================

from src.logger_setup import setup_logger  # Logging utility
from src.pandas_basics.country_data_provider import CountryDataProvider  # Data source
from src.pandas_basics.dataframe_builder import DataFrameBuilder  # Builder
from src.pandas_basics.data_exporter import DataExporter  # Exporter

# Initialize module-level logger instance
logger = setup_logger(__name__)


def run_pandas_basics():
    """
    Execute the complete pandas basics demonstration workflow.

    This function coordinates the data loading, DataFrame construction,
    display, and export operations in sequence.

    Returns
    -------
    pandas.DataFrame
        The constructed DataFrame for further use if needed.
    """
    # Log the start of the pandas basics workflow
    logger.info("Starting pandas basics workflow")

    # Step 1: Initialize the country data provider
    data_provider = CountryDataProvider()

    # Step 2: Retrieve the raw country data dictionary
    country_data = data_provider.get_data()

    # Step 3: Initialize the DataFrame builder
    builder = DataFrameBuilder()

    # Step 4: Construct the DataFrame from country data
    dataframe = builder.build_from_dict(country_data)

    # Step 5: Display the DataFrame contents to console
    builder.display_dataframe(dataframe)

    # Step 6: Initialize the data exporter
    exporter = DataExporter()

    # Step 7: Export the DataFrame to CSV format
    exporter.export_to_csv(dataframe)

    # Step 8: Export the DataFrame to Excel format
    exporter.export_to_excel(dataframe)

    # Log successful completion of the workflow
    logger.info("Pandas basics workflow completed successfully")

    # Return the DataFrame for potential downstream use
    return dataframe


# Execute when script is run directly
if __name__ == "__main__":
    run_pandas_basics()
