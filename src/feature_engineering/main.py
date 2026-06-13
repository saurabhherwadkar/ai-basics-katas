# =============================================================================
# Feature Engineering - Main Entry Point
# =============================================================================
# Orchestrates the feature engineering workflow: load data, validate,
# and analyze missing values in the dataset.
# =============================================================================

import os  # Operating system path utilities

import pandas as pd  # Pandas library for DataFrame operations

from src.logger_setup import setup_logger  # Logging utility
from src.config_loader import load_settings, get_setting, PROJECT_ROOT  # Config access
from src.feature_engineering.data_validator import DataValidator  # Validation
from src.feature_engineering.missing_value_analyzer import MissingValueAnalyzer  # Analysis

# Initialize module-level logger instance
logger = setup_logger(__name__)


def run_feature_engineering():
    """
    Execute the feature engineering data validation workflow.

    Loads the supermarket sales dataset, validates its structure,
    and analyzes missing values to prepare for downstream processing.

    Returns
    -------
    dict
        Dictionary containing validation_results and missing_report.
    """
    # Log the start of the feature engineering workflow
    logger.info("Starting feature engineering workflow")

    # Load application settings
    settings = load_settings()

    # Retrieve the input data directory path
    input_directory = get_setting(settings, "data", "input_directory", default="data")

    # Retrieve the dataset filename
    dataset_filename = get_setting(
        settings, "data", "supermarket_sales_file",
        default="supermarket_sales.csv"
    )

    # Construct the full path to the dataset file
    dataset_path = os.path.join(PROJECT_ROOT, input_directory, dataset_filename)

    # Validate that the dataset file exists
    if not os.path.exists(dataset_path):
        logger.error("Dataset file not found: %s", dataset_path)
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    # Load the dataset into a DataFrame
    logger.info("Loading dataset from: %s", dataset_path)
    dataframe = pd.read_csv(dataset_path)

    # Create a working copy to preserve the original data
    data_copy = dataframe.copy()

    # Log the dataset dimensions
    logger.info("Dataset loaded: %d rows x %d columns", data_copy.shape[0], data_copy.shape[1])

    # Step 1: Validate the DataFrame structure
    validator = DataValidator()
    validation_results = validator.validate_dataframe(data_copy)

    # Display the validation results
    print("Validation Results:")
    print(f"  Valid: {validation_results['is_valid']}")
    print(f"  Rows: {validation_results['row_count']}")
    print(f"  Columns: {validation_results['column_count']}")

    # Step 2: Analyze missing values
    analyzer = MissingValueAnalyzer()
    missing_proportions = analyzer.compute_missing_proportions(data_copy)

    # Display missing value proportions
    print("\nMissing Value Proportions:")
    print(missing_proportions)

    # Step 3: Generate comprehensive summary report
    missing_report = analyzer.generate_summary_report(data_copy)

    # Display the summary report
    print(f"\nCompleteness: {missing_report['completeness_ratio'] * 100:.1f}%")

    # Log successful completion
    logger.info("Feature engineering workflow completed successfully")

    # Return results for potential downstream use
    return {
        "validation_results": validation_results,
        "missing_report": missing_report
    }


# Execute when script is run directly
if __name__ == "__main__":
    run_feature_engineering()
