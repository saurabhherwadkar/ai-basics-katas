# =============================================================================
# Sklearn Feature Engineering - Main Entry Point
# =============================================================================
# Orchestrates the sklearn-based feature engineering workflow:
# load data, aggregate, transform, scale, encode, and decompose datetime.
# =============================================================================

from src.logger_setup import setup_logger  # Logging utility
from src.config_loader import load_settings, get_setting  # Config access
from src.sklearn_features.data_loader import DataLoader  # Data loading
from src.sklearn_features.numeric_aggregator import NumericAggregator  # Aggregations
from src.sklearn_features.feature_transformer import FeatureTransformer  # Transforms
from src.sklearn_features.feature_scaler import FeatureScaler  # Scaling
from src.sklearn_features.categorical_encoder import CategoricalEncoder  # Encoding
from src.sklearn_features.datetime_decomposer import DatetimeDecomposer  # Datetime
from src.sklearn_features.visualization_helper import VisualizationHelper  # Plots

# Initialize module-level logger instance
logger = setup_logger(__name__)


def run_sklearn_features():
    """
    Execute the complete sklearn feature engineering demonstration.

    Performs numeric aggregation, mathematical transformation,
    feature scaling, categorical encoding, and datetime decomposition
    on the supermarket sales dataset.

    Returns
    -------
    pandas.DataFrame
        The fully transformed DataFrame.
    """
    # Log the start of the sklearn features workflow
    logger.info("Starting sklearn feature engineering workflow")

    # Load application settings
    settings = load_settings()

    # --- Step 1: Load the dataset ---
    logger.info("Step 1: Loading supermarket sales data")
    loader = DataLoader(settings=settings)
    dataframe = loader.load_supermarket_sales()
    # Display the first few rows
    print("Dataset Head:")
    print(dataframe.head())

    # --- Step 2: Numeric aggregations ---
    logger.info("Step 2: Computing numeric aggregations")
    aggregator = NumericAggregator(settings=settings)

    # Retrieve aggregation configuration from settings
    mean_columns = get_setting(
        settings, "feature_engineering", "mean_columns",
        default=["Tax 5%", "Unit price"]
    )
    std_columns = get_setting(
        settings, "feature_engineering", "std_columns",
        default=["Tax 5%", "Unit price"]
    )
    count_columns = get_setting(
        settings, "feature_engineering", "count_columns",
        default=["Product line", "Gender"]
    )
    threshold = get_setting(
        settings, "feature_engineering", "unit_price_threshold",
        default=50
    )

    # Apply group mean transformation
    dataframe = aggregator.add_group_mean(dataframe, mean_columns)
    # Apply group standard deviation transformation
    dataframe = aggregator.add_group_std(dataframe, std_columns)
    # Apply group count transformation
    dataframe = aggregator.add_group_count(dataframe, count_columns)
    # Apply binary indicator for unit price threshold
    dataframe = aggregator.add_binary_indicator(dataframe, "Unit price", threshold)

    # Display aggregation results
    print("\nAggregation Results:")
    print(dataframe[['Branch', 'tax_5%_mean', 'unit_price_mean']].head(10))

    # --- Step 3: Mathematical transformations ---
    logger.info("Step 3: Applying mathematical transformations")
    transformer = FeatureTransformer()

    # Apply log transformation to cost of goods sold
    dataframe = transformer.apply_log_transform(dataframe, "cogs")
    # Apply square transformation to gross income
    dataframe = transformer.apply_square_transform(dataframe, "gross income")

    # Display transformation results
    print("\nTransformation Results:")
    print(dataframe[['cogs', 'log_cogs', 'gross income', 'gross_income_squared']].head())

    # --- Step 4: Visualization ---
    logger.info("Step 4: Generating visualizations")
    visualizer = VisualizationHelper(settings=settings)

    # Plot histogram comparison of cogs vs log_cogs
    visualizer.plot_histogram_comparison(
        dataframe['cogs'],
        dataframe['log_cogs'],
        title_one="COGS (Original)",
        title_two="COGS (Log Transformed)"
    )

    # --- Step 5: Feature scaling ---
    logger.info("Step 5: Applying MinMax scaling")
    scaler = FeatureScaler()

    # Display pre-scaling ranges
    print(f"\nGross income range: {dataframe['gross income'].min():.4f} to {dataframe['gross income'].max():.4f}")
    print(f"Rating range: {dataframe['Rating'].min():.4f} to {dataframe['Rating'].max():.4f}")

    # Apply MinMax scaling to gross income and Rating
    dataframe = scaler.scale_columns(dataframe, ["gross income", "Rating"])

    # Plot scaled distributions
    visualizer.plot_histogram_comparison(
        dataframe['gross income'],
        dataframe['Rating'],
        title_one="Gross Income (Scaled)",
        title_two="Rating (Scaled)"
    )

    # --- Step 6: Categorical encoding ---
    logger.info("Step 6: Encoding categorical variables")
    encoder = CategoricalEncoder()

    # Apply one-hot encoding to Gender and Payment columns
    encoded_df = encoder.one_hot_encode(dataframe, ['Gender', 'Payment'])
    # Display encoded results
    print("\nOne-Hot Encoded Columns:")
    print(encoded_df.head())

    # --- Step 7: Datetime decomposition ---
    logger.info("Step 7: Decomposing datetime features")
    decomposer = DatetimeDecomposer()

    # Convert Date column to datetime type
    dataframe = decomposer.convert_to_datetime(dataframe, 'Date')
    # Decompose into Year, Month, Day components
    dataframe = decomposer.decompose_datetime(dataframe, 'Date')

    # Display datetime decomposition results
    print("\nDatetime Decomposition:")
    print(dataframe[['Date', 'Year', 'Month', 'Day']].head())

    # Log successful completion
    logger.info("Sklearn feature engineering workflow completed successfully")

    # Return the fully transformed DataFrame
    return dataframe


# Execute when script is run directly
if __name__ == "__main__":
    run_sklearn_features()
