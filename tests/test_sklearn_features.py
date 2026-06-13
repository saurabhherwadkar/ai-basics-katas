# =============================================================================
# Unit Tests for Sklearn Features Module
# =============================================================================
# Tests DataLoader, NumericAggregator, FeatureTransformer, FeatureScaler,
# CategoricalEncoder, and DatetimeDecomposer for correct transformations.
# =============================================================================

import os  # Operating system path utilities
import pytest  # Pytest testing framework
import pandas as pd  # Pandas for DataFrame operations
import numpy as np  # NumPy for numerical assertions

from src.sklearn_features.data_loader import DataLoader  # Data loader
from src.sklearn_features.numeric_aggregator import NumericAggregator  # Aggregator
from src.sklearn_features.feature_transformer import FeatureTransformer  # Transformer
from src.sklearn_features.feature_scaler import FeatureScaler  # Scaler
from src.sklearn_features.categorical_encoder import CategoricalEncoder  # Encoder
from src.sklearn_features.datetime_decomposer import DatetimeDecomposer  # Decomposer


class TestDataLoader:
    """Tests for the DataLoader class."""

    def test_load_csv_returns_dataframe(self):
        """Verify CSV loading returns a pandas DataFrame."""
        # Create loader instance
        loader = DataLoader()
        # Load the supermarket sales CSV
        df = loader.load_supermarket_sales()
        # Assert result is a DataFrame
        assert isinstance(df, pd.DataFrame)

    def test_load_csv_non_empty(self):
        """Verify loaded DataFrame is not empty."""
        # Create loader instance
        loader = DataLoader()
        # Load the dataset
        df = loader.load_supermarket_sales()
        # Assert DataFrame has rows
        assert len(df) > 0

    def test_load_csv_file_not_found(self):
        """Verify FileNotFoundError for non-existent file."""
        # Create loader instance
        loader = DataLoader()
        # Assert FileNotFoundError for invalid filename
        with pytest.raises(FileNotFoundError):
            loader.load_csv(filename="non_existent_file.csv")

    def test_load_csv_no_params_raises_value_error(self):
        """Verify ValueError when no filename or filepath provided."""
        # Create loader instance
        loader = DataLoader()
        # Assert ValueError when both params are None
        with pytest.raises(ValueError):
            loader.load_csv()

    def test_load_supermarket_sales_has_expected_columns(self):
        """Verify loaded dataset contains expected column names."""
        # Create loader instance
        loader = DataLoader()
        # Load the dataset
        df = loader.load_supermarket_sales()
        # Assert key columns exist
        assert "Branch" in df.columns
        assert "Unit price" in df.columns
        assert "Rating" in df.columns


class TestNumericAggregator:
    """Tests for the NumericAggregator class."""

    def test_add_group_mean_creates_columns(self, sample_dataframe):
        """Verify group mean adds new columns to DataFrame."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Add group mean for Tax 5%
        result = aggregator.add_group_mean(sample_dataframe, ["Tax 5%"])
        # Assert new mean column exists
        assert "tax_5%_mean" in result.columns

    def test_add_group_mean_correct_values(self, sample_dataframe):
        """Verify group mean values are mathematically correct."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Add group mean for Unit price
        result = aggregator.add_group_mean(sample_dataframe, ["Unit price"])
        # Get mean for branch A (74.69 + 15.28) / 2 = 44.985
        branch_a_mean = result[result['Branch'] == 'A']['unit_price_mean'].iloc[0]
        # Assert correct mean value
        assert branch_a_mean == pytest.approx(44.985, abs=0.01)

    def test_add_group_mean_invalid_column_raises_key_error(self, sample_dataframe):
        """Verify KeyError for non-existent target column."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Assert KeyError for invalid column
        with pytest.raises(KeyError):
            aggregator.add_group_mean(sample_dataframe, ["NonExistent"])

    def test_add_group_mean_invalid_groupby_raises_key_error(self, sample_dataframe):
        """Verify KeyError for non-existent groupby column."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Assert KeyError for invalid groupby column
        with pytest.raises(KeyError):
            aggregator.add_group_mean(
                sample_dataframe, ["Unit price"], groupby_column="Invalid"
            )

    def test_add_group_std_creates_columns(self, sample_dataframe):
        """Verify group std adds new columns to DataFrame."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Add group std for Tax 5%
        result = aggregator.add_group_std(sample_dataframe, ["Tax 5%"])
        # Assert new std column exists
        assert "tax_5%_std" in result.columns

    def test_add_group_count_creates_columns(self, sample_dataframe):
        """Verify group count adds new columns to DataFrame."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Add group count for Gender
        result = aggregator.add_group_count(sample_dataframe, ["Gender"])
        # Assert new count column exists
        assert "gender_count" in result.columns

    def test_add_binary_indicator_creates_column(self, sample_dataframe):
        """Verify binary indicator creates a new column."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Add binary indicator for Unit price > 50
        result = aggregator.add_binary_indicator(sample_dataframe, "Unit price", 50)
        # Assert indicator column exists
        assert "unit_price_above_50" in result.columns

    def test_add_binary_indicator_correct_values(self, sample_dataframe):
        """Verify binary indicator values are correct (0 or 1)."""
        # Create aggregator instance
        aggregator = NumericAggregator()
        # Add binary indicator for Unit price > 50
        result = aggregator.add_binary_indicator(sample_dataframe, "Unit price", 50)
        # Assert all values are 0 or 1
        assert set(result["unit_price_above_50"].unique()).issubset({0, 1})
        # Assert first row (74.69 > 50) is 1
        assert result["unit_price_above_50"].iloc[0] == 1
        # Assert second row (15.28 > 50) is 0
        assert result["unit_price_above_50"].iloc[1] == 0


class TestFeatureTransformer:
    """Tests for the FeatureTransformer class."""

    def test_apply_log_transform_creates_column(self, sample_dataframe):
        """Verify log transform adds a new column."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Apply log transform to cogs
        result = transformer.apply_log_transform(sample_dataframe, "cogs")
        # Assert new log column exists
        assert "log_cogs" in result.columns

    def test_apply_log_transform_correct_values(self, sample_dataframe):
        """Verify log transform values are mathematically correct."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Apply log transform to cogs
        result = transformer.apply_log_transform(sample_dataframe, "cogs")
        # Verify first value: log(522.83 + 1)
        expected = np.log(522.83 + 1)
        # Assert correct computation
        assert result["log_cogs"].iloc[0] == pytest.approx(expected, abs=0.001)

    def test_apply_log_transform_invalid_column_raises_key_error(self, sample_dataframe):
        """Verify KeyError for non-existent column."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Assert KeyError for invalid column
        with pytest.raises(KeyError):
            transformer.apply_log_transform(sample_dataframe, "NonExistent")

    def test_apply_log_transform_negative_values_raises_value_error(self):
        """Verify ValueError when log would produce invalid result."""
        # Create DataFrame with negative values
        df = pd.DataFrame({'negative_col': [-5, -3, -1]})
        # Create transformer instance
        transformer = FeatureTransformer()
        # Assert ValueError for log of negative
        with pytest.raises(ValueError):
            transformer.apply_log_transform(df, "negative_col", offset=0)

    def test_apply_square_transform_creates_column(self, sample_dataframe):
        """Verify square transform adds a new column."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Apply square transform to gross income
        result = transformer.apply_square_transform(sample_dataframe, "gross income")
        # Assert new squared column exists
        assert "gross_income_squared" in result.columns

    def test_apply_square_transform_correct_values(self, sample_dataframe):
        """Verify square transform values are mathematically correct."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Apply square transform to gross income
        result = transformer.apply_square_transform(sample_dataframe, "gross income")
        # Verify first value: 26.14^2
        expected = np.square(26.14)
        # Assert correct computation
        assert result["gross_income_squared"].iloc[0] == pytest.approx(expected, abs=0.01)

    def test_apply_interaction_creates_column(self, sample_dataframe):
        """Verify interaction feature creates a new column."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Apply interaction between Unit price and Quantity
        result = transformer.apply_interaction(sample_dataframe, "Unit price", "Quantity")
        # Assert interaction column exists
        assert "unit_price_x_quantity" in result.columns

    def test_apply_interaction_correct_values(self, sample_dataframe):
        """Verify interaction feature values are correct products."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Apply interaction between Unit price and Quantity
        result = transformer.apply_interaction(sample_dataframe, "Unit price", "Quantity")
        # Verify first value: 74.69 * 7
        expected = 74.69 * 7
        # Assert correct multiplication
        assert result["unit_price_x_quantity"].iloc[0] == pytest.approx(expected, abs=0.01)

    def test_apply_interaction_missing_column_raises_key_error(self, sample_dataframe):
        """Verify KeyError when column does not exist."""
        # Create transformer instance
        transformer = FeatureTransformer()
        # Assert KeyError for invalid column
        with pytest.raises(KeyError):
            transformer.apply_interaction(sample_dataframe, "Unit price", "Missing")


class TestFeatureScaler:
    """Tests for the FeatureScaler class."""

    def test_scale_columns_produces_zero_to_one(self, sample_dataframe):
        """Verify scaled values are within [0, 1] range."""
        # Create scaler instance
        scaler = FeatureScaler()
        # Scale the Rating column
        result = scaler.scale_columns(sample_dataframe, ["Rating"])
        # Assert min is 0
        assert result["Rating"].min() == pytest.approx(0.0, abs=0.001)
        # Assert max is 1
        assert result["Rating"].max() == pytest.approx(1.0, abs=0.001)

    def test_scale_columns_preserves_row_count(self, sample_dataframe):
        """Verify scaling preserves the number of rows."""
        # Record original row count
        original_rows = len(sample_dataframe)
        # Create scaler instance
        scaler = FeatureScaler()
        # Scale the Rating column
        result = scaler.scale_columns(sample_dataframe, ["Rating"])
        # Assert row count unchanged
        assert len(result) == original_rows

    def test_scale_columns_empty_list_raises_value_error(self, sample_dataframe):
        """Verify ValueError for empty columns list."""
        # Create scaler instance
        scaler = FeatureScaler()
        # Assert ValueError for empty list
        with pytest.raises(ValueError):
            scaler.scale_columns(sample_dataframe, [])

    def test_scale_columns_invalid_column_raises_key_error(self, sample_dataframe):
        """Verify KeyError for non-existent column."""
        # Create scaler instance
        scaler = FeatureScaler()
        # Assert KeyError for invalid column
        with pytest.raises(KeyError):
            scaler.scale_columns(sample_dataframe, ["NonExistent"])

    def test_get_scaler_params_after_fit(self, sample_dataframe):
        """Verify scaler parameters available after fitting."""
        # Create scaler instance
        scaler = FeatureScaler()
        # Scale to trigger fitting
        scaler.scale_columns(sample_dataframe, ["Rating"])
        # Get scaler parameters
        params = scaler.get_scaler_params()
        # Assert parameters are returned
        assert "data_min" in params
        assert "data_max" in params

    def test_get_scaler_params_before_fit(self):
        """Verify empty dict returned before fitting."""
        # Create scaler instance
        scaler = FeatureScaler()
        # Get params before fitting
        params = scaler.get_scaler_params()
        # Assert empty dict returned
        assert params == {}


class TestCategoricalEncoder:
    """Tests for the CategoricalEncoder class."""

    def test_one_hot_encode_returns_dataframe(self, sample_dataframe):
        """Verify one-hot encoding returns a DataFrame."""
        # Create encoder instance
        encoder = CategoricalEncoder()
        # Encode Gender column
        result = encoder.one_hot_encode(sample_dataframe, ["Gender"])
        # Assert result is a DataFrame
        assert isinstance(result, pd.DataFrame)

    def test_one_hot_encode_creates_binary_columns(self, sample_dataframe):
        """Verify encoding creates binary (0/1) columns."""
        # Create encoder instance
        encoder = CategoricalEncoder()
        # Encode Gender column
        result = encoder.one_hot_encode(sample_dataframe, ["Gender"])
        # Assert all values are 0 or 1
        assert set(result.values.flatten()).issubset({0, 1, True, False})

    def test_one_hot_encode_correct_column_count(self, sample_dataframe):
        """Verify correct number of dummy columns created."""
        # Create encoder instance
        encoder = CategoricalEncoder()
        # Encode Gender column (2 unique values)
        result = encoder.one_hot_encode(sample_dataframe, ["Gender"])
        # Assert 2 columns for Gender (Male, Female)
        assert len(result.columns) == 2

    def test_one_hot_encode_empty_columns_raises_value_error(self, sample_dataframe):
        """Verify ValueError for empty columns list."""
        # Create encoder instance
        encoder = CategoricalEncoder()
        # Assert ValueError for empty list
        with pytest.raises(ValueError):
            encoder.one_hot_encode(sample_dataframe, [])

    def test_one_hot_encode_invalid_column_raises_key_error(self, sample_dataframe):
        """Verify KeyError for non-existent column."""
        # Create encoder instance
        encoder = CategoricalEncoder()
        # Assert KeyError for invalid column
        with pytest.raises(KeyError):
            encoder.one_hot_encode(sample_dataframe, ["NonExistent"])

    def test_encode_and_merge_adds_columns(self, sample_dataframe):
        """Verify encode_and_merge adds encoded columns to DataFrame."""
        # Create encoder instance
        encoder = CategoricalEncoder()
        # Record original column count
        original_cols = len(sample_dataframe.columns)
        # Encode and merge Gender
        result = encoder.encode_and_merge(sample_dataframe, ["Gender"])
        # Assert columns were added (minus 1 original, plus 2 encoded)
        assert len(result.columns) == original_cols - 1 + 2


class TestDatetimeDecomposer:
    """Tests for the DatetimeDecomposer class."""

    def test_convert_to_datetime_changes_type(self, sample_dataframe):
        """Verify column type is converted to datetime."""
        # Create decomposer instance
        decomposer = DatetimeDecomposer()
        # Convert Date column
        result = decomposer.convert_to_datetime(sample_dataframe, "Date")
        # Assert column is datetime type
        assert pd.api.types.is_datetime64_any_dtype(result["Date"])

    def test_convert_to_datetime_invalid_column_raises_key_error(self, sample_dataframe):
        """Verify KeyError for non-existent column."""
        # Create decomposer instance
        decomposer = DatetimeDecomposer()
        # Assert KeyError for invalid column
        with pytest.raises(KeyError):
            decomposer.convert_to_datetime(sample_dataframe, "NonExistent")

    def test_decompose_datetime_creates_year_month_day(self, sample_dataframe):
        """Verify decomposition creates Year, Month, Day columns."""
        # Create decomposer instance
        decomposer = DatetimeDecomposer()
        # First convert to datetime
        sample_dataframe = decomposer.convert_to_datetime(sample_dataframe, "Date")
        # Then decompose
        result = decomposer.decompose_datetime(sample_dataframe, "Date")
        # Assert Year, Month, Day columns exist
        assert "Year" in result.columns
        assert "Month" in result.columns
        assert "Day" in result.columns

    def test_decompose_datetime_correct_values(self, sample_dataframe):
        """Verify decomposed values are correct."""
        # Create decomposer instance
        decomposer = DatetimeDecomposer()
        # Convert and decompose
        sample_dataframe = decomposer.convert_to_datetime(sample_dataframe, "Date")
        result = decomposer.decompose_datetime(sample_dataframe, "Date")
        # First row is 1/5/2019 so Year=2019, Month=1, Day=5
        assert result["Year"].iloc[0] == 2019
        assert result["Month"].iloc[0] == 1
        assert result["Day"].iloc[0] == 5

    def test_decompose_datetime_non_datetime_raises_type_error(self, sample_dataframe):
        """Verify TypeError when column is not datetime type."""
        # Create decomposer instance
        decomposer = DatetimeDecomposer()
        # Try to decompose non-datetime column (Date is still string)
        with pytest.raises(TypeError):
            decomposer.decompose_datetime(sample_dataframe, "Date")

    def test_add_day_of_week_creates_column(self, sample_dataframe):
        """Verify day-of-week extraction creates the column."""
        # Create decomposer instance
        decomposer = DatetimeDecomposer()
        # Convert to datetime first
        sample_dataframe = decomposer.convert_to_datetime(sample_dataframe, "Date")
        # Add day of week
        result = decomposer.add_day_of_week(sample_dataframe, "Date")
        # Assert DayOfWeek column exists
        assert "DayOfWeek" in result.columns

    def test_add_day_of_week_values_range(self, sample_dataframe):
        """Verify day-of-week values are in valid range 0-6."""
        # Create decomposer instance
        decomposer = DatetimeDecomposer()
        # Convert to datetime first
        sample_dataframe = decomposer.convert_to_datetime(sample_dataframe, "Date")
        # Add day of week
        result = decomposer.add_day_of_week(sample_dataframe, "Date")
        # Assert all values are between 0 and 6
        assert result["DayOfWeek"].min() >= 0
        assert result["DayOfWeek"].max() <= 6
