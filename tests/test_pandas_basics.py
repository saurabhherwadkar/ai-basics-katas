# =============================================================================
# Unit Tests for Pandas Basics Module
# =============================================================================
# Tests CountryDataProvider, DataFrameBuilder, and DataExporter
# for correct data loading, DataFrame construction, and file export.
# =============================================================================

import os  # Operating system path utilities
import pytest  # Pytest testing framework
import pandas as pd  # Pandas for DataFrame assertions

from src.pandas_basics.country_data_provider import CountryDataProvider  # Data provider
from src.pandas_basics.dataframe_builder import DataFrameBuilder  # Builder
from src.pandas_basics.data_exporter import DataExporter  # Exporter


class TestCountryDataProvider:
    """Tests for the CountryDataProvider class."""

    def test_init_creates_provider(self):
        """Verify provider initializes without errors."""
        # Create a new provider instance
        provider = CountryDataProvider()
        # Assert the instance is not None
        assert provider is not None

    def test_get_data_returns_dict(self):
        """Verify get_data returns a dictionary of country data."""
        # Create provider and get data
        provider = CountryDataProvider()
        data = provider.get_data()
        # Assert result is a dictionary
        assert isinstance(data, dict)

    def test_get_data_contains_20_countries(self):
        """Verify the dataset contains exactly 20 countries."""
        # Create provider and get data
        provider = CountryDataProvider()
        data = provider.get_data()
        # Assert 20 country entries
        assert len(data) == 20

    def test_get_country_codes_returns_list(self):
        """Verify country codes are returned as a list."""
        # Create provider and get codes
        provider = CountryDataProvider()
        codes = provider.get_country_codes()
        # Assert result is a list
        assert isinstance(codes, list)
        # Assert all codes are 3-letter strings
        assert all(len(code) == 3 for code in codes)

    def test_get_country_by_code_valid(self):
        """Verify valid country code returns correct data."""
        # Create provider and look up USA
        provider = CountryDataProvider()
        usa_data = provider.get_country_by_code("USA")
        # Assert the country name is correct
        assert usa_data["COUNTRY"] == "US"
        # Assert population is present
        assert usa_data["POP"] == 329.74

    def test_get_country_by_code_case_insensitive(self):
        """Verify country code lookup is case-insensitive."""
        # Create provider and look up with lowercase
        provider = CountryDataProvider()
        result = provider.get_country_by_code("usa")
        # Assert data is returned
        assert result is not None
        # Assert correct country
        assert result["COUNTRY"] == "US"

    def test_get_country_by_code_invalid_returns_none(self):
        """Verify invalid country code returns None."""
        # Create provider and look up invalid code
        provider = CountryDataProvider()
        result = provider.get_country_by_code("ZZZ")
        # Assert None is returned
        assert result is None

    def test_get_country_by_code_empty_string(self):
        """Verify empty string returns None."""
        # Create provider and look up empty string
        provider = CountryDataProvider()
        result = provider.get_country_by_code("")
        # Assert None is returned
        assert result is None

    def test_get_country_by_code_non_string(self):
        """Verify non-string input returns None."""
        # Create provider and pass integer
        provider = CountryDataProvider()
        result = provider.get_country_by_code(123)
        # Assert None is returned
        assert result is None

    def test_get_column_names_returns_tuple(self):
        """Verify column names are returned as a tuple."""
        # Create provider and get column names
        provider = CountryDataProvider()
        columns = provider.get_column_names()
        # Assert result is a tuple
        assert isinstance(columns, tuple)
        # Assert expected columns are present
        assert 'COUNTRY' in columns
        assert 'POP' in columns


class TestDataFrameBuilder:
    """Tests for the DataFrameBuilder class."""

    def test_build_from_dict_creates_dataframe(self, sample_country_data):
        """Verify DataFrame is created from valid dictionary input."""
        # Create builder and build DataFrame
        builder = DataFrameBuilder()
        df = builder.build_from_dict(sample_country_data)
        # Assert result is a DataFrame
        assert isinstance(df, pd.DataFrame)

    def test_build_from_dict_correct_shape(self, sample_country_data):
        """Verify DataFrame has correct dimensions."""
        # Create builder and build DataFrame
        builder = DataFrameBuilder()
        df = builder.build_from_dict(sample_country_data)
        # Assert correct number of rows (3 countries)
        assert df.shape[0] == 3

    def test_build_from_dict_none_raises_value_error(self):
        """Verify ValueError raised for None input."""
        # Create builder
        builder = DataFrameBuilder()
        # Assert ValueError is raised
        with pytest.raises(ValueError):
            builder.build_from_dict(None)

    def test_build_from_dict_non_dict_raises_type_error(self):
        """Verify TypeError raised for non-dict input."""
        # Create builder
        builder = DataFrameBuilder()
        # Assert TypeError is raised for list input
        with pytest.raises(TypeError):
            builder.build_from_dict([1, 2, 3])

    def test_build_from_dict_empty_raises_value_error(self):
        """Verify ValueError raised for empty dictionary."""
        # Create builder
        builder = DataFrameBuilder()
        # Assert ValueError is raised for empty dict
        with pytest.raises(ValueError):
            builder.build_from_dict({})

    def test_display_dataframe_returns_string(self, sample_country_data):
        """Verify display method returns string representation."""
        # Create builder and build DataFrame
        builder = DataFrameBuilder()
        df = builder.build_from_dict(sample_country_data)
        # Display the DataFrame
        result = builder.display_dataframe(df)
        # Assert result is a non-empty string
        assert isinstance(result, str)
        assert len(result) > 0

    def test_display_dataframe_non_df_raises_type_error(self):
        """Verify TypeError raised when displaying non-DataFrame."""
        # Create builder
        builder = DataFrameBuilder()
        # Assert TypeError is raised
        with pytest.raises(TypeError):
            builder.display_dataframe("not a dataframe")


class TestDataExporter:
    """Tests for the DataExporter class."""

    def test_export_to_csv_creates_file(self, sample_country_data, tmp_path):
        """Verify CSV export creates a file on disk."""
        # Create builder and build DataFrame
        builder = DataFrameBuilder()
        df = builder.build_from_dict(sample_country_data)
        # Create exporter
        exporter = DataExporter()
        # Export to CSV with custom filename
        file_path = exporter.export_to_csv(df, filename="test_export.csv")
        # Assert file exists
        assert os.path.exists(file_path)

    def test_export_to_csv_returns_path_string(self, sample_country_data):
        """Verify CSV export returns the file path as string."""
        # Create builder and build DataFrame
        builder = DataFrameBuilder()
        df = builder.build_from_dict(sample_country_data)
        # Create exporter
        exporter = DataExporter()
        # Export to CSV
        result = exporter.export_to_csv(df, filename="test_path.csv")
        # Assert result is a string path
        assert isinstance(result, str)
        # Assert path ends with .csv
        assert result.endswith(".csv")

    def test_export_to_csv_non_df_raises_type_error(self):
        """Verify TypeError raised when exporting non-DataFrame."""
        # Create exporter
        exporter = DataExporter()
        # Assert TypeError is raised
        with pytest.raises(TypeError):
            exporter.export_to_csv("not a dataframe")

    def test_export_to_excel_creates_file(self, sample_country_data):
        """Verify Excel export creates a file on disk."""
        # Create builder and build DataFrame
        builder = DataFrameBuilder()
        df = builder.build_from_dict(sample_country_data)
        # Create exporter
        exporter = DataExporter()
        # Export to Excel with custom filename
        file_path = exporter.export_to_excel(df, filename="test_export.xlsx")
        # Assert file exists
        assert os.path.exists(file_path)

    def test_export_to_excel_non_df_raises_type_error(self):
        """Verify TypeError raised when exporting non-DataFrame to Excel."""
        # Create exporter
        exporter = DataExporter()
        # Assert TypeError is raised
        with pytest.raises(TypeError):
            exporter.export_to_excel(42)
