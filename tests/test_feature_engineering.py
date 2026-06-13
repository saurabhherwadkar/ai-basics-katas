# =============================================================================
# Unit Tests for Feature Engineering Module
# =============================================================================
# Tests DataValidator and MissingValueAnalyzer for correct validation,
# null detection, and summary report generation.
# =============================================================================

import pytest  # Pytest testing framework
import pandas as pd  # Pandas for DataFrame creation
import numpy as np  # NumPy for NaN values

from src.feature_engineering.data_validator import DataValidator  # Validator
from src.feature_engineering.missing_value_analyzer import MissingValueAnalyzer  # Analyzer


class TestDataValidator:
    """Tests for the DataValidator class."""

    def test_validate_dataframe_valid(self, sample_dataframe):
        """Verify validation passes for a valid DataFrame."""
        # Create validator instance
        validator = DataValidator()
        # Run validation
        result = validator.validate_dataframe(sample_dataframe)
        # Assert the DataFrame is valid
        assert result["is_valid"] is True

    def test_validate_dataframe_returns_correct_counts(self, sample_dataframe):
        """Verify validation returns correct row and column counts."""
        # Create validator instance
        validator = DataValidator()
        # Run validation
        result = validator.validate_dataframe(sample_dataframe)
        # Assert correct row count
        assert result["row_count"] == 5
        # Assert correct column count
        assert result["column_count"] == 12

    def test_validate_dataframe_empty(self):
        """Verify validation fails for empty DataFrame."""
        # Create an empty DataFrame
        empty_df = pd.DataFrame()
        # Create validator instance
        validator = DataValidator()
        # Run validation
        result = validator.validate_dataframe(empty_df)
        # Assert the DataFrame is invalid
        assert result["is_valid"] is False
        # Assert issue is recorded
        assert len(result["issues"]) > 0

    def test_validate_dataframe_non_df_raises_type_error(self):
        """Verify TypeError raised for non-DataFrame input."""
        # Create validator instance
        validator = DataValidator()
        # Assert TypeError for dict input
        with pytest.raises(TypeError):
            validator.validate_dataframe({"key": "value"})

    def test_validate_dataframe_with_duplicates(self):
        """Verify validation detects duplicate rows."""
        # Create DataFrame with duplicate rows
        df = pd.DataFrame({'A': [1, 1, 2], 'B': [3, 3, 4]})
        # Create validator instance
        validator = DataValidator()
        # Run validation
        result = validator.validate_dataframe(df)
        # Assert duplicate issue is reported
        assert any("duplicate" in issue.lower() for issue in result["issues"])

    def test_validate_columns_exist_all_present(self, sample_dataframe):
        """Verify all required columns are found when they exist."""
        # Create validator instance
        validator = DataValidator()
        # Check for existing columns
        result = validator.validate_columns_exist(
            sample_dataframe, ["Branch", "Rating"]
        )
        # Assert all columns present
        assert result["all_present"] is True
        # Assert no missing columns
        assert result["missing_columns"] == []

    def test_validate_columns_exist_some_missing(self, sample_dataframe):
        """Verify missing columns are correctly identified."""
        # Create validator instance
        validator = DataValidator()
        # Check for non-existent column
        result = validator.validate_columns_exist(
            sample_dataframe, ["Branch", "NonExistent"]
        )
        # Assert not all present
        assert result["all_present"] is False
        # Assert missing column identified
        assert "NonExistent" in result["missing_columns"]

    def test_validate_no_nulls_clean_data(self):
        """Verify no-nulls validation passes for clean data."""
        # Create DataFrame without nulls
        df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
        # Create validator instance
        validator = DataValidator()
        # Run null validation
        result = validator.validate_no_nulls(df)
        # Assert no nulls found
        assert result["has_nulls"] is False

    def test_validate_no_nulls_with_nulls(self, sample_dataframe_with_nulls):
        """Verify no-nulls validation detects null values."""
        # Create validator instance
        validator = DataValidator()
        # Run null validation
        result = validator.validate_no_nulls(sample_dataframe_with_nulls)
        # Assert nulls are detected
        assert result["has_nulls"] is True
        # Assert correct columns with nulls
        assert "A" in result["null_counts"]
        assert "B" in result["null_counts"]

    def test_validate_no_nulls_specific_columns(self, sample_dataframe_with_nulls):
        """Verify null validation works for specific columns only."""
        # Create validator instance
        validator = DataValidator()
        # Check only column C (no nulls)
        result = validator.validate_no_nulls(sample_dataframe_with_nulls, columns=["C"])
        # Assert no nulls in column C
        assert result["has_nulls"] is False


class TestMissingValueAnalyzer:
    """Tests for the MissingValueAnalyzer class."""

    def test_compute_missing_proportions_returns_series(self, sample_dataframe):
        """Verify missing proportions returns a pandas Series."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Compute missing proportions
        result = analyzer.compute_missing_proportions(sample_dataframe)
        # Assert result is a pandas Series
        assert isinstance(result, pd.Series)

    def test_compute_missing_proportions_clean_data(self, sample_dataframe):
        """Verify zero proportions for data without nulls."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Compute missing proportions
        result = analyzer.compute_missing_proportions(sample_dataframe)
        # Assert all proportions are zero
        assert (result == 0.0).all()

    def test_compute_missing_proportions_with_nulls(self, sample_dataframe_with_nulls):
        """Verify correct proportions for data with nulls."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Compute missing proportions
        result = analyzer.compute_missing_proportions(sample_dataframe_with_nulls)
        # Assert column A has 20% missing (1 out of 5)
        assert result["A"] == pytest.approx(0.2, abs=0.01)
        # Assert column B has 40% missing (2 out of 5)
        assert result["B"] == pytest.approx(0.4, abs=0.01)
        # Assert column C has 0% missing
        assert result["C"] == 0.0

    def test_compute_missing_proportions_non_df_raises_type_error(self):
        """Verify TypeError for non-DataFrame input."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Assert TypeError for list input
        with pytest.raises(TypeError):
            analyzer.compute_missing_proportions([1, 2, 3])

    def test_compute_missing_proportions_empty_df_raises_value_error(self):
        """Verify ValueError for empty DataFrame."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Assert ValueError for empty DataFrame
        with pytest.raises(ValueError):
            analyzer.compute_missing_proportions(pd.DataFrame())

    def test_get_complete_columns(self, sample_dataframe_with_nulls):
        """Verify complete columns are correctly identified."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Get complete columns
        result = analyzer.get_complete_columns(sample_dataframe_with_nulls)
        # Assert column C is in complete columns
        assert "C" in result
        # Assert columns with nulls are not in complete columns
        assert "A" not in result
        assert "B" not in result

    def test_get_incomplete_columns(self, sample_dataframe_with_nulls):
        """Verify incomplete columns are correctly identified."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Get incomplete columns
        result = analyzer.get_incomplete_columns(sample_dataframe_with_nulls)
        # Assert columns with nulls are identified
        assert "A" in result
        assert "B" in result
        # Assert complete column is not listed
        assert "C" not in result

    def test_generate_summary_report_structure(self, sample_dataframe_with_nulls):
        """Verify summary report contains all expected keys."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Generate summary report
        report = analyzer.generate_summary_report(sample_dataframe_with_nulls)
        # Assert all expected keys are present
        assert "total_cells" in report
        assert "total_missing" in report
        assert "completeness_ratio" in report
        assert "column_details" in report

    def test_generate_summary_report_correct_totals(self, sample_dataframe_with_nulls):
        """Verify summary report has correct total counts."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Generate summary report
        report = analyzer.generate_summary_report(sample_dataframe_with_nulls)
        # Assert total cells is 15 (5 rows x 3 columns)
        assert report["total_cells"] == 15
        # Assert total missing is 3 (1 in A + 2 in B)
        assert report["total_missing"] == 3

    def test_generate_summary_report_completeness_ratio(self, sample_dataframe_with_nulls):
        """Verify completeness ratio is correctly calculated."""
        # Create analyzer instance
        analyzer = MissingValueAnalyzer()
        # Generate summary report
        report = analyzer.generate_summary_report(sample_dataframe_with_nulls)
        # Assert completeness ratio is 12/15 = 0.8
        assert report["completeness_ratio"] == pytest.approx(0.8, abs=0.01)
