# =============================================================================
# Test Configuration and Shared Fixtures
# =============================================================================
# Provides pytest fixtures and configuration used across all test modules.
# Centralizes test data creation and settings loading.
# =============================================================================

import os  # Operating system path utilities
import pytest  # Pytest testing framework
import pandas as pd  # Pandas for test DataFrame creation
import numpy as np  # NumPy for test array creation

from src.config_loader import load_settings, PROJECT_ROOT  # Config utilities


@pytest.fixture
def sample_settings():
    """
    Provide a loaded settings dictionary for test use.

    Returns
    -------
    dict
        Settings dictionary loaded from config/settings.yaml.
    """
    # Load and return the application settings
    return load_settings()


@pytest.fixture
def sample_country_data():
    """
    Provide a small sample of country data for testing.

    Returns
    -------
    dict
        Dictionary with 3 country entries for fast test execution.
    """
    # Return a minimal country data dictionary
    return {
        'USA': {
            'COUNTRY': 'US',
            'POP': 329.74,
            'AREA': 9_833.52,
            'GDP': 19_485.39,
            'CONT': 'N.America',
            'IND_DAY': '1776-07-04'
        },
        'CHN': {
            'COUNTRY': 'China',
            'POP': 1_398.72,
            'AREA': 9_596.96,
            'GDP': 12_234.78,
            'CONT': 'Asia'
        },
        'GBR': {
            'COUNTRY': 'UK',
            'POP': 66.44,
            'AREA': 242.50,
            'GDP': 2_631.23,
            'CONT': 'Europe'
        }
    }


@pytest.fixture
def sample_dataframe():
    """
    Provide a sample pandas DataFrame for testing operations.

    Returns
    -------
    pandas.DataFrame
        DataFrame with numeric and categorical columns.
    """
    # Create a sample DataFrame mimicking supermarket sales structure
    return pd.DataFrame({
        'Branch': ['A', 'A', 'B', 'B', 'C'],
        'Unit price': [74.69, 15.28, 46.33, 58.22, 30.50],
        'Quantity': [7, 5, 7, 8, 3],
        'Tax 5%': [26.14, 3.82, 16.22, 23.29, 4.58],
        'Total': [548.97, 80.22, 340.53, 489.05, 96.08],
        'cogs': [522.83, 76.40, 324.31, 465.76, 91.50],
        'gross income': [26.14, 3.82, 16.22, 23.29, 4.58],
        'Rating': [9.1, 9.6, 7.4, 8.4, 6.2],
        'Gender': ['Female', 'Female', 'Male', 'Male', 'Female'],
        'Payment': ['Ewallet', 'Cash', 'Credit card', 'Ewallet', 'Cash'],
        'Product line': ['Health', 'Electronics', 'Home', 'Health', 'Food'],
        'Date': ['1/5/2019', '3/8/2019', '3/3/2019', '1/27/2019', '2/14/2019']
    })


@pytest.fixture
def sample_dataframe_with_nulls():
    """
    Provide a DataFrame with missing values for validation testing.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing deliberate null values.
    """
    # Create a DataFrame with intentional missing values
    return pd.DataFrame({
        'A': [1.0, 2.0, None, 4.0, 5.0],
        'B': [None, 2.0, 3.0, None, 5.0],
        'C': [1.0, 2.0, 3.0, 4.0, 5.0]
    })


@pytest.fixture
def output_directory(tmp_path):
    """
    Provide a temporary output directory for file export tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest built-in temporary directory fixture.

    Returns
    -------
    str
        Path to the temporary output directory.
    """
    # Create and return a temporary output directory path
    output_dir = str(tmp_path / "test_output")
    os.makedirs(output_dir, exist_ok=True)
    return output_dir
