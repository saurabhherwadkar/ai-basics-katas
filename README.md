# AI Basics Katas

A structured Python project for learning and practicing fundamental AI and data science concepts. This project covers pandas DataFrame operations, NumPy mathematical computations, feature engineering techniques, and scikit-learn preprocessing workflows.

## Key Learning Objectives

- Understand how to construct and manipulate pandas DataFrames for tabular data analysis
- Apply NumPy array operations and mathematical functions for efficient numerical computation
- Implement feature engineering techniques including log transforms, scaling, and aggregations
- Use scikit-learn preprocessing pipelines for real-world data preparation workflows
- Practice data validation strategies to detect missing values and schema inconsistencies
- Encode categorical variables using one-hot encoding for machine learning compatibility
- Extract meaningful features from datetime columns such as year, month, and day of week
- Configure Python projects with YAML-based settings for reproducible experiment management
- Write unit tests with pytest to verify data transformations and ensure code correctness
- Structure a modular Python codebase following separation of concerns for maintainability

## Project Structure

```
ai-basics-katas/
|-- config/
|   |-- settings.yaml          # Application configuration (logging, paths, parameters)
|-- data/
|   |-- supermarket_sales.csv  # Sample dataset for feature engineering exercises
|-- src/
|   |-- __init__.py            # Source package initializer
|   |-- config_loader.py       # YAML configuration loading and validation
|   |-- logger_setup.py        # Logging setup with configurable levels
|   |-- pandas_basics/         # Module 1: Pandas fundamentals
|   |   |-- __init__.py
|   |   |-- country_data_provider.py  # Country data source
|   |   |-- dataframe_builder.py      # DataFrame construction
|   |   |-- data_exporter.py          # CSV/Excel export
|   |   |-- main.py                   # Module entry point
|   |-- numpy_basics/          # Module 2: NumPy fundamentals
|   |   |-- __init__.py
|   |   |-- random_generator.py       # Random number generation
|   |   |-- math_operations.py        # LCM, GCD computations
|   |   |-- main.py                   # Module entry point
|   |-- feature_engineering/   # Module 3: Data validation
|   |   |-- __init__.py
|   |   |-- data_validator.py         # DataFrame validation
|   |   |-- missing_value_analyzer.py # Missing value analysis
|   |   |-- main.py                   # Module entry point
|   |-- sklearn_features/      # Module 4: Sklearn feature engineering
|       |-- __init__.py
|       |-- data_loader.py            # CSV data loading
|       |-- numeric_aggregator.py     # Group aggregations
|       |-- feature_transformer.py    # Log/square transforms
|       |-- feature_scaler.py         # MinMax scaling
|       |-- categorical_encoder.py    # One-hot encoding
|       |-- datetime_decomposer.py    # Date component extraction
|       |-- visualization_helper.py   # Histogram plotting
|       |-- main.py                   # Module entry point
|-- tests/
|   |-- __init__.py
|   |-- conftest.py            # Shared test fixtures
|   |-- test_config_loader.py  # Config loader tests
|   |-- test_pandas_basics.py  # Pandas module tests
|   |-- test_numpy_basics.py   # NumPy module tests
|   |-- test_feature_engineering.py   # Feature engineering tests
|   |-- test_sklearn_features.py      # Sklearn module tests
|-- output/                    # Generated output files (git-ignored)
|-- .gitignore                 # Git ignore patterns
|-- Pipfile                    # Pipenv dependency specification
|-- Pipfile.lock               # Locked dependency versions
|-- setup.py                   # Package installation configuration
|-- pytest.ini                 # Pytest configuration
|-- README.md                  # This file
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | >= 2.2.0 | DataFrame operations and data manipulation |
| numpy | >= 1.26.0 | Numerical computations and array operations |
| openpyxl | >= 3.1.0 | Excel file read/write support |
| matplotlib | >= 3.8.0 | Data visualization and plotting |
| seaborn | >= 0.13.0 | Statistical visualization |
| scikit-learn | >= 1.4.0 | Machine learning preprocessing |
| pyyaml | >= 6.0.0 | YAML configuration file parsing |
| pytest | >= 8.0.0 | Unit testing framework (dev) |
| pytest-cov | >= 4.1.0 | Test coverage reporting (dev) |
| flake8 | >= 7.0.0 | Code linting and style checking (dev) |

**Required Python Version:** 3.11+

## Deployment / Setup Instructions

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ai-basics-katas
```

### 2. Install Python 3.11+

Ensure Python 3.11 or higher is installed on your system:

```bash
python --version
```

### 3. Install Pipenv (if not installed)

```bash
pip install pipenv
```

### 4. Install Dependencies

```bash
# Install all dependencies (production + development)
pipenv install --dev

# Or using pip with setup.py
pip install -e ".[dev]"
```

### 5. Verify Installation

```bash
# Activate the virtual environment
pipenv shell

# Run tests to verify everything works
pytest
```

### 6. Configure Settings

Edit `config/settings.yaml` to adjust:
- **Logging level**: Set to DEBUG, INFO, WARNING, ERROR, or CRITICAL
- **Data paths**: Change input/output directory locations
- **Feature engineering parameters**: Adjust thresholds and column names
- **Visualization options**: Toggle plot display, change styles

## Usage

### Running Individual Modules

```bash
# Run pandas basics (DataFrame creation and export)
python -m src.pandas_basics.main

# Run NumPy basics (random generation and LCM)
python -m src.numpy_basics.main

# Run feature engineering (data validation and missing value analysis)
python -m src.feature_engineering.main

# Run sklearn feature engineering (full preprocessing pipeline)
python -m src.sklearn_features.main
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test module
pytest tests/test_pandas_basics.py

# Run with verbose output
pytest -v
```

### Linting

```bash
# Check code style
flake8 src/ tests/
```

## Configuration

All configurable parameters are in `config/settings.yaml`. Key sections:

- **logging**: Control log level, format, file output, and rotation
- **data**: Set input/output directory paths and dataset filenames
- **feature_engineering**: Configure groupby columns, thresholds, aggregation targets
- **visualization**: Set figure dimensions, color palettes, plot styles

## Logging

The application uses Python's standard logging with configurable levels:

| Level | Use Case |
|-------|----------|
| DEBUG | Detailed diagnostic information |
| INFO | General operational messages |
| WARNING | Unexpected situations that don't prevent operation |
| ERROR | Failures that prevent a specific operation |
| CRITICAL | System-level failures |

Set the log level in `config/settings.yaml`:

```yaml
logging:
  level: "DEBUG"  # Change to desired level
```

Logs are written to both console and `output/application.log` with automatic rotation at 5 MB.
