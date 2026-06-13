# =============================================================================
# Sklearn Feature Engineering Sub-Package Initializer
# =============================================================================
# This package demonstrates advanced feature engineering using scikit-learn
# including aggregation, transformation, scaling, encoding, and decomposition.
# =============================================================================

from src.sklearn_features.data_loader import DataLoader  # CSV data loading
from src.sklearn_features.numeric_aggregator import NumericAggregator  # Group aggregations
from src.sklearn_features.feature_transformer import FeatureTransformer  # Math transforms
from src.sklearn_features.feature_scaler import FeatureScaler  # MinMax scaling
from src.sklearn_features.categorical_encoder import CategoricalEncoder  # One-hot encoding
from src.sklearn_features.datetime_decomposer import DatetimeDecomposer  # Date extraction
from src.sklearn_features.visualization_helper import VisualizationHelper  # Plot generation
