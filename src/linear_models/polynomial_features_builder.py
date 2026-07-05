# =============================================================================
# Polynomial Features Builder Module
# =============================================================================
# Single Responsibility: Generate polynomial and interaction features.
# Demonstrates feature expansion for capturing non-linear relationships.
# =============================================================================

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class PolynomialFeaturesBuilder:
    """
    Generates polynomial features from input data using scikit-learn.

    Provides methods to create polynomial expansions, inspect feature
    names, and understand the dimensionality increase.
    """

    def __init__(self, degree=2, include_bias=False, interaction_only=False):
        """
        Initialize the polynomial features builder.

        Parameters
        ----------
        degree : int
            Maximum degree of polynomial features.
        include_bias : bool
            Whether to include a bias (all ones) column.
        interaction_only : bool
            If True, only produce interaction features (no powers).
        """
        self.degree = degree
        self.include_bias = include_bias
        self.interaction_only = interaction_only
        self.transformer = PolynomialFeatures(
            degree=degree,
            include_bias=include_bias,
            interaction_only=interaction_only
        )
        self.is_fitted = False
        logger.info(
            "Initializing PolynomialFeaturesBuilder (degree=%d, bias=%s, interaction_only=%s)",
            degree, include_bias, interaction_only
        )

    def fit(self, X):
        """
        Fit the polynomial transformer to learn feature structure.

        Parameters
        ----------
        X : numpy.ndarray
            Input feature matrix.

        Returns
        -------
        PolynomialFeaturesBuilder
            Self reference for method chaining.
        """
        self.transformer.fit(X)
        self.is_fitted = True
        logger.info(
            "Polynomial features fitted: input=%d features, output=%d features",
            X.shape[1], self.transformer.n_output_features_
        )
        return self

    def transform(self, X):
        """
        Transform input features into polynomial feature space.

        Parameters
        ----------
        X : numpy.ndarray
            Input feature matrix to transform.

        Returns
        -------
        numpy.ndarray
            Expanded feature matrix with polynomial terms.

        Raises
        ------
        RuntimeError
            If transformer has not been fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot transform: polynomial features not fitted")
            raise RuntimeError("Must call fit() before transform()")

        X_poly = self.transformer.transform(X)
        logger.debug(
            "Transformed: (%d, %d) -> (%d, %d)",
            X.shape[0], X.shape[1], X_poly.shape[0], X_poly.shape[1]
        )
        return X_poly

    def fit_transform(self, X):
        """
        Fit and transform in a single step.

        Parameters
        ----------
        X : numpy.ndarray
            Input feature matrix.

        Returns
        -------
        numpy.ndarray
            Expanded polynomial feature matrix.
        """
        self.fit(X)
        return self.transform(X)

    def get_feature_names(self, input_features=None):
        """
        Get descriptive names for all generated polynomial features.

        Parameters
        ----------
        input_features : list of str, optional
            Names for input features. Uses x0, x1, ... if None.

        Returns
        -------
        list of str
            Names for each output feature.

        Raises
        ------
        RuntimeError
            If transformer has not been fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get feature names: not fitted")
            raise RuntimeError("Must call fit() before get_feature_names()")

        names = self.transformer.get_feature_names_out(input_features)
        logger.debug("Generated %d feature names", len(names))
        return list(names)

    def get_expansion_ratio(self, n_input_features):
        """
        Calculate how much the feature space expands.

        Parameters
        ----------
        n_input_features : int
            Number of original input features.

        Returns
        -------
        dict
            Dictionary with input_features, output_features, and expansion_ratio.
        """
        # Create dummy data to compute output size
        dummy = np.zeros((1, n_input_features))
        temp_transformer = PolynomialFeatures(
            degree=self.degree,
            include_bias=self.include_bias,
            interaction_only=self.interaction_only
        )
        temp_transformer.fit(dummy)
        n_output = temp_transformer.n_output_features_

        result = {
            "input_features": n_input_features,
            "output_features": n_output,
            "expansion_ratio": n_output / n_input_features
        }

        logger.info(
            "Expansion: %d -> %d features (%.1fx)",
            n_input_features, n_output, result["expansion_ratio"]
        )
        return result
