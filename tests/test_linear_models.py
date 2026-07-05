# =============================================================================
# Tests for Linear Models Module
# =============================================================================

import numpy as np
import pytest

from src.linear_models.linear_regressor import LinearRegressor
from src.linear_models.ridge_regressor import RidgeRegressor
from src.linear_models.polynomial_features_builder import PolynomialFeaturesBuilder


class TestLinearRegressor:
    """Tests for the LinearRegressor class."""

    def setup_method(self):
        """Create test data before each test."""
        np.random.seed(42)
        self.X = np.random.randn(100, 3)
        self.y = self.X @ np.array([2.0, -1.0, 0.5]) + 3.0

    def test_split_data(self):
        """Test train/test split creates correct sizes."""
        regressor = LinearRegressor(test_size=0.2)
        X_train, X_test, y_train, y_test = regressor.split_data(self.X, self.y)
        assert len(X_train) == 80
        assert len(X_test) == 20

    def test_fit_and_predict(self):
        """Test model fitting and prediction."""
        regressor = LinearRegressor(test_size=0.2)
        regressor.split_data(self.X, self.y)
        regressor.fit()
        predictions = regressor.predict()
        assert len(predictions) == 20

    def test_get_coefficients(self):
        """Test coefficient retrieval after fitting."""
        regressor = LinearRegressor(test_size=0.2)
        regressor.split_data(self.X, self.y)
        regressor.fit()
        coefs = regressor.get_coefficients()
        assert "coefficients" in coefs
        assert "intercept" in coefs
        assert len(coefs["coefficients"]) == 3

    def test_compute_residuals(self):
        """Test residual computation."""
        regressor = LinearRegressor(test_size=0.2)
        regressor.split_data(self.X, self.y)
        regressor.fit()
        residuals = regressor.compute_residuals()
        assert len(residuals) == 20
        # For noiseless data, residuals should be near zero
        assert np.abs(np.mean(residuals)) < 1e-10

    def test_predict_before_fit_raises(self):
        """Test that predicting before fit raises RuntimeError."""
        regressor = LinearRegressor()
        with pytest.raises(RuntimeError):
            regressor.predict(self.X)

    def test_fit_without_data_raises(self):
        """Test that fitting without data raises ValueError."""
        regressor = LinearRegressor()
        with pytest.raises(ValueError):
            regressor.fit()


class TestRidgeRegressor:
    """Tests for the RidgeRegressor class."""

    def setup_method(self):
        """Create test data."""
        np.random.seed(42)
        self.X = np.random.randn(100, 3)
        self.y = self.X @ np.array([2.0, -1.0, 0.5]) + 3.0 + 0.1 * np.random.randn(100)

    def test_fit_and_predict(self):
        """Test Ridge fitting and prediction."""
        ridge = RidgeRegressor(alpha=1.0)
        ridge.fit(self.X, self.y)
        predictions = ridge.predict(self.X)
        assert len(predictions) == 100

    def test_cross_validate(self):
        """Test cross-validation returns valid scores."""
        ridge = RidgeRegressor(alpha=1.0)
        result = ridge.cross_validate(self.X, self.y, cv=5)
        assert "mean" in result
        assert "std" in result
        assert len(result["scores"]) == 5
        assert result["mean"] > 0.9  # Should be high for well-specified model

    def test_compare_alphas(self):
        """Test alpha comparison."""
        alphas = [0.01, 0.1, 1.0, 10.0]
        results = RidgeRegressor.compare_alphas(self.X, self.y, alphas, cv=3)
        assert len(results) == 4
        assert all("alpha" in r for r in results)
        assert all("mean_score" in r for r in results)

    def test_predict_before_fit_raises(self):
        """Test prediction before fitting raises error."""
        ridge = RidgeRegressor()
        with pytest.raises(RuntimeError):
            ridge.predict(self.X)


class TestPolynomialFeaturesBuilder:
    """Tests for the PolynomialFeaturesBuilder class."""

    def setup_method(self):
        """Create test data."""
        self.X = np.array([[1, 2], [3, 4], [5, 6]])

    def test_fit_transform(self):
        """Test polynomial feature generation."""
        builder = PolynomialFeaturesBuilder(degree=2, include_bias=False)
        X_poly = builder.fit_transform(self.X)
        # 2 features, degree 2, no bias: x1, x2, x1^2, x1*x2, x2^2 = 5
        assert X_poly.shape == (3, 5)

    def test_get_feature_names(self):
        """Test feature name generation."""
        builder = PolynomialFeaturesBuilder(degree=2, include_bias=False)
        builder.fit(self.X)
        names = builder.get_feature_names(["a", "b"])
        assert len(names) == 5
        assert "a" in names
        assert "b" in names

    def test_get_expansion_ratio(self):
        """Test expansion ratio calculation."""
        builder = PolynomialFeaturesBuilder(degree=3, include_bias=False)
        result = builder.get_expansion_ratio(3)
        assert result["input_features"] == 3
        assert result["output_features"] > 3
        assert result["expansion_ratio"] > 1.0

    def test_transform_before_fit_raises(self):
        """Test transform before fit raises error."""
        builder = PolynomialFeaturesBuilder(degree=2)
        with pytest.raises(RuntimeError):
            builder.transform(self.X)

    def test_interaction_only(self):
        """Test interaction-only mode."""
        builder = PolynomialFeaturesBuilder(degree=2, interaction_only=True, include_bias=False)
        X_poly = builder.fit_transform(self.X)
        # 2 features, interaction only: x1, x2, x1*x2 = 3
        assert X_poly.shape == (3, 3)
