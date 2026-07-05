# =============================================================================
# Linear Models Main Entry Point
# =============================================================================
# Demonstrates linear regression, Ridge regularization, and polynomial
# feature expansion using synthetic data.
# =============================================================================

import numpy as np

from src.logger_setup import setup_logger
from src.linear_models.linear_regressor import LinearRegressor
from src.linear_models.ridge_regressor import RidgeRegressor
from src.linear_models.polynomial_features_builder import PolynomialFeaturesBuilder

# Initialize module-level logger
logger = setup_logger(__name__)


def generate_synthetic_data(n_samples=200, n_features=3, noise=0.5):
    """
    Generate synthetic regression data for demonstration.

    Parameters
    ----------
    n_samples : int
        Number of data samples to generate.
    n_features : int
        Number of input features.
    noise : float
        Standard deviation of Gaussian noise added to target.

    Returns
    -------
    tuple
        (X, y) feature matrix and target vector.
    """
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    # True coefficients
    true_coefs = np.array([3.5, -2.0, 1.5])[:n_features]
    y = X @ true_coefs + 7.0 + noise * np.random.randn(n_samples)

    logger.info("Generated synthetic data: %d samples, %d features", n_samples, n_features)
    return X, y


def run_linear_regression_demo():
    """Demonstrate basic linear regression workflow."""
    logger.info("=" * 60)
    logger.info("LINEAR REGRESSION DEMO")
    logger.info("=" * 60)

    # Generate data
    X, y = generate_synthetic_data()

    # Create and train model
    regressor = LinearRegressor(test_size=0.25, random_state=42)
    regressor.split_data(X, y)
    regressor.fit()

    # Get predictions and coefficients
    predictions = regressor.predict()
    coefficients = regressor.get_coefficients()
    residuals = regressor.compute_residuals()

    logger.info("Coefficients: %s", coefficients["coefficients"])
    logger.info("Intercept: %.4f", coefficients["intercept"])
    logger.info("Mean residual: %.4f", np.mean(residuals))
    logger.info("Residual std: %.4f", np.std(residuals))

    return predictions, coefficients


def run_ridge_regression_demo():
    """Demonstrate Ridge regression with alpha comparison."""
    logger.info("=" * 60)
    logger.info("RIDGE REGRESSION DEMO")
    logger.info("=" * 60)

    # Generate data
    X, y = generate_synthetic_data(n_samples=300, n_features=3, noise=1.0)

    # Compare different regularization strengths
    alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    results = RidgeRegressor.compare_alphas(X, y, alphas, cv=5)

    for result in results:
        logger.info(
            "Alpha=%.3f: R2=%.4f (+/- %.4f)",
            result["alpha"], result["mean_score"], result["std_score"]
        )

    return results


def run_polynomial_features_demo():
    """Demonstrate polynomial feature expansion."""
    logger.info("=" * 60)
    logger.info("POLYNOMIAL FEATURES DEMO")
    logger.info("=" * 60)

    # Generate simple 2D data
    X, y = generate_synthetic_data(n_samples=100, n_features=2, noise=0.3)

    # Build polynomial features
    poly_builder = PolynomialFeaturesBuilder(degree=3, include_bias=False)
    X_poly = poly_builder.fit_transform(X)

    # Inspect the expansion
    feature_names = poly_builder.get_feature_names(["x1", "x2"])
    expansion = poly_builder.get_expansion_ratio(2)

    logger.info("Original shape: %s", str(X.shape))
    logger.info("Polynomial shape: %s", str(X_poly.shape))
    logger.info("Feature names: %s", feature_names)
    logger.info("Expansion ratio: %.1fx", expansion["expansion_ratio"])

    return X_poly, feature_names


def main():
    """Run all linear models demonstrations."""
    logger.info("Starting Linear Models module")

    run_linear_regression_demo()
    run_ridge_regression_demo()
    run_polynomial_features_demo()

    logger.info("Linear Models module complete")


if __name__ == "__main__":
    main()
