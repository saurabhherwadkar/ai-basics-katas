# =============================================================================
# Tests for Model Evaluation Module
# =============================================================================

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

from src.model_evaluation.regression_metrics import RegressionMetrics
from src.model_evaluation.classification_metrics import ClassificationMetrics
from src.model_evaluation.cross_validator import CrossValidator


class TestRegressionMetrics:
    """Tests for the RegressionMetrics class."""

    def setup_method(self):
        """Create test data."""
        self.y_true = np.array([3.0, -0.5, 2.0, 7.0, 4.5])
        self.y_pred = np.array([2.5, 0.0, 2.1, 7.8, 4.2])

    def test_mean_squared_error(self):
        """Test MSE computation."""
        metrics = RegressionMetrics()
        mse = metrics.mean_squared_error(self.y_true, self.y_pred)
        assert mse > 0
        # Manual calculation
        expected = np.mean((self.y_true - self.y_pred) ** 2)
        assert abs(mse - expected) < 1e-10

    def test_root_mean_squared_error(self):
        """Test RMSE is sqrt of MSE."""
        metrics = RegressionMetrics()
        mse = metrics.mean_squared_error(self.y_true, self.y_pred)
        rmse = metrics.root_mean_squared_error(self.y_true, self.y_pred)
        assert abs(rmse - np.sqrt(mse)) < 1e-10

    def test_mean_absolute_error(self):
        """Test MAE computation."""
        metrics = RegressionMetrics()
        mae = metrics.mean_absolute_error(self.y_true, self.y_pred)
        expected = np.mean(np.abs(self.y_true - self.y_pred))
        assert abs(mae - expected) < 1e-10

    def test_r_squared_perfect(self):
        """Test R-squared is 1.0 for perfect predictions."""
        metrics = RegressionMetrics()
        r2 = metrics.r_squared(self.y_true, self.y_true)
        assert abs(r2 - 1.0) < 1e-10

    def test_r_squared_reasonable(self):
        """Test R-squared is between 0 and 1 for good predictions."""
        metrics = RegressionMetrics()
        r2 = metrics.r_squared(self.y_true, self.y_pred)
        assert 0 < r2 < 1

    def test_adjusted_r_squared(self):
        """Test adjusted R-squared penalizes features."""
        metrics = RegressionMetrics()
        y_true = np.random.randn(50)
        y_pred = y_true + 0.1 * np.random.randn(50)
        r2 = metrics.r_squared(y_true, y_pred)
        adj_r2 = metrics.adjusted_r_squared(y_true, y_pred, n_features=5)
        # Adjusted R2 should be less than R2 when features > 0
        assert adj_r2 <= r2

    def test_mape(self):
        """Test MAPE computation."""
        metrics = RegressionMetrics()
        mape = metrics.mean_absolute_percentage_error(self.y_true, self.y_pred)
        assert mape > 0

    def test_mape_with_zeros_raises(self):
        """Test MAPE raises error when y_true contains zeros."""
        metrics = RegressionMetrics()
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0.1, 1.1, 2.1])
        with pytest.raises(ValueError):
            metrics.mean_absolute_percentage_error(y_true, y_pred)

    def test_full_report(self):
        """Test full report contains all metrics."""
        metrics = RegressionMetrics()
        report = metrics.full_report(self.y_true, self.y_pred, n_features=2)
        assert "mse" in report
        assert "rmse" in report
        assert "mae" in report
        assert "r_squared" in report
        assert "adjusted_r_squared" in report


class TestClassificationMetrics:
    """Tests for the ClassificationMetrics class."""

    def setup_method(self):
        """Create test data."""
        self.y_true = np.array([0, 0, 1, 1, 1, 0, 1, 0])
        self.y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 0])

    def test_accuracy(self):
        """Test accuracy computation."""
        metrics = ClassificationMetrics()
        acc = metrics.accuracy(self.y_true, self.y_pred)
        assert acc == 6 / 8  # 6 correct out of 8

    def test_confusion_matrix(self):
        """Test confusion matrix computation."""
        metrics = ClassificationMetrics()
        result = metrics.confusion_matrix(self.y_true, self.y_pred)
        assert result["matrix"].shape == (2, 2)
        assert result["matrix"].sum() == len(self.y_true)

    def test_precision(self):
        """Test precision computation."""
        metrics = ClassificationMetrics()
        prec = metrics.precision(self.y_true, self.y_pred, average="binary", pos_label=1)
        # TP=3, FP=1, precision = 3/4 = 0.75
        assert abs(prec - 0.75) < 1e-10

    def test_recall(self):
        """Test recall computation."""
        metrics = ClassificationMetrics()
        rec = metrics.recall(self.y_true, self.y_pred, average="binary", pos_label=1)
        # TP=3, FN=1, recall = 3/4 = 0.75
        assert abs(rec - 0.75) < 1e-10

    def test_f1_score(self):
        """Test F1 score computation."""
        metrics = ClassificationMetrics()
        f1 = metrics.f1_score(self.y_true, self.y_pred, average="binary", pos_label=1)
        # precision=0.75, recall=0.75, F1 = 0.75
        assert abs(f1 - 0.75) < 1e-10

    def test_specificity(self):
        """Test specificity computation."""
        metrics = ClassificationMetrics()
        spec = metrics.specificity(self.y_true, self.y_pred, pos_label=1)
        # TN=3, FP=1, specificity = 3/4 = 0.75
        assert abs(spec - 0.75) < 1e-10

    def test_full_report(self):
        """Test full report contains all metrics."""
        metrics = ClassificationMetrics()
        report = metrics.full_report(self.y_true, self.y_pred, average="macro")
        assert "accuracy" in report
        assert "precision" in report
        assert "recall" in report
        assert "f1_score" in report
        assert "confusion_matrix" in report


class TestCrossValidator:
    """Tests for the CrossValidator class."""

    def setup_method(self):
        """Create test data."""
        self.X, self.y = make_classification(
            n_samples=100, n_features=4, n_informative=3,
            n_redundant=1, random_state=42
        )
        self.estimator = LogisticRegression(max_iter=200, random_state=42)

    def test_kfold_validate(self):
        """Test k-fold cross-validation."""
        cv = CrossValidator()
        result = cv.kfold_validate(self.estimator, self.X, self.y, n_splits=5)
        assert result["method"] == "kfold"
        assert len(result["scores"]) == 5
        assert 0 <= result["mean"] <= 1

    def test_stratified_kfold_validate(self):
        """Test stratified k-fold cross-validation."""
        cv = CrossValidator()
        result = cv.stratified_kfold_validate(self.estimator, self.X, self.y, n_splits=5)
        assert result["method"] == "stratified_kfold"
        assert len(result["scores"]) == 5

    def test_compute_learning_curve(self):
        """Test learning curve computation."""
        cv = CrossValidator()
        result = cv.compute_learning_curve(self.estimator, self.X, self.y, n_splits=3)
        assert "diagnosis" in result
        assert result["diagnosis"] in ["high_bias", "high_variance", "good_fit"]
        assert len(result["train_sizes"]) == 5

    def test_compare_models(self):
        """Test model comparison."""
        from sklearn.tree import DecisionTreeClassifier
        cv = CrossValidator()
        estimators = {
            "LR": LogisticRegression(max_iter=200, random_state=42),
            "DT": DecisionTreeClassifier(max_depth=3, random_state=42)
        }
        results = cv.compare_models(estimators, self.X, self.y, n_splits=3)
        assert len(results) == 2
        # Results should be sorted by mean_score descending
        assert results[0]["mean_score"] >= results[1]["mean_score"]
