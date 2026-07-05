# =============================================================================
# Tests for Classification Module
# =============================================================================

import numpy as np
import pytest
from sklearn.datasets import make_classification

from src.classification.logistic_classifier import LogisticClassifier
from src.classification.knn_classifier import KNNClassifier
from src.classification.decision_tree_classifier import DecisionTreeBuilder


class TestLogisticClassifier:
    """Tests for the LogisticClassifier class."""

    def setup_method(self):
        """Create test data."""
        self.X, self.y = make_classification(
            n_samples=200, n_features=4, n_classes=2,
            n_informative=3, n_redundant=1, random_state=42
        )
        self.X_train = self.X[:150]
        self.X_test = self.X[150:]
        self.y_train = self.y[:150]
        self.y_test = self.y[150:]

    def test_fit_and_predict(self):
        """Test fitting and prediction."""
        clf = LogisticClassifier()
        clf.fit(self.X_train, self.y_train)
        preds = clf.predict(self.X_test)
        assert len(preds) == 50
        assert set(preds).issubset({0, 1})

    def test_predict_proba(self):
        """Test probability prediction."""
        clf = LogisticClassifier()
        clf.fit(self.X_train, self.y_train)
        proba = clf.predict_proba(self.X_test)
        assert proba.shape == (50, 2)
        # Probabilities should sum to 1
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)

    def test_predict_with_threshold(self):
        """Test custom threshold prediction."""
        clf = LogisticClassifier()
        clf.fit(self.X_train, self.y_train)
        preds = clf.predict_with_threshold(self.X_test, threshold=0.7)
        assert set(preds).issubset({0, 1})

    def test_evaluate(self):
        """Test evaluation returns metrics."""
        clf = LogisticClassifier()
        clf.fit(self.X_train, self.y_train)
        results = clf.evaluate(self.X_test, self.y_test)
        assert "accuracy" in results
        assert 0 <= results["accuracy"] <= 1

    def test_predict_before_fit_raises(self):
        """Test prediction before fit raises error."""
        clf = LogisticClassifier()
        with pytest.raises(RuntimeError):
            clf.predict(self.X_test)


class TestKNNClassifier:
    """Tests for the KNNClassifier class."""

    def setup_method(self):
        """Create test data."""
        self.X, self.y = make_classification(
            n_samples=100, n_features=3, n_classes=2,
            n_informative=2, n_redundant=1, random_state=42
        )

    def test_fit_and_predict(self):
        """Test KNN fit and predict."""
        knn = KNNClassifier(n_neighbors=5)
        knn.fit(self.X[:80], self.y[:80])
        preds = knn.predict(self.X[80:])
        assert len(preds) == 20

    def test_evaluate(self):
        """Test KNN evaluation."""
        knn = KNNClassifier(n_neighbors=3)
        knn.fit(self.X[:80], self.y[:80])
        accuracy = knn.evaluate(self.X[80:], self.y[80:])
        assert 0 <= accuracy <= 1

    def test_find_optimal_k(self):
        """Test optimal k search."""
        knn = KNNClassifier()
        result = knn.find_optimal_k(self.X, self.y, k_range=[1, 3, 5, 7], cv=3)
        assert "best_k" in result
        assert result["best_k"] in [1, 3, 5, 7]
        assert len(result["k_scores"]) == 4

    def test_predict_before_fit_raises(self):
        """Test predict before fit raises error."""
        knn = KNNClassifier()
        with pytest.raises(RuntimeError):
            knn.predict(self.X)


class TestDecisionTreeBuilder:
    """Tests for the DecisionTreeBuilder class."""

    def setup_method(self):
        """Create test data."""
        self.X, self.y = make_classification(
            n_samples=150, n_features=4, n_classes=3,
            n_informative=3, n_redundant=1,
            n_clusters_per_class=1, random_state=42
        )

    def test_fit_and_predict(self):
        """Test tree fit and predict."""
        tree = DecisionTreeBuilder(max_depth=5)
        tree.fit(self.X[:120], self.y[:120])
        preds = tree.predict(self.X[120:])
        assert len(preds) == 30

    def test_get_feature_importances(self):
        """Test feature importance retrieval."""
        tree = DecisionTreeBuilder(max_depth=5)
        tree.fit(self.X, self.y, feature_names=["f1", "f2", "f3", "f4"])
        importances = tree.get_feature_importances()
        assert len(importances) == 4
        assert importances[0]["importance"] >= importances[-1]["importance"]

    def test_get_tree_stats(self):
        """Test tree statistics."""
        tree = DecisionTreeBuilder(max_depth=3)
        tree.fit(self.X, self.y)
        stats = tree.get_tree_stats()
        assert stats["depth"] <= 3
        assert stats["n_features"] == 4
        assert stats["n_classes"] == 3

    def test_find_optimal_depth(self):
        """Test optimal depth search."""
        tree = DecisionTreeBuilder()
        result = tree.find_optimal_depth(self.X, self.y, depth_range=[2, 3, 5], cv=3)
        assert "best_depth" in result
        assert result["best_depth"] in [2, 3, 5]
