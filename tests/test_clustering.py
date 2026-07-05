# =============================================================================
# Tests for Clustering Module
# =============================================================================

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from src.clustering.kmeans_clusterer import KMeansClusterer
from src.clustering.dbscan_clusterer import DBSCANClusterer
from src.clustering.cluster_evaluator import ClusterEvaluator


class TestKMeansClusterer:
    """Tests for the KMeansClusterer class."""

    def setup_method(self):
        """Create test data with 3 well-separated clusters."""
        self.X, self.y_true = make_blobs(
            n_samples=150, centers=3, cluster_std=0.5, random_state=42
        )

    def test_fit_predict(self):
        """Test fit_predict returns correct number of labels."""
        kmeans = KMeansClusterer(n_clusters=3)
        labels = kmeans.fit_predict(self.X)
        assert len(labels) == 150
        assert len(np.unique(labels)) == 3

    def test_get_centroids(self):
        """Test centroid retrieval."""
        kmeans = KMeansClusterer(n_clusters=3)
        kmeans.fit(self.X)
        centroids = kmeans.get_centroids()
        assert centroids.shape == (3, 2)

    def test_get_inertia(self):
        """Test inertia retrieval."""
        kmeans = KMeansClusterer(n_clusters=3)
        kmeans.fit(self.X)
        inertia = kmeans.get_inertia()
        assert inertia > 0

    def test_get_cluster_sizes(self):
        """Test cluster size computation."""
        kmeans = KMeansClusterer(n_clusters=3)
        kmeans.fit_predict(self.X)
        sizes = kmeans.get_cluster_sizes()
        assert sum(sizes.values()) == 150
        assert len(sizes) == 3

    def test_elbow_method(self):
        """Test elbow method returns decreasing inertia."""
        results = KMeansClusterer.elbow_method(self.X, k_range=[2, 3, 4, 5])
        assert len(results) == 4
        # Inertia should generally decrease as k increases
        assert results[0]["inertia"] > results[-1]["inertia"]

    def test_predict_before_fit_raises(self):
        """Test predict before fit raises error."""
        kmeans = KMeansClusterer(n_clusters=3)
        with pytest.raises(RuntimeError):
            kmeans.predict(self.X)


class TestDBSCANClusterer:
    """Tests for the DBSCANClusterer class."""

    def setup_method(self):
        """Create test data."""
        self.X, _ = make_blobs(
            n_samples=100, centers=3, cluster_std=0.3, random_state=42
        )

    def test_fit_predict(self):
        """Test DBSCAN fit_predict."""
        dbscan = DBSCANClusterer(eps=1.0, min_samples=5)
        labels = dbscan.fit_predict(self.X)
        assert len(labels) == 100

    def test_get_cluster_count(self):
        """Test cluster count retrieval."""
        dbscan = DBSCANClusterer(eps=1.0, min_samples=5)
        dbscan.fit_predict(self.X)
        n_clusters = dbscan.get_cluster_count()
        assert n_clusters >= 1

    def test_get_noise_ratio(self):
        """Test noise ratio is between 0 and 1."""
        dbscan = DBSCANClusterer(eps=1.0, min_samples=5)
        dbscan.fit_predict(self.X)
        ratio = dbscan.get_noise_ratio()
        assert 0 <= ratio <= 1

    def test_parameter_scan(self):
        """Test parameter scan."""
        results = DBSCANClusterer.parameter_scan(
            self.X,
            eps_values=[0.5, 1.0],
            min_samples_values=[3, 5]
        )
        assert len(results) == 4
        assert all("n_clusters" in r for r in results)

    def test_methods_before_fit_raise(self):
        """Test methods before fit raise errors."""
        dbscan = DBSCANClusterer()
        with pytest.raises(RuntimeError):
            dbscan.get_cluster_count()
        with pytest.raises(RuntimeError):
            dbscan.get_noise_ratio()


class TestClusterEvaluator:
    """Tests for the ClusterEvaluator class."""

    def setup_method(self):
        """Create test data with known clusters."""
        self.X, self.labels = make_blobs(
            n_samples=150, centers=3, cluster_std=0.5, random_state=42
        )

    def test_silhouette_score(self):
        """Test silhouette score computation."""
        evaluator = ClusterEvaluator()
        score = evaluator.compute_silhouette_score(self.X, self.labels)
        assert -1 <= score <= 1
        # Well-separated blobs should have high silhouette
        assert score > 0.5

    def test_silhouette_per_cluster(self):
        """Test per-cluster silhouette scores."""
        evaluator = ClusterEvaluator()
        per_cluster = evaluator.compute_silhouette_per_cluster(self.X, self.labels)
        assert len(per_cluster) == 3

    def test_calinski_harabasz(self):
        """Test Calinski-Harabasz index."""
        evaluator = ClusterEvaluator()
        score = evaluator.compute_calinski_harabasz(self.X, self.labels)
        assert score > 0

    def test_davies_bouldin(self):
        """Test Davies-Bouldin index."""
        evaluator = ClusterEvaluator()
        score = evaluator.compute_davies_bouldin(self.X, self.labels)
        assert score >= 0

    def test_full_evaluation(self):
        """Test full evaluation returns all metrics."""
        evaluator = ClusterEvaluator()
        results = evaluator.full_evaluation(self.X, self.labels)
        assert "n_clusters" in results
        assert "silhouette_score" in results
        assert "calinski_harabasz" in results
        assert "davies_bouldin" in results

    def test_silhouette_with_single_cluster_raises(self):
        """Test silhouette with single cluster raises error."""
        evaluator = ClusterEvaluator()
        labels = np.zeros(100, dtype=int)
        X = np.random.randn(100, 2)
        with pytest.raises(ValueError):
            evaluator.compute_silhouette_score(X, labels)
