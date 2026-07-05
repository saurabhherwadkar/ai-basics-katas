# =============================================================================
# K-Means Clusterer Module
# =============================================================================
# Single Responsibility: Perform K-Means clustering and analysis.
# Demonstrates centroid-based partitioning and the elbow method.
# =============================================================================

import numpy as np
from sklearn.cluster import KMeans

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class KMeansClusterer:
    """
    Wraps scikit-learn KMeans for clustering exercises.

    Provides methods for fitting clusters, predicting assignments,
    computing inertia, and finding optimal k via the elbow method.
    """

    def __init__(self, n_clusters=3, random_state=42, max_iter=300):
        """
        Initialize the K-Means clusterer.

        Parameters
        ----------
        n_clusters : int
            Number of clusters to form.
        random_state : int
            Seed for centroid initialization.
        max_iter : int
            Maximum iterations for convergence.
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            max_iter=max_iter,
            n_init=10
        )
        self.is_fitted = False
        logger.info("Initializing KMeansClusterer (k=%d)", n_clusters)

    def fit(self, X):
        """
        Fit K-Means model to find cluster centroids.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix with shape (n_samples, n_features).

        Returns
        -------
        KMeansClusterer
            Self reference for method chaining.
        """
        self.model.fit(X)
        self.is_fitted = True
        logger.info(
            "K-Means fitted: %d clusters, inertia=%.2f, iterations=%d",
            self.n_clusters, self.model.inertia_, self.model.n_iter_
        )
        return self

    def predict(self, X):
        """
        Assign cluster labels to new data points.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix to cluster.

        Returns
        -------
        numpy.ndarray
            Cluster labels for each sample.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot predict: K-Means not fitted")
            raise RuntimeError("Model must be fitted before prediction")

        labels = self.model.predict(X)
        logger.debug("Assigned %d samples to %d clusters", len(labels), self.n_clusters)
        return labels

    def fit_predict(self, X):
        """
        Fit the model and return cluster assignments.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.

        Returns
        -------
        numpy.ndarray
            Cluster labels.
        """
        self.fit(X)
        return self.model.labels_

    def get_centroids(self):
        """
        Get the cluster centroid coordinates.

        Returns
        -------
        numpy.ndarray
            Centroid positions with shape (n_clusters, n_features).

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get centroids: model not fitted")
            raise RuntimeError("Model must be fitted first")

        centroids = self.model.cluster_centers_
        logger.debug("Retrieved %d centroids", len(centroids))
        return centroids

    def get_inertia(self):
        """
        Get the within-cluster sum of squared distances (inertia).

        Returns
        -------
        float
            Inertia value (lower is better for a given k).

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get inertia: model not fitted")
            raise RuntimeError("Model must be fitted first")

        return self.model.inertia_

    def get_cluster_sizes(self):
        """
        Get the number of samples in each cluster.

        Returns
        -------
        dict
            Mapping of cluster_id to sample count.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get cluster sizes: model not fitted")
            raise RuntimeError("Model must be fitted first")

        labels = self.model.labels_
        unique, counts = np.unique(labels, return_counts=True)
        sizes = {int(label): int(count) for label, count in zip(unique, counts)}

        logger.info("Cluster sizes: %s", sizes)
        return sizes

    @staticmethod
    def elbow_method(X, k_range=None, random_state=42):
        """
        Compute inertia for different k values (elbow method).

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        k_range : list of int, optional
            Values of k to evaluate. Defaults to [2, 3, 4, 5, 6, 7, 8, 9, 10].
        random_state : int
            Seed for reproducibility.

        Returns
        -------
        list of dict
            Results with 'k' and 'inertia' for each value.
        """
        if k_range is None:
            k_range = list(range(2, 11))

        results = []
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
            kmeans.fit(X)
            results.append({
                "k": k,
                "inertia": kmeans.inertia_
            })
            logger.debug("k=%d: inertia=%.2f", k, kmeans.inertia_)

        logger.info("Elbow method evaluated k=%d to k=%d", k_range[0], k_range[-1])
        return results
