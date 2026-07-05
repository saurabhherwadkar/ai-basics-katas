# =============================================================================
# DBSCAN Clusterer Module
# =============================================================================
# Single Responsibility: Density-based clustering with DBSCAN.
# Demonstrates density-based clustering that can find arbitrarily shaped clusters.
# =============================================================================

import numpy as np
from sklearn.cluster import DBSCAN

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class DBSCANClusterer:
    """
    Wraps scikit-learn DBSCAN for density-based clustering exercises.

    Provides methods for fitting, noise detection, and parameter tuning.
    """

    def __init__(self, eps=0.5, min_samples=5):
        """
        Initialize the DBSCAN clusterer.

        Parameters
        ----------
        eps : float
            Maximum distance between two samples in the same neighborhood.
        min_samples : int
            Minimum samples in a neighborhood to form a core point.
        """
        self.eps = eps
        self.min_samples = min_samples
        self.model = DBSCAN(eps=eps, min_samples=min_samples)
        self.labels = None
        self.is_fitted = False
        logger.info(
            "Initializing DBSCANClusterer (eps=%.2f, min_samples=%d)",
            eps, min_samples
        )

    def fit_predict(self, X):
        """
        Fit DBSCAN and return cluster labels.

        Noise points are labeled as -1.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.

        Returns
        -------
        numpy.ndarray
            Cluster labels (-1 indicates noise).
        """
        self.labels = self.model.fit_predict(X)
        self.is_fitted = True

        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_noise = (self.labels == -1).sum()

        logger.info(
            "DBSCAN found %d clusters and %d noise points",
            n_clusters, n_noise
        )
        return self.labels

    def get_cluster_count(self):
        """
        Get the number of clusters found (excluding noise).

        Returns
        -------
        int
            Number of distinct clusters.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get cluster count: model not fitted")
            raise RuntimeError("Model must be fitted first")

        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        return n_clusters

    def get_noise_points(self):
        """
        Get indices of samples classified as noise.

        Returns
        -------
        numpy.ndarray
            Indices of noise points.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get noise points: model not fitted")
            raise RuntimeError("Model must be fitted first")

        noise_indices = np.where(self.labels == -1)[0]
        logger.debug("Found %d noise points", len(noise_indices))
        return noise_indices

    def get_noise_ratio(self):
        """
        Get the fraction of points classified as noise.

        Returns
        -------
        float
            Ratio of noise points to total points.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get noise ratio: model not fitted")
            raise RuntimeError("Model must be fitted first")

        noise_count = (self.labels == -1).sum()
        total = len(self.labels)
        ratio = noise_count / total

        logger.info("Noise ratio: %.4f (%d/%d)", ratio, noise_count, total)
        return ratio

    def get_core_sample_indices(self):
        """
        Get indices of core samples identified by DBSCAN.

        Returns
        -------
        numpy.ndarray
            Indices of core samples.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get core samples: model not fitted")
            raise RuntimeError("Model must be fitted first")

        core_indices = self.model.core_sample_indices_
        logger.debug("Found %d core samples", len(core_indices))
        return core_indices

    @staticmethod
    def parameter_scan(X, eps_values=None, min_samples_values=None):
        """
        Scan combinations of eps and min_samples to compare results.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        eps_values : list of float, optional
            Epsilon values to try. Defaults to [0.1, 0.3, 0.5, 0.7, 1.0].
        min_samples_values : list of int, optional
            Min samples values to try. Defaults to [3, 5, 7, 10].

        Returns
        -------
        list of dict
            Results for each parameter combination.
        """
        if eps_values is None:
            eps_values = [0.1, 0.3, 0.5, 0.7, 1.0]
        if min_samples_values is None:
            min_samples_values = [3, 5, 7, 10]

        results = []
        for eps in eps_values:
            for min_samples in min_samples_values:
                dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                labels = dbscan.fit_predict(X)
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                noise_ratio = (labels == -1).sum() / len(labels)
                results.append({
                    "eps": eps,
                    "min_samples": min_samples,
                    "n_clusters": n_clusters,
                    "noise_ratio": noise_ratio
                })

        logger.info("Parameter scan: evaluated %d combinations", len(results))
        return results
