# =============================================================================
# Cluster Evaluator Module
# =============================================================================
# Single Responsibility: Evaluate clustering quality using internal metrics.
# Demonstrates silhouette score, Calinski-Harabasz, and Davies-Bouldin indices.
# =============================================================================

import numpy as np
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    calinski_harabasz_score,
    davies_bouldin_score
)

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class ClusterEvaluator:
    """
    Evaluates clustering results using multiple internal metrics.

    Provides methods to compute silhouette scores, Calinski-Harabasz index,
    and Davies-Bouldin index for comparing clustering solutions.
    """

    def __init__(self):
        """Initialize the cluster evaluator."""
        logger.info("Initializing ClusterEvaluator")

    def compute_silhouette_score(self, X, labels):
        """
        Compute the mean silhouette score for a clustering.

        The silhouette score ranges from -1 to 1, where higher is better.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        labels : numpy.ndarray
            Cluster labels for each sample.

        Returns
        -------
        float
            Mean silhouette score.

        Raises
        ------
        ValueError
            If fewer than 2 clusters are present.
        """
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters < 2:
            logger.error("Silhouette score requires at least 2 clusters")
            raise ValueError("Need at least 2 clusters for silhouette score")

        # Filter out noise points (label == -1) for silhouette computation
        mask = labels != -1
        if mask.sum() < 2:
            logger.error("Not enough non-noise points for silhouette")
            raise ValueError("Not enough non-noise points")

        score = silhouette_score(X[mask], labels[mask])
        logger.info("Silhouette score: %.4f", score)
        return score

    def compute_silhouette_per_cluster(self, X, labels):
        """
        Compute mean silhouette score for each cluster individually.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        labels : numpy.ndarray
            Cluster labels.

        Returns
        -------
        dict
            Mapping of cluster_id to mean silhouette score.
        """
        # Filter noise
        mask = labels != -1
        X_clean = X[mask]
        labels_clean = labels[mask]

        sample_scores = silhouette_samples(X_clean, labels_clean)
        unique_labels = np.unique(labels_clean)

        per_cluster = {}
        for label in unique_labels:
            cluster_mask = labels_clean == label
            cluster_score = np.mean(sample_scores[cluster_mask])
            per_cluster[int(label)] = float(cluster_score)

        logger.info("Per-cluster silhouette: %s", per_cluster)
        return per_cluster

    def compute_calinski_harabasz(self, X, labels):
        """
        Compute the Calinski-Harabasz index (variance ratio criterion).

        Higher values indicate better-defined clusters.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        labels : numpy.ndarray
            Cluster labels.

        Returns
        -------
        float
            Calinski-Harabasz score.
        """
        # Filter noise points
        mask = labels != -1
        score = calinski_harabasz_score(X[mask], labels[mask])
        logger.info("Calinski-Harabasz index: %.2f", score)
        return score

    def compute_davies_bouldin(self, X, labels):
        """
        Compute the Davies-Bouldin index.

        Lower values indicate better separation between clusters.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        labels : numpy.ndarray
            Cluster labels.

        Returns
        -------
        float
            Davies-Bouldin score.
        """
        # Filter noise points
        mask = labels != -1
        score = davies_bouldin_score(X[mask], labels[mask])
        logger.info("Davies-Bouldin index: %.4f", score)
        return score

    def full_evaluation(self, X, labels):
        """
        Run all clustering metrics and return a comprehensive report.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        labels : numpy.ndarray
            Cluster labels.

        Returns
        -------
        dict
            Dictionary with all metric values.
        """
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()

        results = {
            "n_clusters": n_clusters,
            "n_noise_points": int(n_noise),
            "silhouette_score": self.compute_silhouette_score(X, labels),
            "calinski_harabasz": self.compute_calinski_harabasz(X, labels),
            "davies_bouldin": self.compute_davies_bouldin(X, labels),
            "per_cluster_silhouette": self.compute_silhouette_per_cluster(X, labels)
        }

        logger.info("Full evaluation complete for %d clusters", n_clusters)
        return results
