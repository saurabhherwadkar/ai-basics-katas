# =============================================================================
# Clustering Main Entry Point
# =============================================================================
# Demonstrates K-Means, DBSCAN, and cluster evaluation using synthetic data.
# =============================================================================

import numpy as np
from sklearn.datasets import make_blobs, make_moons

from src.logger_setup import setup_logger
from src.clustering.kmeans_clusterer import KMeansClusterer
from src.clustering.dbscan_clusterer import DBSCANClusterer
from src.clustering.cluster_evaluator import ClusterEvaluator

# Initialize module-level logger
logger = setup_logger(__name__)


def run_kmeans_demo():
    """Demonstrate K-Means clustering with elbow method."""
    logger.info("=" * 60)
    logger.info("K-MEANS CLUSTERING DEMO")
    logger.info("=" * 60)

    # Generate blob data with 4 true clusters
    X, y_true = make_blobs(
        n_samples=300, centers=4, cluster_std=0.8, random_state=42
    )

    # Fit K-Means with correct number of clusters
    kmeans = KMeansClusterer(n_clusters=4)
    labels = kmeans.fit_predict(X)

    # Inspect results
    centroids = kmeans.get_centroids()
    sizes = kmeans.get_cluster_sizes()
    inertia = kmeans.get_inertia()

    logger.info("Centroids shape: %s", str(centroids.shape))
    logger.info("Cluster sizes: %s", sizes)
    logger.info("Inertia: %.2f", inertia)

    # Run elbow method
    elbow_results = KMeansClusterer.elbow_method(X, k_range=list(range(2, 9)))
    for result in elbow_results:
        logger.info("k=%d: inertia=%.2f", result["k"], result["inertia"])

    return labels, elbow_results


def run_dbscan_demo():
    """Demonstrate DBSCAN on non-convex data."""
    logger.info("=" * 60)
    logger.info("DBSCAN CLUSTERING DEMO")
    logger.info("=" * 60)

    # Generate moon-shaped data (non-convex clusters)
    X, y_true = make_moons(n_samples=300, noise=0.1, random_state=42)

    # Fit DBSCAN
    dbscan = DBSCANClusterer(eps=0.2, min_samples=5)
    labels = dbscan.fit_predict(X)

    # Analyze results
    n_clusters = dbscan.get_cluster_count()
    noise_ratio = dbscan.get_noise_ratio()
    core_indices = dbscan.get_core_sample_indices()

    logger.info("Clusters found: %d", n_clusters)
    logger.info("Noise ratio: %.4f", noise_ratio)
    logger.info("Core samples: %d", len(core_indices))

    # Parameter scan
    scan_results = DBSCANClusterer.parameter_scan(
        X,
        eps_values=[0.1, 0.15, 0.2, 0.3, 0.5],
        min_samples_values=[3, 5, 7]
    )
    for r in scan_results[:5]:
        logger.info(
            "eps=%.2f, min_samples=%d: clusters=%d, noise=%.2f",
            r["eps"], r["min_samples"], r["n_clusters"], r["noise_ratio"]
        )

    return labels, scan_results


def run_evaluation_demo():
    """Demonstrate cluster quality evaluation."""
    logger.info("=" * 60)
    logger.info("CLUSTER EVALUATION DEMO")
    logger.info("=" * 60)

    # Generate well-separated blobs
    X, _ = make_blobs(n_samples=400, centers=3, cluster_std=0.5, random_state=42)

    # Cluster with K-Means
    kmeans = KMeansClusterer(n_clusters=3)
    labels = kmeans.fit_predict(X)

    # Evaluate
    evaluator = ClusterEvaluator()
    results = evaluator.full_evaluation(X, labels)

    logger.info("Silhouette: %.4f", results["silhouette_score"])
    logger.info("Calinski-Harabasz: %.2f", results["calinski_harabasz"])
    logger.info("Davies-Bouldin: %.4f", results["davies_bouldin"])

    return results


def main():
    """Run all clustering demonstrations."""
    logger.info("Starting Clustering module")

    run_kmeans_demo()
    run_dbscan_demo()
    run_evaluation_demo()

    logger.info("Clustering module complete")


if __name__ == "__main__":
    main()
