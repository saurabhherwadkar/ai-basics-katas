# =============================================================================
# Decision Tree Classifier Module
# =============================================================================
# Single Responsibility: Classification using decision trees.
# Demonstrates tree-based learning, feature importance, and depth control.
# =============================================================================

import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class DecisionTreeBuilder:
    """
    Wraps scikit-learn DecisionTreeClassifier for classification exercises.

    Provides methods for training, prediction, feature importance
    analysis, and controlling tree complexity via max_depth.
    """

    def __init__(self, max_depth=None, min_samples_split=2, random_state=42):
        """
        Initialize the decision tree classifier.

        Parameters
        ----------
        max_depth : int or None
            Maximum depth of the tree. None means unlimited.
        min_samples_split : int
            Minimum samples required to split a node.
        random_state : int
            Seed for reproducibility.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state
        )
        self.is_fitted = False
        self.feature_names = None
        logger.info(
            "Initializing DecisionTreeBuilder (max_depth=%s, min_samples_split=%d)",
            max_depth, min_samples_split
        )

    def fit(self, X, y, feature_names=None):
        """
        Fit the decision tree model.

        Parameters
        ----------
        X : numpy.ndarray
            Training feature matrix.
        y : numpy.ndarray
            Training labels.
        feature_names : list of str, optional
            Names for each feature column.

        Returns
        -------
        DecisionTreeBuilder
            Self reference for method chaining.
        """
        self.model.fit(X, y)
        self.is_fitted = True
        self.feature_names = feature_names
        logger.info(
            "Decision tree fitted: depth=%d, leaves=%d",
            self.model.get_depth(), self.model.get_n_leaves()
        )
        return self

    def predict(self, X):
        """
        Predict class labels.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix for prediction.

        Returns
        -------
        numpy.ndarray
            Predicted class labels.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot predict: decision tree not fitted")
            raise RuntimeError("Model must be fitted before prediction")

        predictions = self.model.predict(X)
        logger.debug("Decision tree predicted %d samples", len(predictions))
        return predictions

    def get_feature_importances(self):
        """
        Get feature importance scores from the fitted tree.

        Returns
        -------
        list of dict
            Sorted list of feature importance entries with 'feature' and 'importance'.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get importances: tree not fitted")
            raise RuntimeError("Model must be fitted first")

        importances = self.model.feature_importances_
        names = self.feature_names or [f"feature_{i}" for i in range(len(importances))]

        # Build sorted list of importances
        importance_list = [
            {"feature": name, "importance": float(imp)}
            for name, imp in zip(names, importances)
        ]
        importance_list.sort(key=lambda x: x["importance"], reverse=True)

        logger.info("Top feature: %s (%.4f)", importance_list[0]["feature"], importance_list[0]["importance"])
        return importance_list

    def get_tree_stats(self):
        """
        Get statistics about the fitted tree structure.

        Returns
        -------
        dict
            Dictionary with depth, n_leaves, n_features, and n_classes.

        Raises
        ------
        RuntimeError
            If model is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get tree stats: not fitted")
            raise RuntimeError("Model must be fitted first")

        stats = {
            "depth": self.model.get_depth(),
            "n_leaves": self.model.get_n_leaves(),
            "n_features": self.model.n_features_in_,
            "n_classes": self.model.n_classes_
        }

        logger.info("Tree stats: depth=%d, leaves=%d", stats["depth"], stats["n_leaves"])
        return stats

    def find_optimal_depth(self, X, y, depth_range=None, cv=5):
        """
        Find optimal max_depth via cross-validation.

        Parameters
        ----------
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target labels.
        depth_range : list of int, optional
            Depth values to evaluate. Defaults to [2, 3, 4, 5, 7, 10, 15, 20].
        cv : int
            Number of cross-validation folds.

        Returns
        -------
        dict
            Results with 'depth_scores' and 'best_depth'.
        """
        if depth_range is None:
            depth_range = [2, 3, 4, 5, 7, 10, 15, 20]

        depth_scores = []
        for depth in depth_range:
            tree = DecisionTreeClassifier(
                max_depth=depth,
                random_state=self.random_state
            )
            scores = cross_val_score(tree, X, y, cv=cv, scoring="accuracy")
            depth_scores.append({
                "depth": depth,
                "mean_accuracy": np.mean(scores),
                "std_accuracy": np.std(scores)
            })
            logger.debug(
                "depth=%d: accuracy=%.4f (+/- %.4f)",
                depth, np.mean(scores), np.std(scores)
            )

        best_entry = max(depth_scores, key=lambda x: x["mean_accuracy"])
        logger.info(
            "Optimal depth=%d with accuracy=%.4f",
            best_entry["depth"], best_entry["mean_accuracy"]
        )

        return {
            "depth_scores": depth_scores,
            "best_depth": best_entry["depth"]
        }
