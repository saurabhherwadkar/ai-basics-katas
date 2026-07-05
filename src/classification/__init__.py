# =============================================================================
# Classification Module
# =============================================================================
# Provides exercises for classification algorithms and decision boundaries.
# =============================================================================

from src.classification.logistic_classifier import LogisticClassifier
from src.classification.knn_classifier import KNNClassifier
from src.classification.decision_tree_classifier import DecisionTreeBuilder

__all__ = ["LogisticClassifier", "KNNClassifier", "DecisionTreeBuilder"]
