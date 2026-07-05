# =============================================================================
# Cross Validator Module
# =============================================================================
# Single Responsibility: Implement cross-validation strategies.
# Demonstrates k-fold, stratified k-fold, and leave-one-out validation.
# =============================================================================

import numpy as np
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    LeaveOneOut,
    cross_val_score,
    learning_curve
)

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class CrossValidator:
    """
    Implements multiple cross-validation strategies for model assessment.

    Provides methods for k-fold, stratified k-fold, leave-one-out
    cross-validation, and learning curve analysis.
    """

    def __init__(self, random_state=42):
        """
        Initialize the cross-validator.

        Parameters
        ----------
        random_state : int
            Seed for reproducible splits.
        """
        self.random_state = random_state
        logger.info("Initializing CrossValidator (random_state=%d)", random_state)

    def kfold_validate(self, estimator, X, y, n_splits=5, scoring="accuracy"):
        """
        Perform standard k-fold cross-validation.

        Parameters
        ----------
        estimator : sklearn estimator
            Model to evaluate.
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target vector.
        n_splits : int
            Number of folds.
        scoring : str
            Scoring metric.

        Returns
        -------
        dict
            Dictionary with scores, mean, std, and fold details.
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(estimator, X, y, cv=kf, scoring=scoring)

        result = {
            "method": "kfold",
            "n_splits": n_splits,
            "scores": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores))
        }

        logger.info(
            "K-Fold CV (k=%d): mean=%.4f, std=%.4f",
            n_splits, result["mean"], result["std"]
        )
        return result

    def stratified_kfold_validate(self, estimator, X, y, n_splits=5, scoring="accuracy"):
        """
        Perform stratified k-fold cross-validation.

        Preserves the class distribution in each fold, important for
        imbalanced datasets.

        Parameters
        ----------
        estimator : sklearn estimator
            Model to evaluate.
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target labels.
        n_splits : int
            Number of folds.
        scoring : str
            Scoring metric.

        Returns
        -------
        dict
            Dictionary with scores, mean, std, and fold details.
        """
        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=self.random_state
        )
        scores = cross_val_score(estimator, X, y, cv=skf, scoring=scoring)

        result = {
            "method": "stratified_kfold",
            "n_splits": n_splits,
            "scores": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores))
        }

        logger.info(
            "Stratified K-Fold CV (k=%d): mean=%.4f, std=%.4f",
            n_splits, result["mean"], result["std"]
        )
        return result

    def leave_one_out_validate(self, estimator, X, y, scoring="accuracy"):
        """
        Perform Leave-One-Out cross-validation.

        Each sample is used once as validation while the rest form training.
        Best for very small datasets.

        Parameters
        ----------
        estimator : sklearn estimator
            Model to evaluate.
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target vector.
        scoring : str
            Scoring metric.

        Returns
        -------
        dict
            Dictionary with scores, mean, and std.
        """
        loo = LeaveOneOut()
        scores = cross_val_score(estimator, X, y, cv=loo, scoring=scoring)

        result = {
            "method": "leave_one_out",
            "n_splits": len(y),
            "scores": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores))
        }

        logger.info(
            "LOO CV (%d folds): mean=%.4f, std=%.4f",
            len(y), result["mean"], result["std"]
        )
        return result

    def compute_learning_curve(self, estimator, X, y, n_splits=5,
                               train_sizes=None, scoring="accuracy"):
        """
        Compute learning curve to diagnose bias/variance tradeoff.

        Parameters
        ----------
        estimator : sklearn estimator
            Model to evaluate.
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target vector.
        n_splits : int
            Number of CV folds.
        train_sizes : array-like, optional
            Fractions of training data to use. Defaults to 5 evenly spaced values.
        scoring : str
            Scoring metric.

        Returns
        -------
        dict
            Dictionary with train_sizes, train_scores, and test_scores.
        """
        if train_sizes is None:
            train_sizes = np.linspace(0.2, 1.0, 5)

        train_sizes_abs, train_scores, test_scores = learning_curve(
            estimator, X, y,
            train_sizes=train_sizes,
            cv=n_splits,
            scoring=scoring,
            random_state=self.random_state
        )

        result = {
            "train_sizes": train_sizes_abs,
            "train_scores_mean": np.mean(train_scores, axis=1),
            "train_scores_std": np.std(train_scores, axis=1),
            "test_scores_mean": np.mean(test_scores, axis=1),
            "test_scores_std": np.std(test_scores, axis=1)
        }

        # Diagnose bias/variance
        final_train = result["train_scores_mean"][-1]
        final_test = result["test_scores_mean"][-1]
        gap = final_train - final_test

        if final_train < 0.7:
            diagnosis = "high_bias"
        elif gap > 0.15:
            diagnosis = "high_variance"
        else:
            diagnosis = "good_fit"

        result["diagnosis"] = diagnosis

        logger.info(
            "Learning curve: train=%.4f, test=%.4f, gap=%.4f -> %s",
            final_train, final_test, gap, diagnosis
        )
        return result

    def compare_models(self, estimators, X, y, n_splits=5, scoring="accuracy"):
        """
        Compare multiple models using the same cross-validation splits.

        Parameters
        ----------
        estimators : dict
            Dictionary mapping model name to sklearn estimator.
        X : numpy.ndarray
            Feature matrix.
        y : numpy.ndarray
            Target vector.
        n_splits : int
            Number of CV folds.
        scoring : str
            Scoring metric.

        Returns
        -------
        list of dict
            Sorted results (best first) with model name, mean, and std.
        """
        results = []
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        for name, estimator in estimators.items():
            scores = cross_val_score(estimator, X, y, cv=kf, scoring=scoring)
            results.append({
                "model": name,
                "mean_score": float(np.mean(scores)),
                "std_score": float(np.std(scores)),
                "scores": scores
            })
            logger.debug("%s: %.4f (+/- %.4f)", name, np.mean(scores), np.std(scores))

        # Sort by mean score descending
        results.sort(key=lambda x: x["mean_score"], reverse=True)

        logger.info(
            "Model comparison: best=%s (%.4f)",
            results[0]["model"], results[0]["mean_score"]
        )
        return results
