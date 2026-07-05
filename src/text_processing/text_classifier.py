# =============================================================================
# Text Classifier Module
# =============================================================================
# Single Responsibility: Classify text documents using TF-IDF + classifier.
# Demonstrates a complete text classification pipeline.
# =============================================================================

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, classification_report

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class TextClassifier:
    """
    End-to-end text classification using TF-IDF and Naive Bayes.

    Demonstrates how to build a text classification pipeline that
    converts raw text to predictions.
    """

    def __init__(self, max_features=5000, alpha=1.0):
        """
        Initialize the text classification pipeline.

        Parameters
        ----------
        max_features : int
            Maximum vocabulary size for TF-IDF.
        alpha : float
            Smoothing parameter for Naive Bayes.
        """
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=max_features)),
            ("classifier", MultinomialNB(alpha=alpha))
        ])
        self.is_fitted = False
        self.classes = None
        logger.info(
            "Initializing TextClassifier (max_features=%d, alpha=%.2f)",
            max_features, alpha
        )

    def fit(self, texts, labels):
        """
        Fit the text classification pipeline.

        Parameters
        ----------
        texts : list of str
            Training text documents.
        labels : list or numpy.ndarray
            Class labels for each document.

        Returns
        -------
        TextClassifier
            Self reference for method chaining.
        """
        self.pipeline.fit(texts, labels)
        self.is_fitted = True
        self.classes = self.pipeline.named_steps["classifier"].classes_
        logger.info(
            "Text classifier fitted: %d documents, %d classes",
            len(texts), len(self.classes)
        )
        return self

    def predict(self, texts):
        """
        Predict class labels for text documents.

        Parameters
        ----------
        texts : list of str
            Documents to classify.

        Returns
        -------
        numpy.ndarray
            Predicted class labels.

        Raises
        ------
        RuntimeError
            If pipeline is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot predict: pipeline not fitted")
            raise RuntimeError("Pipeline must be fitted before prediction")

        predictions = self.pipeline.predict(texts)
        logger.debug("Classified %d documents", len(predictions))
        return predictions

    def predict_proba(self, texts):
        """
        Predict class probabilities for text documents.

        Parameters
        ----------
        texts : list of str
            Documents to classify.

        Returns
        -------
        numpy.ndarray
            Probability estimates.

        Raises
        ------
        RuntimeError
            If pipeline is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot predict proba: pipeline not fitted")
            raise RuntimeError("Pipeline must be fitted before prediction")

        probabilities = self.pipeline.predict_proba(texts)
        logger.debug("Computed probabilities for %d documents", len(probabilities))
        return probabilities

    def evaluate(self, texts, y_true):
        """
        Evaluate classification performance.

        Parameters
        ----------
        texts : list of str
            Test documents.
        y_true : list or numpy.ndarray
            True class labels.

        Returns
        -------
        dict
            Dictionary with accuracy and per-class metrics.
        """
        y_pred = self.predict(texts)
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True)

        logger.info("Text classification accuracy: %.4f", accuracy)
        return {
            "accuracy": accuracy,
            "classification_report": report
        }

    def cross_validate(self, texts, labels, cv=5):
        """
        Evaluate pipeline using cross-validation.

        Parameters
        ----------
        texts : list of str
            All text documents.
        labels : list or numpy.ndarray
            All class labels.
        cv : int
            Number of cross-validation folds.

        Returns
        -------
        dict
            Dictionary with scores, mean, and std.
        """
        scores = cross_val_score(self.pipeline, texts, labels, cv=cv, scoring="accuracy")

        result = {
            "scores": scores,
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores))
        }

        logger.info(
            "Cross-validation (cv=%d): accuracy=%.4f (+/- %.4f)",
            cv, result["mean"], result["std"]
        )
        return result

    def get_top_features_per_class(self, n_features=10):
        """
        Get the most informative features for each class.

        Parameters
        ----------
        n_features : int
            Number of top features to return per class.

        Returns
        -------
        dict
            Mapping of class label to list of top feature names.

        Raises
        ------
        RuntimeError
            If pipeline is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get features: pipeline not fitted")
            raise RuntimeError("Pipeline must be fitted first")

        tfidf = self.pipeline.named_steps["tfidf"]
        classifier = self.pipeline.named_steps["classifier"]
        feature_names = tfidf.get_feature_names_out()

        top_features = {}
        for i, class_label in enumerate(self.classes):
            # Get log probability weights for this class
            log_probs = classifier.feature_log_prob_[i]
            top_indices = log_probs.argsort()[-n_features:][::-1]
            top_features[str(class_label)] = [
                feature_names[idx] for idx in top_indices
            ]

        logger.info("Retrieved top %d features for %d classes", n_features, len(self.classes))
        return top_features
