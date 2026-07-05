# =============================================================================
# Classification Metrics Module
# =============================================================================
# Single Responsibility: Compute classification evaluation metrics.
# Demonstrates precision, recall, F1, confusion matrix, and ROC-AUC.
# =============================================================================

import numpy as np

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class ClassificationMetrics:
    """
    Computes standard classification evaluation metrics from scratch.

    Provides methods for accuracy, precision, recall, F1-score,
    confusion matrix, and related metrics.
    """

    def __init__(self):
        """Initialize the classification metrics calculator."""
        logger.info("Initializing ClassificationMetrics")

    def accuracy(self, y_true, y_pred):
        """
        Compute classification accuracy.

        Parameters
        ----------
        y_true : numpy.ndarray
            True class labels.
        y_pred : numpy.ndarray
            Predicted class labels.

        Returns
        -------
        float
            Accuracy score between 0 and 1.
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        acc = np.mean(y_true == y_pred)
        logger.debug("Accuracy: %.4f", acc)
        return float(acc)

    def confusion_matrix(self, y_true, y_pred):
        """
        Compute the confusion matrix for binary or multiclass classification.

        Parameters
        ----------
        y_true : numpy.ndarray
            True class labels.
        y_pred : numpy.ndarray
            Predicted class labels.

        Returns
        -------
        dict
            Dictionary with 'matrix' (2D numpy array), 'labels' (unique classes).
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        labels = np.unique(np.concatenate([y_true, y_pred]))
        n_classes = len(labels)

        # Build the confusion matrix
        matrix = np.zeros((n_classes, n_classes), dtype=int)
        label_to_idx = {label: idx for idx, label in enumerate(labels)}

        for true, pred in zip(y_true, y_pred):
            i = label_to_idx[true]
            j = label_to_idx[pred]
            matrix[i, j] += 1

        logger.debug("Confusion matrix computed: %d classes", n_classes)
        return {
            "matrix": matrix,
            "labels": labels
        }

    def precision(self, y_true, y_pred, average="binary", pos_label=1):
        """
        Compute precision score.

        Parameters
        ----------
        y_true : numpy.ndarray
            True class labels.
        y_pred : numpy.ndarray
            Predicted class labels.
        average : str
            'binary' for binary classification, 'macro' for unweighted mean.
        pos_label : int
            The positive class label for binary precision.

        Returns
        -------
        float
            Precision score.
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if average == "binary":
            tp = np.sum((y_pred == pos_label) & (y_true == pos_label))
            fp = np.sum((y_pred == pos_label) & (y_true != pos_label))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        else:
            # Macro average
            labels = np.unique(np.concatenate([y_true, y_pred]))
            precisions = []
            for label in labels:
                tp = np.sum((y_pred == label) & (y_true == label))
                fp = np.sum((y_pred == label) & (y_true != label))
                p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                precisions.append(p)
            prec = np.mean(precisions)

        logger.debug("Precision (%s): %.4f", average, prec)
        return float(prec)

    def recall(self, y_true, y_pred, average="binary", pos_label=1):
        """
        Compute recall (sensitivity/true positive rate).

        Parameters
        ----------
        y_true : numpy.ndarray
            True class labels.
        y_pred : numpy.ndarray
            Predicted class labels.
        average : str
            'binary' for binary classification, 'macro' for unweighted mean.
        pos_label : int
            The positive class label for binary recall.

        Returns
        -------
        float
            Recall score.
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        if average == "binary":
            tp = np.sum((y_pred == pos_label) & (y_true == pos_label))
            fn = np.sum((y_pred != pos_label) & (y_true == pos_label))
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        else:
            # Macro average
            labels = np.unique(np.concatenate([y_true, y_pred]))
            recalls = []
            for label in labels:
                tp = np.sum((y_pred == label) & (y_true == label))
                fn = np.sum((y_pred != label) & (y_true == label))
                r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                recalls.append(r)
            rec = np.mean(recalls)

        logger.debug("Recall (%s): %.4f", average, rec)
        return float(rec)

    def f1_score(self, y_true, y_pred, average="binary", pos_label=1):
        """
        Compute F1 score (harmonic mean of precision and recall).

        Parameters
        ----------
        y_true : numpy.ndarray
            True class labels.
        y_pred : numpy.ndarray
            Predicted class labels.
        average : str
            'binary' or 'macro'.
        pos_label : int
            Positive class label for binary F1.

        Returns
        -------
        float
            F1 score.
        """
        prec = self.precision(y_true, y_pred, average=average, pos_label=pos_label)
        rec = self.recall(y_true, y_pred, average=average, pos_label=pos_label)

        if (prec + rec) == 0:
            f1 = 0.0
        else:
            f1 = 2 * (prec * rec) / (prec + rec)

        logger.debug("F1 (%s): %.4f", average, f1)
        return float(f1)

    def specificity(self, y_true, y_pred, pos_label=1):
        """
        Compute specificity (true negative rate) for binary classification.

        Parameters
        ----------
        y_true : numpy.ndarray
            True class labels.
        y_pred : numpy.ndarray
            Predicted class labels.
        pos_label : int
            The positive class label.

        Returns
        -------
        float
            Specificity score.
        """
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)

        tn = np.sum((y_pred != pos_label) & (y_true != pos_label))
        fp = np.sum((y_pred == pos_label) & (y_true != pos_label))

        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        logger.debug("Specificity: %.4f", spec)
        return float(spec)

    def full_report(self, y_true, y_pred, average="macro"):
        """
        Compute all classification metrics in one call.

        Parameters
        ----------
        y_true : numpy.ndarray
            True class labels.
        y_pred : numpy.ndarray
            Predicted class labels.
        average : str
            Averaging method for multiclass.

        Returns
        -------
        dict
            Dictionary with all computed metrics.
        """
        report = {
            "accuracy": self.accuracy(y_true, y_pred),
            "precision": self.precision(y_true, y_pred, average=average),
            "recall": self.recall(y_true, y_pred, average=average),
            "f1_score": self.f1_score(y_true, y_pred, average=average),
            "confusion_matrix": self.confusion_matrix(y_true, y_pred)
        }

        logger.info(
            "Classification report: accuracy=%.4f, F1=%.4f",
            report["accuracy"], report["f1_score"]
        )
        return report
