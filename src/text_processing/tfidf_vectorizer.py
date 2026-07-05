# =============================================================================
# TF-IDF Vectorizer Module
# =============================================================================
# Single Responsibility: Convert text documents to TF-IDF feature vectors.
# Demonstrates document-term matrix construction and feature extraction.
# =============================================================================

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)


class TfidfVectorizerWrapper:
    """
    Wraps scikit-learn TfidfVectorizer for text vectorization exercises.

    Provides methods for fitting, transforming, and inspecting the
    vocabulary and feature weights.
    """

    def __init__(self, max_features=1000, ngram_range=(1, 1), min_df=1, max_df=1.0):
        """
        Initialize the TF-IDF vectorizer.

        Parameters
        ----------
        max_features : int
            Maximum number of features (vocabulary size).
        ngram_range : tuple of int
            Range of n-grams to extract (min_n, max_n).
        min_df : int or float
            Minimum document frequency for a term to be included.
        max_df : float
            Maximum document frequency (terms appearing in more docs are excluded).
        """
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df
        )
        self.is_fitted = False
        logger.info(
            "Initializing TfidfVectorizerWrapper (max_features=%d, ngram_range=%s)",
            max_features, ngram_range
        )

    def fit(self, documents):
        """
        Fit the vectorizer on a corpus of documents.

        Parameters
        ----------
        documents : list of str
            Collection of text documents.

        Returns
        -------
        TfidfVectorizerWrapper
            Self reference for method chaining.
        """
        self.vectorizer.fit(documents)
        self.is_fitted = True
        vocab_size = len(self.vectorizer.vocabulary_)
        logger.info("TF-IDF fitted: vocabulary size=%d", vocab_size)
        return self

    def transform(self, documents):
        """
        Transform documents into TF-IDF feature matrix.

        Parameters
        ----------
        documents : list of str
            Documents to vectorize.

        Returns
        -------
        scipy.sparse matrix
            TF-IDF feature matrix with shape (n_documents, n_features).

        Raises
        ------
        RuntimeError
            If vectorizer is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot transform: vectorizer not fitted")
            raise RuntimeError("Must fit vectorizer before transforming")

        tfidf_matrix = self.vectorizer.transform(documents)
        logger.debug("Transformed %d documents -> shape %s", len(documents), tfidf_matrix.shape)
        return tfidf_matrix

    def fit_transform(self, documents):
        """
        Fit and transform in a single step.

        Parameters
        ----------
        documents : list of str
            Corpus of documents.

        Returns
        -------
        scipy.sparse matrix
            TF-IDF feature matrix.
        """
        self.is_fitted = True
        tfidf_matrix = self.vectorizer.fit_transform(documents)
        logger.info(
            "Fit-transform complete: %d docs, %d features",
            tfidf_matrix.shape[0], tfidf_matrix.shape[1]
        )
        return tfidf_matrix

    def get_feature_names(self):
        """
        Get the feature names (terms) in the vocabulary.

        Returns
        -------
        list of str
            Sorted list of terms in the vocabulary.

        Raises
        ------
        RuntimeError
            If vectorizer is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get feature names: not fitted")
            raise RuntimeError("Must fit vectorizer first")

        names = list(self.vectorizer.get_feature_names_out())
        logger.debug("Retrieved %d feature names", len(names))
        return names

    def get_top_terms(self, document_index, tfidf_matrix, n_terms=10):
        """
        Get the top TF-IDF weighted terms for a specific document.

        Parameters
        ----------
        document_index : int
            Index of the document in the matrix.
        tfidf_matrix : scipy.sparse matrix
            The TF-IDF matrix from transform().
        n_terms : int
            Number of top terms to return.

        Returns
        -------
        list of dict
            Sorted list with 'term' and 'weight' for each top term.
        """
        feature_names = self.get_feature_names()

        # Get the TF-IDF scores for the specified document
        doc_vector = tfidf_matrix[document_index].toarray().flatten()

        # Get indices of top terms sorted by weight
        top_indices = doc_vector.argsort()[-n_terms:][::-1]

        top_terms = [
            {"term": feature_names[i], "weight": float(doc_vector[i])}
            for i in top_indices
            if doc_vector[i] > 0
        ]

        logger.debug("Top %d terms for doc %d retrieved", len(top_terms), document_index)
        return top_terms

    def get_vocabulary_stats(self):
        """
        Get statistics about the fitted vocabulary.

        Returns
        -------
        dict
            Dictionary with vocabulary_size and idf statistics.

        Raises
        ------
        RuntimeError
            If vectorizer is not fitted.
        """
        if not self.is_fitted:
            logger.error("Cannot get stats: not fitted")
            raise RuntimeError("Must fit vectorizer first")

        idf_values = self.vectorizer.idf_
        stats = {
            "vocabulary_size": len(self.vectorizer.vocabulary_),
            "idf_min": float(np.min(idf_values)),
            "idf_max": float(np.max(idf_values)),
            "idf_mean": float(np.mean(idf_values))
        }

        logger.info("Vocabulary stats: size=%d, IDF range=[%.2f, %.2f]",
                    stats["vocabulary_size"], stats["idf_min"], stats["idf_max"])
        return stats
