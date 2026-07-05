# =============================================================================
# Tests for Text Processing Module
# =============================================================================

import numpy as np
import pytest

from src.text_processing.text_cleaner import TextCleaner
from src.text_processing.tfidf_vectorizer import TfidfVectorizerWrapper
from src.text_processing.text_classifier import TextClassifier


class TestTextCleaner:
    """Tests for the TextCleaner class."""

    def test_clean_lowercase(self):
        """Test that cleaning lowercases text."""
        cleaner = TextCleaner(remove_stopwords=False, lowercase=True)
        result = cleaner.clean("HELLO World")
        assert "hello" in result
        assert "world" in result

    def test_clean_removes_urls(self):
        """Test URL removal."""
        cleaner = TextCleaner(remove_stopwords=False, lowercase=True)
        result = cleaner.clean("Visit https://example.com now")
        assert "https" not in result
        assert "example" not in result

    def test_clean_removes_numbers(self):
        """Test number removal."""
        cleaner = TextCleaner(remove_stopwords=False, lowercase=True)
        result = cleaner.clean("There are 42 items")
        assert "42" not in result

    def test_clean_removes_punctuation(self):
        """Test punctuation removal."""
        cleaner = TextCleaner(remove_stopwords=False, lowercase=True)
        result = cleaner.clean("Hello, world! How are you?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_clean_removes_stopwords(self):
        """Test stop word removal."""
        cleaner = TextCleaner(remove_stopwords=True, lowercase=True)
        result = cleaner.clean("the quick brown fox is very fast")
        assert "the" not in result.split()
        assert "is" not in result.split()
        assert "very" not in result.split()

    def test_clean_batch(self):
        """Test batch cleaning."""
        cleaner = TextCleaner()
        texts = ["Hello World", "Testing 123", "Another Text"]
        results = cleaner.clean_batch(texts)
        assert len(results) == 3

    def test_clean_raises_on_non_string(self):
        """Test type checking."""
        cleaner = TextCleaner()
        with pytest.raises(TypeError):
            cleaner.clean(123)

    def test_get_vocabulary(self):
        """Test vocabulary building."""
        cleaner = TextCleaner()
        texts = ["machine learning", "deep learning algorithms"]
        vocab = cleaner.get_vocabulary(texts)
        assert vocab["size"] > 0
        assert "machine" in vocab["vocabulary"]

    def test_filter_stopwords(self):
        """Test stopword filtering."""
        cleaner = TextCleaner()
        tokens = ["the", "machine", "is", "learning"]
        filtered = cleaner.filter_stopwords(tokens)
        assert "the" not in filtered
        assert "machine" in filtered
        assert "learning" in filtered


class TestTfidfVectorizerWrapper:
    """Tests for the TfidfVectorizerWrapper class."""

    def setup_method(self):
        """Create test documents."""
        self.documents = [
            "machine learning algorithms",
            "deep learning neural networks",
            "natural language processing",
            "computer vision image recognition",
        ]

    def test_fit_transform(self):
        """Test fit_transform produces correct shape."""
        vectorizer = TfidfVectorizerWrapper(max_features=50)
        matrix = vectorizer.fit_transform(self.documents)
        assert matrix.shape[0] == 4
        assert matrix.shape[1] <= 50

    def test_get_feature_names(self):
        """Test feature name retrieval."""
        vectorizer = TfidfVectorizerWrapper(max_features=50)
        vectorizer.fit(self.documents)
        names = vectorizer.get_feature_names()
        assert len(names) > 0
        assert "learning" in names

    def test_get_top_terms(self):
        """Test top terms extraction."""
        vectorizer = TfidfVectorizerWrapper(max_features=50)
        matrix = vectorizer.fit_transform(self.documents)
        top_terms = vectorizer.get_top_terms(0, matrix, n_terms=3)
        assert len(top_terms) <= 3
        assert all("term" in t and "weight" in t for t in top_terms)

    def test_get_vocabulary_stats(self):
        """Test vocabulary statistics."""
        vectorizer = TfidfVectorizerWrapper(max_features=50)
        vectorizer.fit(self.documents)
        stats = vectorizer.get_vocabulary_stats()
        assert "vocabulary_size" in stats
        assert "idf_min" in stats
        assert stats["idf_min"] > 0

    def test_transform_before_fit_raises(self):
        """Test transform before fit raises error."""
        vectorizer = TfidfVectorizerWrapper()
        with pytest.raises(RuntimeError):
            vectorizer.transform(self.documents)


class TestTextClassifier:
    """Tests for the TextClassifier class."""

    def setup_method(self):
        """Create test data."""
        self.train_texts = [
            "machine learning is great",
            "neural networks learn patterns",
            "algorithms process data",
            "stock market trading",
            "financial investments grow",
            "banking sector profits",
        ]
        self.train_labels = ["tech", "tech", "tech", "finance", "finance", "finance"]

    def test_fit_and_predict(self):
        """Test text classification pipeline."""
        clf = TextClassifier(max_features=100)
        clf.fit(self.train_texts, self.train_labels)
        preds = clf.predict(["deep learning models"])
        assert len(preds) == 1

    def test_predict_proba(self):
        """Test probability prediction."""
        clf = TextClassifier(max_features=100)
        clf.fit(self.train_texts, self.train_labels)
        proba = clf.predict_proba(["deep learning models"])
        assert proba.shape[1] == 2  # 2 classes
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)

    def test_evaluate(self):
        """Test evaluation method."""
        clf = TextClassifier(max_features=100)
        clf.fit(self.train_texts, self.train_labels)
        results = clf.evaluate(self.train_texts, self.train_labels)
        assert "accuracy" in results
        assert results["accuracy"] > 0

    def test_get_top_features_per_class(self):
        """Test top features extraction."""
        clf = TextClassifier(max_features=100)
        clf.fit(self.train_texts, self.train_labels)
        features = clf.get_top_features_per_class(n_features=3)
        assert "tech" in features or "finance" in features

    def test_predict_before_fit_raises(self):
        """Test predict before fit raises error."""
        clf = TextClassifier()
        with pytest.raises(RuntimeError):
            clf.predict(["test text"])
