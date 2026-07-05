# =============================================================================
# Text Processing Module
# =============================================================================
# Provides exercises for text vectorization and basic NLP preprocessing.
# =============================================================================

from src.text_processing.text_cleaner import TextCleaner
from src.text_processing.tfidf_vectorizer import TfidfVectorizerWrapper
from src.text_processing.text_classifier import TextClassifier

__all__ = ["TextCleaner", "TfidfVectorizerWrapper", "TextClassifier"]
