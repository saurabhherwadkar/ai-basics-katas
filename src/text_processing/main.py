# =============================================================================
# Text Processing Main Entry Point
# =============================================================================
# Demonstrates text cleaning, TF-IDF vectorization, and text classification.
# =============================================================================

from src.logger_setup import setup_logger
from src.text_processing.text_cleaner import TextCleaner
from src.text_processing.tfidf_vectorizer import TfidfVectorizerWrapper
from src.text_processing.text_classifier import TextClassifier

# Initialize module-level logger
logger = setup_logger(__name__)

# Sample documents for demonstration
SAMPLE_DOCUMENTS = [
    "Machine learning algorithms can automatically learn patterns from data.",
    "Deep neural networks have revolutionized computer vision tasks.",
    "Natural language processing enables computers to understand human text.",
    "The stock market experienced a significant decline today.",
    "Investors are worried about inflation and rising interest rates.",
    "Financial analysts predict continued volatility in bond markets.",
    "The basketball team won their championship game last night.",
    "Soccer players train rigorously for international competitions.",
    "Olympic athletes demonstrated incredible skill and determination.",
]

SAMPLE_LABELS = [
    "technology", "technology", "technology",
    "finance", "finance", "finance",
    "sports", "sports", "sports"
]


def run_text_cleaning_demo():
    """Demonstrate text preprocessing pipeline."""
    logger.info("=" * 60)
    logger.info("TEXT CLEANING DEMO")
    logger.info("=" * 60)

    cleaner = TextCleaner(remove_stopwords=True, lowercase=True)

    # Clean sample texts
    raw_texts = [
        "Check out https://example.com for more info! It's AMAZING 123.",
        "The quick brown fox jumps over the lazy dog... #nature @wildlife",
        "Machine Learning (ML) is a subset of AI -- very powerful!!",
    ]

    for raw in raw_texts:
        cleaned = cleaner.clean(raw)
        logger.info("Raw: '%s'", raw)
        logger.info("Cleaned: '%s'", cleaned)
        logger.info("-" * 40)

    # Batch cleaning
    cleaned_batch = cleaner.clean_batch(SAMPLE_DOCUMENTS)
    vocabulary = cleaner.get_vocabulary(cleaned_batch)
    logger.info("Vocabulary size: %d", vocabulary["size"])

    return cleaned_batch


def run_tfidf_demo():
    """Demonstrate TF-IDF vectorization."""
    logger.info("=" * 60)
    logger.info("TF-IDF VECTORIZATION DEMO")
    logger.info("=" * 60)

    # Create vectorizer
    vectorizer = TfidfVectorizerWrapper(max_features=100, ngram_range=(1, 2))

    # Fit and transform
    tfidf_matrix = vectorizer.fit_transform(SAMPLE_DOCUMENTS)

    logger.info("TF-IDF matrix shape: %s", str(tfidf_matrix.shape))

    # Get feature names
    feature_names = vectorizer.get_feature_names()
    logger.info("Sample features: %s", feature_names[:10])

    # Top terms for first document
    top_terms = vectorizer.get_top_terms(0, tfidf_matrix, n_terms=5)
    logger.info("Top terms for doc 0:")
    for term_info in top_terms:
        logger.info("  %s: %.4f", term_info["term"], term_info["weight"])

    # Vocabulary stats
    stats = vectorizer.get_vocabulary_stats()
    logger.info("Vocabulary stats: %s", stats)

    return tfidf_matrix


def run_text_classification_demo():
    """Demonstrate text classification pipeline."""
    logger.info("=" * 60)
    logger.info("TEXT CLASSIFICATION DEMO")
    logger.info("=" * 60)

    # Train classifier
    classifier = TextClassifier(max_features=500, alpha=0.5)
    classifier.fit(SAMPLE_DOCUMENTS, SAMPLE_LABELS)

    # Test documents
    test_docs = [
        "Neural networks are used for image recognition tasks.",
        "The bond market is showing signs of recovery.",
        "The tennis player won the grand slam tournament.",
    ]

    # Predict
    predictions = classifier.predict(test_docs)
    probabilities = classifier.predict_proba(test_docs)

    for doc, pred, proba in zip(test_docs, predictions, probabilities):
        logger.info("Text: '%s'", doc[:60])
        logger.info("  Predicted: %s (confidence: %.2f)", pred, max(proba))
        logger.info("-" * 40)

    # Cross-validate on training data (small dataset for demo)
    cv_results = classifier.cross_validate(SAMPLE_DOCUMENTS, SAMPLE_LABELS, cv=3)
    logger.info("CV accuracy: %.4f (+/- %.4f)", cv_results["mean"], cv_results["std"])

    # Top features per class
    top_features = classifier.get_top_features_per_class(n_features=5)
    for cls, features in top_features.items():
        logger.info("Class '%s' top features: %s", cls, features)

    return predictions


def main():
    """Run all text processing demonstrations."""
    logger.info("Starting Text Processing module")

    run_text_cleaning_demo()
    run_tfidf_demo()
    run_text_classification_demo()

    logger.info("Text Processing module complete")


if __name__ == "__main__":
    main()
