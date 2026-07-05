# =============================================================================
# Text Cleaner Module
# =============================================================================
# Single Responsibility: Clean and preprocess raw text data.
# Demonstrates tokenization, normalization, and stop word removal.
# =============================================================================

import re
import string

from src.logger_setup import setup_logger

# Initialize module-level logger instance
logger = setup_logger(__name__)

# Common English stop words (subset for demonstration)
STOP_WORDS = frozenset([
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for",
    "of", "and", "or", "but", "not", "with", "this", "that", "from",
    "by", "as", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "i", "you", "he",
    "she", "we", "they", "me", "him", "her", "us", "them", "my",
    "your", "his", "its", "our", "their", "what", "which", "who",
    "when", "where", "why", "how", "all", "each", "every", "both",
    "few", "more", "most", "other", "some", "such", "no", "nor",
    "only", "own", "same", "so", "than", "too", "very"
])


class TextCleaner:
    """
    Cleans and preprocesses raw text for NLP tasks.

    Provides methods for lowercasing, punctuation removal, stop word
    filtering, tokenization, and custom pattern removal.
    """

    def __init__(self, remove_stopwords=True, lowercase=True):
        """
        Initialize the text cleaner.

        Parameters
        ----------
        remove_stopwords : bool
            Whether to remove common stop words.
        lowercase : bool
            Whether to convert text to lowercase.
        """
        self.remove_stopwords = remove_stopwords
        self.lowercase = lowercase
        logger.info(
            "Initializing TextCleaner (stopwords=%s, lowercase=%s)",
            remove_stopwords, lowercase
        )

    def clean(self, text):
        """
        Apply full cleaning pipeline to a text string.

        Pipeline: lowercase -> remove URLs -> remove punctuation ->
        tokenize -> remove stop words -> rejoin.

        Parameters
        ----------
        text : str
            Raw input text.

        Returns
        -------
        str
            Cleaned text string.

        Raises
        ------
        TypeError
            If input is not a string.
        """
        if not isinstance(text, str):
            logger.error("Expected string, got %s", type(text).__name__)
            raise TypeError("Input must be a string")

        # Apply lowercase conversion
        if self.lowercase:
            text = text.lower()

        # Remove URLs
        text = self.remove_urls(text)

        # Remove numbers
        text = self.remove_numbers(text)

        # Remove punctuation
        text = self.remove_punctuation(text)

        # Tokenize
        tokens = self.tokenize(text)

        # Remove stop words
        if self.remove_stopwords:
            tokens = self.filter_stopwords(tokens)

        # Remove short tokens (single characters)
        tokens = [t for t in tokens if len(t) > 1]

        cleaned = " ".join(tokens)
        logger.debug("Cleaned text: '%s' -> '%s'", text[:50], cleaned[:50])
        return cleaned

    def clean_batch(self, texts):
        """
        Clean a list of text strings.

        Parameters
        ----------
        texts : list of str
            List of raw text strings.

        Returns
        -------
        list of str
            List of cleaned text strings.
        """
        cleaned = [self.clean(text) for text in texts]
        logger.info("Cleaned batch of %d texts", len(texts))
        return cleaned

    def tokenize(self, text):
        """
        Split text into word tokens.

        Parameters
        ----------
        text : str
            Input text to tokenize.

        Returns
        -------
        list of str
            List of word tokens.
        """
        tokens = text.split()
        return tokens

    def remove_punctuation(self, text):
        """
        Remove all punctuation characters from text.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        str
            Text with punctuation removed.
        """
        translator = str.maketrans("", "", string.punctuation)
        return text.translate(translator)

    def remove_urls(self, text):
        """
        Remove URLs from text.

        Parameters
        ----------
        text : str
            Input text possibly containing URLs.

        Returns
        -------
        str
            Text with URLs removed.
        """
        url_pattern = re.compile(r"https?://\S+|www\.\S+")
        return url_pattern.sub("", text)

    def remove_numbers(self, text):
        """
        Remove numeric digits from text.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        str
            Text with digits removed.
        """
        return re.sub(r"\d+", "", text)

    def filter_stopwords(self, tokens):
        """
        Remove stop words from a token list.

        Parameters
        ----------
        tokens : list of str
            List of word tokens.

        Returns
        -------
        list of str
            Tokens with stop words removed.
        """
        filtered = [t for t in tokens if t not in STOP_WORDS]
        removed_count = len(tokens) - len(filtered)
        logger.debug("Removed %d stop words", removed_count)
        return filtered

    def get_vocabulary(self, texts):
        """
        Build a vocabulary from a collection of texts.

        Parameters
        ----------
        texts : list of str
            Collection of cleaned text strings.

        Returns
        -------
        dict
            Dictionary with 'vocabulary' (sorted unique tokens) and 'size'.
        """
        all_tokens = set()
        for text in texts:
            tokens = text.split()
            all_tokens.update(tokens)

        vocabulary = sorted(all_tokens)
        logger.info("Vocabulary built: %d unique tokens", len(vocabulary))
        return {
            "vocabulary": vocabulary,
            "size": len(vocabulary)
        }
