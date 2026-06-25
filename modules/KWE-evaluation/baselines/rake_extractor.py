"""
RAKE (Rapid Automatic Keyword Extraction) based extractor
"""

from typing import List
from .base import BaseExtractor, ExtractedKeyword

try:
    from rake_nltk import Rake
    RAKE_AVAILABLE = True
except ImportError:
    RAKE_AVAILABLE = False


class RakeExtractor(BaseExtractor):
    """
    RAKE algorithm for keyword extraction.

    Uses rake-nltk library with Russian language support.
    """

    name = "rake"

    def __init__(self, min_length: int = 1, max_length: int = 4):
        """
        Initialize RAKE extractor.

        Args:
            min_length: Minimum phrase length in words
            max_length: Maximum phrase length in words
        """
        if not RAKE_AVAILABLE:
            raise ImportError("rake-nltk is required for RakeExtractor")

        self.min_length = min_length
        self.max_length = max_length

        # Russian stopwords for RAKE
        self.stopwords = [
            'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
            'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за',
            'что', 'при', 'так', 'его', 'её', 'их', 'он', 'она', 'они', 'мы',
            'вы', 'я', 'ты', 'был', 'была', 'были', 'быть', 'есть', 'будет',
            'который', 'которая', 'которые', 'также', 'между', 'через', 'после',
            'до', 'над', 'под', 'только', 'более', 'менее', 'очень', 'уже',
            'ещё', 'когда', 'если', 'чтобы', 'хотя', 'всего', 'всех', 'все',
            'этот', 'эта', 'эти', 'того', 'той', 'тех', 'такой', 'такая', 'такие',
            'свой', 'своя', 'свои', 'наш', 'наша', 'наши', 'ваш', 'ваша', 'ваши'
        ]

        self.rake = Rake(
            stopwords=self.stopwords,
            min_length=min_length,
            max_length=max_length
        )

    def is_available(self) -> bool:
        return RAKE_AVAILABLE

    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """
        Extract keywords using RAKE.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of extracted keywords
        """
        if not text.strip():
            return []

        self.rake.extract_keywords_from_text(text)
        ranked = self.rake.get_ranked_phrases()

        # Filter and return top-k
        keywords = []
        for phrase in ranked:
            if len(keywords) >= top_k:
                break
            # Filter out very short or numeric phrases
            if len(phrase) > 2 and not phrase.replace(' ', '').isdigit():
                keywords.append(phrase)

        return keywords

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        """Extract keywords with RAKE scores."""
        if not text.strip():
            return []

        self.rake.extract_keywords_from_text(text)
        ranked_with_scores = self.rake.get_ranked_phrases_with_scores()

        results = []
        max_score = ranked_with_scores[0][0] if ranked_with_scores else 1.0

        for score, phrase in ranked_with_scores:
            if len(results) >= top_k:
                break
            if len(phrase) > 2 and not phrase.replace(' ', '').isdigit():
                normalized_score = score / max_score if max_score > 0 else 0.0
                results.append(ExtractedKeyword(phrase, float(normalized_score)))

        return results
