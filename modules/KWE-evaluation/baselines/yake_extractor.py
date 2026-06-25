"""
YAKE (Yet Another Keyword Extractor) based extractor
"""

from typing import List
from .base import BaseExtractor, ExtractedKeyword

try:
    import yake
    YAKE_AVAILABLE = True
except ImportError:
    YAKE_AVAILABLE = False


class YakeExtractor(BaseExtractor):
    """
    YAKE algorithm for keyword extraction.

    YAKE is an unsupervised, language-independent method.
    Lower scores = more important keywords.
    """

    name = "yake"

    def __init__(
        self,
        language: str = "ru",
        max_ngram_size: int = 3,
        deduplication_threshold: float = 0.9,
        window_size: int = 2
    ):
        """
        Initialize YAKE extractor.

        Args:
            language: Language code ('ru' for Russian)
            max_ngram_size: Maximum n-gram size
            deduplication_threshold: Threshold for deduplication
            window_size: Window size for feature calculation
        """
        if not YAKE_AVAILABLE:
            raise ImportError("yake is required for YakeExtractor")

        self.language = language
        self.max_ngram_size = max_ngram_size
        self.deduplication_threshold = deduplication_threshold
        self.window_size = window_size

        self.extractor = yake.KeywordExtractor(
            lan=language,
            n=max_ngram_size,
            dedupLim=deduplication_threshold,
            windowsSize=window_size,
            top=100  # Extract more, filter later
        )

    def is_available(self) -> bool:
        return YAKE_AVAILABLE

    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """
        Extract keywords using YAKE.

        Note: YAKE returns lower scores for more important keywords.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of extracted keywords
        """
        if not text.strip():
            return []

        try:
            keywords = self.extractor.extract_keywords(text)
        except Exception:
            return []

        # Keywords are already sorted by importance (lower score = better)
        results = []
        for kw, score in keywords:
            if len(results) >= top_k:
                break
            # Filter short keywords
            if len(kw) > 2:
                results.append(kw)

        return results

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        """
        Extract keywords with scores.

        Converts YAKE scores (lower = better) to normalized scores (higher = better).
        """
        if not text.strip():
            return []

        try:
            keywords = self.extractor.extract_keywords(text)
        except Exception:
            return []

        if not keywords:
            return []

        # YAKE: lower score = more important
        # First collect top_k keywords, then normalize within that subset
        # to avoid score compression when normalizing against all 100 candidates
        selected = []
        for kw, score in keywords:
            if len(selected) >= top_k:
                break
            if len(kw) > 2:
                selected.append((kw, score))

        if not selected:
            return []

        # Normalize within selected subset for better score spread
        min_score = min(s for _, s in selected)   # best (lowest YAKE)
        max_score = max(s for _, s in selected)   # worst in subset
        score_range = max_score - min_score

        results = []
        for kw, score in selected:
            if score_range > 0:
                # Map: min_score (best) → 1.0, max_score (worst in set) → ~0.0
                normalized = 1.0 - (score - min_score) / score_range
            else:
                # All scores equal — everything gets top rank
                normalized = 1.0
            results.append(ExtractedKeyword(kw, float(max(normalized, 0.01))))

        return results
