"""
ruTermExtract-based keyword extractor for Russian text.

Uses the rutermextract library for Russian terminology extraction.
"""

from typing import List
from .base import BaseExtractor, ExtractedKeyword

try:
    from rutermextract import TermExtractor
    RUTERMEXTRACT_AVAILABLE = True
except ImportError:
    RUTERMEXTRACT_AVAILABLE = False


class RuTermExtractExtractor(BaseExtractor):
    """
    ruTermExtract keyword extraction.

    Uses morphological analysis and statistical methods
    specifically designed for Russian term extraction.
    """

    name = "rutermextract"

    def __init__(self):
        """Initialize ruTermExtract extractor."""
        if not RUTERMEXTRACT_AVAILABLE:
            raise ImportError("rutermextract is required for RuTermExtractExtractor")

        self.term_extractor = TermExtractor()

    def is_available(self) -> bool:
        return RUTERMEXTRACT_AVAILABLE

    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """
        Extract keywords using ruTermExtract.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of extracted keywords
        """
        if not text.strip():
            return []

        try:
            terms = self.term_extractor(text)
        except Exception:
            return []

        results = []
        for term in terms:
            if len(results) >= top_k:
                break
            kw = term.normalized
            if len(kw) > 2:
                results.append(kw)

        return results

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        """Extract keywords with scores from ruTermExtract."""
        if not text.strip():
            return []

        try:
            terms = self.term_extractor(text)
        except Exception:
            return []

        if not terms:
            return []

        # ruTermExtract returns terms sorted by relevance;
        # use count as a proxy score
        max_count = max((t.count for t in terms), default=1)

        results = []
        for term in terms:
            if len(results) >= top_k:
                break
            kw = term.normalized
            if len(kw) > 2:
                score = term.count / max_count if max_count > 0 else 0.0
                results.append(ExtractedKeyword(kw, float(score)))

        return results
