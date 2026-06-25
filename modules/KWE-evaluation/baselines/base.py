"""
Base class for keyword extractors
"""

from abc import ABC, abstractmethod
from typing import List, Tuple
from dataclasses import dataclass


@dataclass
class ExtractedKeyword:
    """Extracted keyword with score"""
    keyword: str
    score: float = 0.0


class BaseExtractor(ABC):
    """
    Abstract base class for keyword extractors.

    All baseline extractors inherit from this class.
    """

    name: str = "base"

    @abstractmethod
    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """
        Extract keywords from text.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of extracted keywords (strings)
        """
        pass

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        """
        Extract keywords with scores.

        Default implementation calls extract() and assigns uniform scores.
        Override in subclasses for actual scores.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of ExtractedKeyword with scores
        """
        keywords = self.extract(text, top_k)
        return [ExtractedKeyword(kw, 1.0 - i / len(keywords))
                for i, kw in enumerate(keywords)]

    def is_available(self) -> bool:
        """
        Check if this extractor is available (dependencies installed).

        Returns:
            True if usable
        """
        return True

    def __repr__(self):
        return f"{self.__class__.__name__}()"
