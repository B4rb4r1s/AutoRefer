"""
Baseline Keyword Extractors for Comparison

Available extractors:
- TfidfExtractor: TF-IDF based extraction
- BM25Extractor: BM25 (Okapi) based extraction
- RakeExtractor: RAKE algorithm
- YakeExtractor: YAKE algorithm
- TextRankExtractor: TextRank/gensim
- SpacyExtractor: spaCy NER + noun chunks
- KeyBERTExtractor: KeyBERT with sentence-transformers
- RuTermExtractExtractor: ruTermExtract for Russian terms
"""

from .base import BaseExtractor
from .tfidf_extractor import TfidfExtractor
from .bm25_extractor import BM25Extractor
from .rake_extractor import RakeExtractor
from .yake_extractor import YakeExtractor
from .textrank_extractor import TextRankExtractor
from .spacy_extractor import SpacyExtractor
from .keybert_extractor import KeyBERTExtractor
from .rutermextract_extractor import RuTermExtractExtractor

__all__ = [
    "BaseExtractor",
    "TfidfExtractor",
    "BM25Extractor",
    "RakeExtractor",
    "YakeExtractor",
    "TextRankExtractor",
    "SpacyExtractor",
    "KeyBERTExtractor",
    "RuTermExtractExtractor",
]


def get_all_extractors() -> dict:
    """
    Get all available baseline extractors.

    Returns:
        Dict mapping name -> extractor instance
    """
    extractors = {}

    try:
        extractors['tfidf'] = TfidfExtractor()
    except Exception:
        pass

    try:
        extractors['bm25'] = BM25Extractor()
    except Exception:
        pass

    try:
        extractors['rake'] = RakeExtractor()
    except Exception:
        pass

    try:
        extractors['yake'] = YakeExtractor()
    except Exception:
        pass

    try:
        extractors['textrank'] = TextRankExtractor()
    except Exception:
        pass

    try:
        extractors['spacy'] = SpacyExtractor()
    except Exception:
        pass

    try:
        extractors['keybert'] = KeyBERTExtractor()
    except Exception:
        pass

    try:
        extractors['rutermextract'] = RuTermExtractExtractor()
    except Exception:
        pass

    return extractors
