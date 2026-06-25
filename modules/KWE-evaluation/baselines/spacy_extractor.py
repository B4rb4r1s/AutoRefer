"""
SpaCy-based keyword extractor for Russian text.

Uses spaCy NER and noun chunk extraction to identify keywords.
"""

from typing import List
from collections import Counter
from .base import BaseExtractor, ExtractedKeyword

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False


class SpacyExtractor(BaseExtractor):
    """
    SpaCy-based keyword extraction.

    Extracts keywords from Russian text using:
    - Named Entity Recognition (NER)
    - Noun chunks (noun phrases)
    - Frequency-based ranking of content nouns/adjectives
    """

    name = "spacy"

    def __init__(self, model_name: str = "ru_core_news_sm"):
        """
        Initialize SpaCy extractor.

        Args:
            model_name: spaCy model name (e.g. 'ru_core_news_sm', 'ru_core_news_md')
        """
        if not SPACY_AVAILABLE:
            raise ImportError("spacy is required for SpacyExtractor")

        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            raise ImportError(
                f"spaCy model '{model_name}' not found. "
                f"Install with: python -m spacy download {model_name}"
            )

        # POS tags to consider as candidate keywords
        self.keyword_pos = {"NOUN", "PROPN", "ADJ"}

        # Russian stopwords
        self.stopwords = {
            'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
            'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за',
            'что', 'при', 'так', 'его', 'её', 'их', 'он', 'она', 'они', 'мы',
            'вы', 'я', 'ты', 'был', 'была', 'были', 'быть', 'есть', 'будет',
            'который', 'которая', 'которые', 'также', 'между', 'через', 'после',
            'до', 'над', 'под', 'только', 'более', 'менее', 'очень', 'уже',
            'ещё', 'когда', 'если', 'чтобы', 'хотя', 'всего', 'всех', 'все',
            'этот', 'эта', 'эти', 'того', 'той', 'тех', 'такой', 'такая', 'такие',
            'свой', 'своя', 'свои', 'наш', 'наша', 'наши', 'ваш', 'ваша', 'ваши',
            'весь', 'вся', 'всё', 'каждый', 'другой', 'другая', 'другие',
        }

    def is_available(self) -> bool:
        return SPACY_AVAILABLE

    def _is_valid_candidate(self, text: str) -> bool:
        """Check if a candidate keyword is valid."""
        text = text.strip()
        if len(text) <= 2:
            return False
        if text.lower() in self.stopwords:
            return False
        if text.replace(' ', '').isdigit():
            return False
        return True

    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """
        Extract keywords using spaCy.

        Combines named entities, noun chunks, and frequent content words.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of extracted keywords
        """
        if not text.strip():
            return []

        doc = self.nlp(text)

        candidates = Counter()

        # 1. Named entities (highest weight)
        for ent in doc.ents:
            ent_text = ent.text.strip()
            if self._is_valid_candidate(ent_text):
                candidates[ent_text] += 3

        # 2. Noun chunks (medium weight)
        try:
            for chunk in doc.noun_chunks:
                chunk_text = chunk.root.text.strip()
                # Use the full chunk if short enough, otherwise just the root
                if len(chunk) <= 3:
                    chunk_text = chunk.text.strip()
                else:
                    chunk_text = chunk.root.text.strip()

                if self._is_valid_candidate(chunk_text):
                    candidates[chunk_text] += 2
        except NotImplementedError:
            # noun_chunks may not be available for all models
            pass

        # 3. Content words by POS (nouns, proper nouns, adjectives)
        for token in doc:
            if token.pos_ in self.keyword_pos and self._is_valid_candidate(token.text):
                # Use lemma for grouping, but keep the most frequent surface form
                candidates[token.text] += 1

        if not candidates:
            return []

        # Sort by score, return top_k
        sorted_candidates = candidates.most_common(top_k)
        return [kw for kw, _ in sorted_candidates]

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        """Extract keywords with normalized scores."""
        if not text.strip():
            return []

        doc = self.nlp(text)
        candidates = Counter()

        for ent in doc.ents:
            ent_text = ent.text.strip()
            if self._is_valid_candidate(ent_text):
                candidates[ent_text] += 3

        try:
            for chunk in doc.noun_chunks:
                chunk_text = chunk.text.strip() if len(chunk) <= 3 else chunk.root.text.strip()
                if self._is_valid_candidate(chunk_text):
                    candidates[chunk_text] += 2
        except NotImplementedError:
            pass

        for token in doc:
            if token.pos_ in self.keyword_pos and self._is_valid_candidate(token.text):
                candidates[token.text] += 1

        if not candidates:
            return []

        sorted_candidates = candidates.most_common(top_k)
        max_score = sorted_candidates[0][1] if sorted_candidates else 1

        return [
            ExtractedKeyword(kw, float(score / max_score))
            for kw, score in sorted_candidates
        ]
