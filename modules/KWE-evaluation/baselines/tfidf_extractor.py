"""
TF-IDF based keyword extractor.

Supports two modes:
  1. Corpus mode (set_corpus called): IDF computed across the real corpus.
  2. Single-document mode (default): sentences used as pseudo-documents.
"""

import re
from pathlib import Path
from typing import List, Optional
from .base import BaseExtractor, ExtractedKeyword

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class TfidfExtractor(BaseExtractor):
    """
    TF-IDF based keyword extraction.

    When set_corpus() is called, the vectorizer is pre-fitted on the full corpus
    and IDF values are derived from real document frequencies.
    Otherwise, falls back to splitting a single document into sentences.
    """

    name = "tfidf"

    def __init__(
        self,
        ngram_range: tuple = (1, 3),
        max_features: int = 1000,
        min_df: int = 1
    ):
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for TfidfExtractor")

        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self._corpus_vectorizer = None

        # Russian stopwords
        self.stopwords = {
            'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
            'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за',
            'что', 'при', 'так', 'его', 'её', 'их', 'он', 'она', 'они', 'мы',
            'вы', 'я', 'ты', 'был', 'была', 'были', 'быть', 'есть', 'будет',
            'который', 'которая', 'которые', 'также', 'между', 'через', 'после',
            'до', 'над', 'под', 'только', 'более', 'менее', 'очень', 'уже',
            'ещё', 'когда', 'если', 'чтобы', 'хотя', 'всего', 'всех', 'все'
        }

    def is_available(self) -> bool:
        return SKLEARN_AVAILABLE

    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for Russian text."""
        tokens = re.findall(r'[а-яёa-z]+', text.lower())
        return [t for t in tokens if t not in self.stopwords and len(t) > 2]

    # ------------------------------------------------------------------
    # Corpus mode
    # ------------------------------------------------------------------
    def set_corpus(self, corpus_texts: List[str]):
        """Pre-fit TF-IDF vectorizer on the full document corpus."""
        self._corpus_vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            token_pattern=r'[а-яёa-z]{2,}',
            stop_words=list(self.stopwords),
            lowercase=True,
        )
        self._corpus_vectorizer.fit(corpus_texts)

    def save_corpus(self, path: str):
        """Save fitted vectorizer to disk."""
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._corpus_vectorizer, path)

    def load_corpus(self, path: str) -> bool:
        """Load fitted vectorizer from disk. Returns True on success."""
        import joblib
        path = Path(path)
        if not path.exists():
            return False
        self._corpus_vectorizer = joblib.load(path)
        return True

    def _extract_corpus(self, text: str, top_k: int) -> List[ExtractedKeyword]:
        """Extract using pre-fitted corpus vectorizer."""
        vec = self._corpus_vectorizer.transform([text])
        feature_names = self._corpus_vectorizer.get_feature_names_out()
        scores = vec.toarray()[0]
        indices = scores.argsort()[::-1]

        max_score = scores[indices[0]] if len(indices) > 0 and scores[indices[0]] > 0 else 1.0

        results = []
        for idx in indices:
            if len(results) >= top_k:
                break
            if scores[idx] <= 0:
                break
            kw = feature_names[idx]
            if len(kw) > 2 and not kw.isdigit():
                results.append(ExtractedKeyword(kw, float(scores[idx] / max_score)))
        return results

    # ------------------------------------------------------------------
    # Single-document mode (original)
    # ------------------------------------------------------------------
    def _extract_single(self, text: str, top_k: int) -> List[ExtractedKeyword]:
        """Extract by splitting text into sentences as pseudo-corpus."""
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

        if len(sentences) < 2:
            tokens = self._tokenize(text)
            freq = {}
            for t in tokens:
                freq[t] = freq.get(t, 0) + 1
            sorted_tokens = sorted(freq.items(), key=lambda x: -x[1])
            if not sorted_tokens:
                return []
            max_freq = sorted_tokens[0][1]
            return [
                ExtractedKeyword(t, float(f / max_freq))
                for t, f in sorted_tokens[:top_k]
            ]

        vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            token_pattern=r'[а-яёa-z]{2,}',
            stop_words=list(self.stopwords),
            lowercase=True,
        )

        try:
            tfidf_matrix = vectorizer.fit_transform(sentences)
        except ValueError:
            return []

        feature_names = vectorizer.get_feature_names_out()
        avg_tfidf = tfidf_matrix.mean(axis=0).A1
        indices = avg_tfidf.argsort()[::-1]
        max_score = avg_tfidf[indices[0]] if len(indices) > 0 else 1.0

        results = []
        for idx in indices:
            if len(results) >= top_k:
                break
            kw = feature_names[idx]
            if len(kw) > 2 and not kw.isdigit():
                score = avg_tfidf[idx] / max_score if max_score > 0 else 0.0
                results.append(ExtractedKeyword(kw, float(score)))
        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract(self, text: str, top_k: int = 10) -> List[str]:
        return [kw.keyword for kw in self.extract_with_scores(text, top_k)]

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        if not text.strip():
            return []
        if self._corpus_vectorizer is not None:
            return self._extract_corpus(text, top_k)
        return self._extract_single(text, top_k)
