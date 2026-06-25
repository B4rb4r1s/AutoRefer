"""
TextRank based keyword extractor
"""

import re
from typing import List
from .base import BaseExtractor, ExtractedKeyword

# Try multiple TextRank implementations
GENSIM_AVAILABLE = False
SUMMA_AVAILABLE = False

try:
    from gensim.summarization import keywords as gensim_keywords
    GENSIM_AVAILABLE = True
except ImportError:
    pass

try:
    from summa import keywords as summa_keywords
    SUMMA_AVAILABLE = True
except ImportError:
    pass


class TextRankExtractor(BaseExtractor):
    """
    TextRank algorithm for keyword extraction.

    Uses gensim or summa implementation (whichever is available).
    Falls back to simple co-occurrence based PageRank if neither is available.
    """

    name = "textrank"

    def __init__(self, window_size: int = 5, use_lemmatization: bool = False):
        """
        Initialize TextRank extractor.

        Args:
            window_size: Co-occurrence window size
            use_lemmatization: Whether to lemmatize (for fallback)
        """
        self.window_size = window_size
        self.use_lemmatization = use_lemmatization

        # Determine which backend to use
        self.backend = None
        if GENSIM_AVAILABLE:
            self.backend = 'gensim'
        elif SUMMA_AVAILABLE:
            self.backend = 'summa'
        else:
            self.backend = 'fallback'

    def is_available(self) -> bool:
        return True  # Fallback always works

    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """
        Extract keywords using TextRank.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of extracted keywords
        """
        return [kw.keyword for kw in self.extract_with_scores(text, top_k)]

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        """Extract keywords with real algorithm scores."""
        if not text.strip():
            return []

        if self.backend == 'gensim':
            return self._extract_gensim(text, top_k)
        elif self.backend == 'summa':
            return self._extract_summa(text, top_k)
        return self._extract_fallback(text, top_k)

    def _extract_gensim(self, text: str, top_k: int) -> List[ExtractedKeyword]:
        """Extract using gensim's TextRank (returns real scores)."""
        try:
            result = gensim_keywords(text, words=top_k, scores=True, lemmatize=False)
            if not result:
                return self._extract_fallback(text, top_k)

            filtered = [(kw, s) for kw, s in result if len(kw) > 2][:top_k]
            if not filtered:
                return self._extract_fallback(text, top_k)

            max_s = max(s for _, s in filtered)
            return [
                ExtractedKeyword(kw, float(s / max_s) if max_s > 0 else 0.0)
                for kw, s in filtered
            ]
        except Exception:
            return self._extract_fallback(text, top_k)

    def _extract_summa(self, text: str, top_k: int) -> List[ExtractedKeyword]:
        """Extract using summa's TextRank (returns real scores)."""
        try:
            result = summa_keywords(text, words=top_k, scores=True)
            if not result:
                return self._extract_fallback(text, top_k)

            filtered = [(kw, s) for kw, s in result if len(kw) > 2][:top_k]
            if not filtered:
                return self._extract_fallback(text, top_k)

            max_s = max(s for _, s in filtered)
            return [
                ExtractedKeyword(kw, float(s / max_s) if max_s > 0 else 0.0)
                for kw, s in filtered
            ]
        except Exception:
            return self._extract_fallback(text, top_k)

    def _extract_fallback(self, text: str, top_k: int) -> List[ExtractedKeyword]:
        """
        Fallback TextRank implementation using simple PageRank.

        Returns real PageRank scores normalized to [0, 1].
        Based on co-occurrence graph within window.
        """
        import numpy as np

        # Tokenize
        tokens = re.findall(r'[а-яёa-z]+', text.lower())

        # Filter stopwords
        stopwords = {
            'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
            'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за',
            'что', 'при', 'так', 'его', 'её', 'их', 'он', 'она', 'они', 'мы'
        }

        filtered = [t for t in tokens if t not in stopwords and len(t) > 2]

        if len(filtered) < 3:
            # Not enough tokens — fallback to frequency
            freq = {}
            for t in filtered:
                freq[t] = freq.get(t, 0) + 1
            sorted_tokens = sorted(freq.items(), key=lambda x: -x[1])
            top = sorted_tokens[:top_k]
            if not top:
                return []
            max_f = top[0][1]
            return [ExtractedKeyword(t, float(f / max_f)) for t, f in top]

        # Build vocabulary
        vocab = list(set(filtered))
        word2idx = {w: i for i, w in enumerate(vocab)}
        n = len(vocab)

        # Build co-occurrence matrix
        cooccur = np.zeros((n, n))
        for i, token in enumerate(filtered):
            for j in range(max(0, i - self.window_size), min(len(filtered), i + self.window_size + 1)):
                if i != j:
                    idx_i = word2idx[token]
                    idx_j = word2idx[filtered[j]]
                    cooccur[idx_i, idx_j] += 1

        # Normalize to transition matrix
        row_sums = cooccur.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        transition = cooccur / row_sums

        # Power iteration for PageRank
        damping = 0.85
        scores = np.ones(n) / n

        for _ in range(50):
            new_scores = (1 - damping) / n + damping * transition.T @ scores
            if np.abs(new_scores - scores).sum() < 1e-6:
                break
            scores = new_scores

        # Get top keywords with real PageRank scores, normalized by max
        indices = scores.argsort()[::-1][:top_k]
        max_score = scores[indices[0]] if len(indices) > 0 and scores[indices[0]] > 0 else 1.0

        return [
            ExtractedKeyword(vocab[i], float(scores[i] / max_score))
            for i in indices
        ]
