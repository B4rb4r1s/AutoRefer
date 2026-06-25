"""
BM25-based keyword extractor.

Computes BM25 term importance scores using a document corpus for IDF.
When no corpus is provided, falls back to single-document TF-based extraction.
"""

import re
import math
from pathlib import Path
from typing import List
from .base import BaseExtractor, ExtractedKeyword


class BM25Extractor(BaseExtractor):
    """
    BM25 (Okapi BM25) keyword extraction.

    For each term in a document, computes:
        score = IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))

    Requires set_corpus() to be called first for meaningful IDF scores.
    Without corpus, falls back to raw term frequency.
    """

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75, ngram_range: tuple = (1, 3)):
        self.k1 = k1
        self.b = b
        self.ngram_range = ngram_range
        self.idf = {}
        self.avgdl = 0
        self.corpus_size = 0
        self._corpus_fitted = False

        self.stopwords = {
            'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
            'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за',
            'что', 'при', 'так', 'его', 'её', 'их', 'он', 'она', 'они', 'мы',
            'вы', 'я', 'ты', 'был', 'была', 'были', 'быть', 'есть', 'будет',
            'который', 'которая', 'которые', 'также', 'между', 'через', 'после',
            'до', 'над', 'под', 'только', 'более', 'менее', 'очень', 'уже',
            'ещё', 'когда', 'если', 'чтобы', 'хотя', 'всего', 'всех', 'все',
        }

    def _tokenize_unigrams(self, text: str) -> List[str]:
        """Tokenize Russian/English text into unigrams, filter stopwords."""
        tokens = re.findall(r'[а-яёa-z]+', text.lower())
        return [t for t in tokens if t not in self.stopwords and len(t) > 2]

    def _make_ngrams(self, unigrams: List[str]) -> List[str]:
        """Generate n-grams from a list of unigrams according to ngram_range."""
        result = []
        min_n, max_n = self.ngram_range
        for n in range(min_n, max_n + 1):
            if n == 1:
                result.extend(unigrams)
            else:
                for i in range(len(unigrams) - n + 1):
                    result.append(' '.join(unigrams[i:i + n]))
        return result

    def set_corpus(self, corpus_texts: List[str]):
        """Compute IDF and average document length from corpus.

        avgdl is based on unigram counts (base tokens), while IDF is
        computed over the full n-gram vocabulary for consistent scoring.
        """
        tokenized_uni = [self._tokenize_unigrams(text) for text in corpus_texts]
        self.corpus_size = len(tokenized_uni)
        # avgdl based on unigram counts for correct length normalization
        total_len = sum(len(doc) for doc in tokenized_uni)
        self.avgdl = total_len / self.corpus_size if self.corpus_size > 0 else 0

        # IDF computed over n-grams
        df = {}
        for uni_doc in tokenized_uni:
            ngrams = self._make_ngrams(uni_doc)
            for term in set(ngrams):
                df[term] = df.get(term, 0) + 1

        self.idf = {}
        for term, freq in df.items():
            self.idf[term] = math.log(
                (self.corpus_size - freq + 0.5) / (freq + 0.5) + 1
            )

        self._corpus_fitted = True

    def save_corpus(self, path: str):
        """Save corpus stats (IDF, avgdl, corpus_size) to disk."""
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "idf": self.idf,
            "avgdl": self.avgdl,
            "corpus_size": self.corpus_size,
        }, path)

    def load_corpus(self, path: str) -> bool:
        """Load corpus stats from disk. Returns True on success."""
        import joblib
        path = Path(path)
        if not path.exists():
            return False
        data = joblib.load(path)
        self.idf = data["idf"]
        self.avgdl = data["avgdl"]
        self.corpus_size = data["corpus_size"]
        self._corpus_fitted = True
        return True

    def _score_terms(self, text: str) -> dict:
        """Compute BM25 score for each unique n-gram term in the document.

        Document length (doc_len) is based on unigrams for correct BM25
        length normalization, while term frequencies are computed over n-grams.
        """
        unigrams = self._tokenize_unigrams(text)
        if not unigrams:
            return {}

        ngrams = self._make_ngrams(unigrams)
        tf = {}
        for t in ngrams:
            tf[t] = tf.get(t, 0) + 1

        # Use unigram count for length normalization (consistent with avgdl)
        doc_len = len(unigrams)
        scores = {}

        if self._corpus_fitted and self.avgdl > 0:
            for term, freq in tf.items():
                idf = self.idf.get(term, 0)
                tf_norm = (freq * (self.k1 + 1)) / (
                    freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                )
                scores[term] = idf * tf_norm
        else:
            for term, freq in tf.items():
                scores[term] = freq

        return scores

    def extract(self, text: str, top_k: int = 10) -> List[str]:
        scores = self._score_terms(text)
        sorted_terms = sorted(scores.items(), key=lambda x: -x[1])
        return [t for t, s in sorted_terms[:top_k] if s > 0]

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        scores = self._score_terms(text)
        sorted_terms = sorted(scores.items(), key=lambda x: -x[1])

        if not sorted_terms:
            return []

        max_score = sorted_terms[0][1] if sorted_terms[0][1] > 0 else 1.0

        results = []
        for term, score in sorted_terms:
            if len(results) >= top_k:
                break
            if score > 0:
                results.append(ExtractedKeyword(term, score / max_score))

        return results
