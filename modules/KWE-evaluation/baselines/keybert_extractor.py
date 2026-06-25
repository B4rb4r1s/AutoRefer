"""
KeyBERT-based keyword extractor for Russian text.

Uses KeyBERT with a multilingual sentence-transformer model
to extract keywords via cosine similarity between document and candidate embeddings.
"""

from typing import List
from .base import BaseExtractor, ExtractedKeyword

try:
    from keybert import KeyBERT
    KEYBERT_AVAILABLE = True
except Exception:
    KEYBERT_AVAILABLE = False


class KeyBERTExtractor(BaseExtractor):
    """
    KeyBERT keyword extraction.

    Uses a sentence-transformer to embed the document and candidate n-grams,
    then selects candidates most similar to the document embedding.
    """

    name = "keybert"

    def __init__(
        self,
        model_name: str = "ai-forever/sbert_large_nlu_ru",
        keyphrase_ngram_range: tuple = (1, 3),
        use_mmr: bool = True,
        diversity: float = 0.5,
    ):
        """
        Initialize KeyBERT extractor.

        Args:
            model_name: Sentence-transformers model name.
                        Recommended for Russian:
                          - 'ai-forever/sbert_large_nlu_ru'
                          - 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
            keyphrase_ngram_range: N-gram range for candidate keyphrases
            use_mmr: Use Maximal Marginal Relevance for diversity
            diversity: MMR diversity parameter (0 = no diversity, 1 = max diversity)
        """
        if not KEYBERT_AVAILABLE:
            raise ImportError("keybert is required for KeyBERTExtractor")

        self.model_name = model_name
        self.keyphrase_ngram_range = keyphrase_ngram_range
        self.use_mmr = use_mmr
        self.diversity = diversity

        self.kw_model = KeyBERT(model=model_name)

        # Russian stopwords to filter out
        self.stopwords = {
            'и', 'в', 'на', 'с', 'по', 'для', 'к', 'у', 'о', 'от', 'из', 'как',
            'а', 'но', 'или', 'же', 'бы', 'ли', 'не', 'ни', 'то', 'это', 'за',
            'что', 'при', 'так', 'его', 'её', 'их', 'он', 'она', 'они', 'мы',
            'вы', 'я', 'ты', 'был', 'была', 'были', 'быть', 'есть', 'будет',
            'который', 'которая', 'которые', 'также', 'между', 'через', 'после',
            'до', 'над', 'под', 'только', 'более', 'менее', 'очень', 'уже',
            'ещё', 'когда', 'если', 'чтобы', 'хотя', 'всего', 'всех', 'все',
        }

    def is_available(self) -> bool:
        return KEYBERT_AVAILABLE

    def _filter_keyword(self, keyword: str) -> bool:
        """Check if keyword is valid (not a stopword, not too short)."""
        keyword = keyword.strip()
        if len(keyword) <= 2:
            return False
        # Filter if the keyword is purely a stopword
        words = keyword.lower().split()
        if all(w in self.stopwords for w in words):
            return False
        return True

    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """
        Extract keywords using KeyBERT.

        Args:
            text: Input text
            top_k: Number of keywords to return

        Returns:
            List of extracted keywords
        """
        if not text.strip():
            return []

        try:
            # Request more candidates to compensate for filtering
            n_candidates = top_k * 3

            if self.use_mmr:
                keywords = self.kw_model.extract_keywords(
                    text,
                    keyphrase_ngram_range=self.keyphrase_ngram_range,
                    stop_words=list(self.stopwords),
                    use_mmr=True,
                    diversity=self.diversity,
                    top_n=n_candidates,
                )
            else:
                keywords = self.kw_model.extract_keywords(
                    text,
                    keyphrase_ngram_range=self.keyphrase_ngram_range,
                    stop_words=list(self.stopwords),
                    top_n=n_candidates,
                )
        except Exception:
            return []

        # Filter and return top_k
        results = []
        for kw, score in keywords:
            if len(results) >= top_k:
                break
            if self._filter_keyword(kw):
                results.append(kw)

        return results

    def extract_with_scores(self, text: str, top_k: int = 10) -> List[ExtractedKeyword]:
        """Extract keywords with cosine similarity scores."""
        if not text.strip():
            return []

        try:
            n_candidates = top_k * 3

            if self.use_mmr:
                keywords = self.kw_model.extract_keywords(
                    text,
                    keyphrase_ngram_range=self.keyphrase_ngram_range,
                    stop_words=list(self.stopwords),
                    use_mmr=True,
                    diversity=self.diversity,
                    top_n=n_candidates,
                )
            else:
                keywords = self.kw_model.extract_keywords(
                    text,
                    keyphrase_ngram_range=self.keyphrase_ngram_range,
                    stop_words=list(self.stopwords),
                    top_n=n_candidates,
                )
        except Exception:
            return []

        results = []
        for kw, score in keywords:
            if len(results) >= top_k:
                break
            if self._filter_keyword(kw):
                results.append(ExtractedKeyword(kw, float(score)))

        return results
