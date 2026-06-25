"""
Fuzzy Matching for Keyword Evaluation

Supports multiple matching strategies:
- EXACT: Exact string match
- LEMMA: Match after lemmatization
- PARTIAL: Substring/phrase containment
- SEMANTIC: Embedding cosine similarity
"""

import re
from enum import Enum
from typing import List, Optional, Tuple, Set
from dataclasses import dataclass
import numpy as np

try:
    import pymorphy3
    PYMORPHY_AVAILABLE = True
except ImportError:
    PYMORPHY_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except Exception:
    SBERT_AVAILABLE = False


class MatchType(Enum):
    """Types of keyword matching"""
    EXACT = "exact"           # Exact string match (case-insensitive)
    LEMMA = "lemma"           # Match after lemmatization
    PARTIAL = "partial"       # One contains the other (phrase overlap)
    SEMANTIC = "semantic"     # Embedding similarity above threshold


@dataclass
class MatchResult:
    """Result of a matching operation"""
    matched: bool
    match_type: MatchType
    score: float = 1.0  # Confidence/similarity score
    predicted: str = ""
    gold: str = ""


class FuzzyMatcher:
    """
    Multi-strategy keyword matcher for evaluation.

    Supports:
    - Exact matching (case-insensitive)
    - Lemma-based matching (using pymorphy3)
    - Partial matching (phrase containment)
    - Semantic matching (using embeddings)
    """

    def __init__(
        self,
        use_lemmatization: bool = True,
        embedding_model: Optional[str] = None,
        semantic_threshold: float = 0.85,
        fasttext_model=None
    ):
        """
        Initialize FuzzyMatcher.

        Args:
            use_lemmatization: Enable lemma-based matching
            embedding_model: Path/name of sentence-transformer model (e.g., 'sbert')
            semantic_threshold: Cosine similarity threshold for semantic match
            fasttext_model: Pre-loaded FastText model for embeddings
        """
        self.semantic_threshold = semantic_threshold

        # Morphological analyzer
        self.morph = None
        if use_lemmatization and PYMORPHY_AVAILABLE:
            self.morph = pymorphy3.MorphAnalyzer()

        # Embedding model
        self.sbert_model = None
        self.fasttext_model = fasttext_model

        if embedding_model == 'sbert' and SBERT_AVAILABLE:
            self.sbert_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

        # Cache for lemmatized forms
        self._lemma_cache = {}
        self._embedding_cache = {}

    def lemmatize(self, text: str) -> str:
        """
        Lemmatize text (tokenize and get lemmas).

        Args:
            text: Input text

        Returns:
            Space-separated lemmas
        """
        if not self.morph:
            return text.lower()

        if text in self._lemma_cache:
            return self._lemma_cache[text]

        # Simple tokenization
        tokens = re.findall(r'[а-яёa-z]+', text.lower())

        lemmas = []
        for token in tokens:
            parsed = self.morph.parse(token)
            if parsed:
                lemmas.append(parsed[0].normal_form)
            else:
                lemmas.append(token)

        result = ' '.join(lemmas)
        self._lemma_cache[text] = result
        return result

    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        """
        Get embedding vector for text.

        Args:
            text: Input text

        Returns:
            Numpy array or None
        """
        if text in self._embedding_cache:
            return self._embedding_cache[text]

        embedding = None

        if self.sbert_model:
            embedding = self.sbert_model.encode(text, convert_to_numpy=True)
        elif self.fasttext_model:
            # Average word vectors for phrase
            tokens = text.lower().split()
            vectors = []
            for token in tokens:
                if token in self.fasttext_model:
                    vectors.append(self.fasttext_model[token])
            if vectors:
                embedding = np.mean(vectors, axis=0)

        if embedding is not None:
            self._embedding_cache[text] = embedding

        return embedding

    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        if vec1 is None or vec2 is None:
            return 0.0

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def match_exact(self, predicted: str, gold: str) -> bool:
        """Exact string match (case-insensitive)."""
        return predicted.lower().strip() == gold.lower().strip()

    def match_lemma(self, predicted: str, gold: str) -> bool:
        """Match after lemmatization."""
        pred_lemma = self.lemmatize(predicted)
        gold_lemma = self.lemmatize(gold)
        return pred_lemma == gold_lemma

    def match_partial(self, predicted: str, gold: str) -> bool:
        """
        Partial matching - one phrase contains the other.

        Examples:
            "машинное обучение" partially matches "методы машинного обучения"
            "нейронная сеть" partially matches "нейронная сеть"
        """
        pred_lower = predicted.lower().strip()
        gold_lower = gold.lower().strip()

        # Direct containment
        if pred_lower in gold_lower or gold_lower in pred_lower:
            return True

        # Lemma-based containment
        if self.morph:
            pred_lemma = self.lemmatize(predicted)
            gold_lemma = self.lemmatize(gold)

            if pred_lemma in gold_lemma or gold_lemma in pred_lemma:
                return True

        return False

    def match_semantic(self, predicted: str, gold: str) -> Tuple[bool, float]:
        """
        Semantic matching using embeddings.

        Returns:
            Tuple of (matched, similarity_score)
        """
        pred_emb = self.get_embedding(predicted)
        gold_emb = self.get_embedding(gold)

        if pred_emb is None or gold_emb is None:
            return False, 0.0

        similarity = self.cosine_similarity(pred_emb, gold_emb)
        return similarity >= self.semantic_threshold, similarity

    def match(
        self,
        predicted: str,
        gold: str,
        match_type: MatchType = MatchType.LEMMA
    ) -> MatchResult:
        """
        Match predicted keyword against gold keyword.

        Args:
            predicted: Extracted keyword
            gold: Reference/gold keyword
            match_type: Type of matching to use

        Returns:
            MatchResult with match status and details
        """
        if match_type == MatchType.EXACT:
            matched = self.match_exact(predicted, gold)
            return MatchResult(matched, match_type, 1.0 if matched else 0.0, predicted, gold)

        elif match_type == MatchType.LEMMA:
            matched = self.match_lemma(predicted, gold)
            return MatchResult(matched, match_type, 1.0 if matched else 0.0, predicted, gold)

        elif match_type == MatchType.PARTIAL:
            matched = self.match_partial(predicted, gold)
            return MatchResult(matched, match_type, 1.0 if matched else 0.0, predicted, gold)

        elif match_type == MatchType.SEMANTIC:
            matched, score = self.match_semantic(predicted, gold)
            return MatchResult(matched, match_type, score, predicted, gold)

        else:
            raise ValueError(f"Unknown match type: {match_type}")

    def find_matches(
        self,
        predicted: List[str],
        gold: List[str],
        match_type: MatchType = MatchType.LEMMA
    ) -> Tuple[Set[int], Set[int], List[MatchResult]]:
        """
        Find all matches between predicted and gold keywords.

        Args:
            predicted: List of extracted keywords
            gold: List of reference keywords
            match_type: Type of matching

        Returns:
            Tuple of:
            - Set of matched predicted indices
            - Set of matched gold indices
            - List of MatchResults for matched pairs
        """
        matched_pred = set()
        matched_gold = set()
        match_results = []

        for i, pred in enumerate(predicted):
            for j, g in enumerate(gold):
                if j in matched_gold:
                    continue  # Already matched

                result = self.match(pred, g, match_type)
                if result.matched:
                    matched_pred.add(i)
                    matched_gold.add(j)
                    match_results.append(result)
                    break  # Move to next predicted

        return matched_pred, matched_gold, match_results

    def best_match_score(
        self,
        keyword: str,
        candidates: List[str],
        match_type: MatchType = MatchType.SEMANTIC
    ) -> float:
        """
        Find best match score for keyword among candidates.

        Useful for semantic coverage evaluation.

        Args:
            keyword: Query keyword
            candidates: List of candidate strings to match against
            match_type: Type of matching

        Returns:
            Best matching score (0.0 - 1.0)
        """
        if not candidates:
            return 0.0

        best_score = 0.0

        for candidate in candidates:
            result = self.match(keyword, candidate, match_type)
            if result.score > best_score:
                best_score = result.score

            if best_score >= 1.0:
                break  # Can't get better

        return best_score


def create_matcher(
    embedding_type: str = 'fasttext',
    fasttext_model=None,
    semantic_threshold: float = 0.85
) -> FuzzyMatcher:
    """
    Factory function to create FuzzyMatcher.

    Args:
        embedding_type: 'fasttext' or 'sbert'
        fasttext_model: Pre-loaded FastText model (for fasttext type)
        semantic_threshold: Threshold for semantic matching

    Returns:
        Configured FuzzyMatcher
    """
    if embedding_type == 'sbert':
        return FuzzyMatcher(
            use_lemmatization=True,
            embedding_model='sbert',
            semantic_threshold=semantic_threshold
        )
    else:
        return FuzzyMatcher(
            use_lemmatization=True,
            embedding_model=None,
            fasttext_model=fasttext_model,
            semantic_threshold=semantic_threshold
        )
