"""
Semantic Coverage Evaluation

Evaluates how well extracted keywords cover the semantic content of:
- Abstract/summary (primary metric)
- Full document text

Uses embeddings (FastText or Sentence-Transformers) to compute semantic similarity.
"""

import re
from typing import List, Optional, Dict, Tuple
from dataclasses import dataclass
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    SBERT_AVAILABLE = True
except Exception:
    SBERT_AVAILABLE = False

try:
    import razdel
    RAZDEL_AVAILABLE = True
except ImportError:
    RAZDEL_AVAILABLE = False


@dataclass
class CoverageResult:
    """Result of coverage evaluation"""
    coverage_score: float  # 0.0 - 1.0
    num_sentences: int
    num_keywords: int
    sentence_scores: List[float]  # Coverage per sentence
    avg_similarity: float  # Average best similarity
    covered_sentences: int  # Sentences with coverage > threshold


class SemanticCoverageEvaluator:
    """
    Evaluates semantic coverage of keywords.

    The idea: good keywords should "cover" the main concepts of the abstract.
    For each sentence in abstract, we find the best matching keyword.
    High coverage = keywords represent the document well.

    Поддерживаемые бэкенды (embedding_type):
        'fasttext'  — gensim FastText (нужен fasttext_model или fasttext_path)
        'sbert'     — sentence-transformers произвольная модель
        'sbert_ru'  — ai-forever/sbert_large_nlu_ru  (рекомендуется для русского)
        'mbert'     — bert-base-multilingual-cased   (лёгкий многоязычный)
        'tfidf'     — TF-IDF sklearn (лексический fallback, не нужна модель)

    Любой из SBERT-вариантов поддерживает cache_dir для хранения
    HuggingFace-моделей в директории проекта (не в ~/.cache).
    """

    def __init__(
        self,
        embedding_type: str = 'fasttext',
        fasttext_model=None,
        fasttext_path: Optional[str] = None,
        sbert_model_name: str = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        coverage_threshold: float = 0.5,
        embed_model=None,        # готовый EmbeddingModel из embeddings.py
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize evaluator.

        Args:
            embedding_type:  Бэкенд: 'fasttext'|'sbert'|'sbert_ru'|'mbert'|'tfidf'
            fasttext_model:  Загруженная gensim-модель (для совместимости с runner.py)
            fasttext_path:   Путь к .bin/.vec файлу FastText
            sbert_model_name: HF-идентификатор для embedding_type='sbert'
            coverage_threshold: Порог «покрытого» предложения (0–1)
            embed_model:     Готовый EmbeddingModel из embeddings.py (приоритет)
            cache_dir:       Директория для кеша HF-моделей (None → ~/.cache/huggingface)
        """
        self.embedding_type = embedding_type
        self.coverage_threshold = coverage_threshold

        # Если передан готовый EmbeddingModel — используем его напрямую
        if embed_model is not None:
            self._embed_model = embed_model
            self._use_embed_model = True
        else:
            self._use_embed_model = False
            self._embed_model = None
            self._init_legacy(
                embedding_type, fasttext_model, fasttext_path,
                sbert_model_name, cache_dir,
            )

        # Cache for embeddings
        self._embedding_cache: Dict[str, np.ndarray] = {}

    def _init_legacy(
        self,
        embedding_type: str,
        fasttext_model,
        fasttext_path: Optional[str],
        sbert_model_name: str,
        cache_dir: Optional[str],
    ):
        """Инициализация через embeddings.py (поддержка старого API runner.py)."""
        from embeddings import load_model, FastTextModel

        self.fasttext_model = fasttext_model   # для совместимости с get_embedding()
        self.sbert_model = None

        # Пробуем загрузить через новый слой embeddings.py
        try:
            if embedding_type == 'fasttext':
                if fasttext_path:
                    self._embed_model = load_model('fasttext', fasttext_path=fasttext_path,
                                                   cache_dir=cache_dir)
                    self._use_embed_model = True
                elif fasttext_model is not None:
                    # legacy: передана уже загруженная gensim-модель
                    model = FastTextModel.__new__(FastTextModel)
                    model._kv = fasttext_model.wv if hasattr(fasttext_model, 'wv') else fasttext_model
                    model._dim = model._kv.vector_size
                    self._embed_model = model
                    self._use_embed_model = True
                else:
                    self._use_embed_model = False

            elif embedding_type in ('sbert', 'sbert_ru', 'mbert'):
                resolved_name = sbert_model_name if embedding_type == 'sbert' else None
                self._embed_model = load_model(embedding_type,
                                               model_name=resolved_name,
                                               cache_dir=cache_dir)
                self._use_embed_model = True

            elif embedding_type == 'tfidf':
                self._embed_model = load_model('tfidf', cache_dir=cache_dir)
                self._use_embed_model = True

            else:
                self._use_embed_model = False

        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                "Не удалось загрузить embedding модель (%s): %s. "
                "Coverage-метрики будут 0.0.",
                embedding_type, exc,
            )
            self._use_embed_model = False

    def split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences.

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        if RAZDEL_AVAILABLE:
            return [s.text for s in razdel.sentenize(text)]

        # Fallback: simple regex-based splitting
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if s.strip()]

    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        """
        Get embedding vector for text.

        Если инициализирован EmbeddingModel (новый API) — делегирует ему.
        Иначе — legacy-путь (gensim/sbert напрямую, для совместимости).

        Args:
            text: Input text

        Returns:
            Numpy array or None
        """
        if text in self._embedding_cache:
            return self._embedding_cache[text]

        embedding = None

        if self._use_embed_model and self._embed_model is not None:
            embedding = self._embed_model.embed_one(text)
        elif getattr(self, 'sbert_model', None):
            embedding = self.sbert_model.encode(text, convert_to_numpy=True)
        elif getattr(self, 'fasttext_model', None):
            tokens = text.lower().split()
            vectors = []
            for token in tokens:
                if hasattr(self.fasttext_model, 'wv'):
                    if token in self.fasttext_model.wv:
                        vectors.append(self.fasttext_model.wv[token])
                elif hasattr(self.fasttext_model, '__contains__'):
                    if token in self.fasttext_model:
                        vectors.append(self.fasttext_model[token])
            if vectors:
                embedding = np.mean(vectors, axis=0)

        if embedding is not None:
            self._embedding_cache[text] = embedding

        return embedding

    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity."""
        if vec1 is None or vec2 is None:
            return 0.0

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def abstract_coverage(
        self,
        keywords: List[str],
        abstract: str,
        return_details: bool = False
    ) -> float | Tuple[float, CoverageResult]:
        """
        Compute how well keywords cover the abstract.

        For each sentence in abstract:
        1. Compute embedding
        2. Find max similarity with any keyword
        3. Average across sentences = coverage score

        Args:
            keywords: List of extracted keywords
            abstract: Abstract/summary text
            return_details: Return detailed CoverageResult

        Returns:
            Coverage score (0.0 - 1.0), optionally with details
        """
        if not keywords or not abstract:
            if return_details:
                return 0.0, CoverageResult(0.0, 0, len(keywords), [], 0.0, 0)
            return 0.0

        sentences = self.split_sentences(abstract)
        if not sentences:
            if return_details:
                return 0.0, CoverageResult(0.0, 0, len(keywords), [], 0.0, 0)
            return 0.0

        # Get keyword embeddings
        keyword_embeddings = []
        for kw in keywords:
            emb = self.get_embedding(kw)
            if emb is not None:
                keyword_embeddings.append(emb)

        if not keyword_embeddings:
            if return_details:
                return 0.0, CoverageResult(0.0, len(sentences), len(keywords), [], 0.0, 0)
            return 0.0

        # Compute coverage for each sentence
        sentence_scores = []
        for sent in sentences:
            sent_emb = self.get_embedding(sent)
            if sent_emb is None:
                sentence_scores.append(0.0)
                continue

            # Find best matching keyword
            best_sim = 0.0
            for kw_emb in keyword_embeddings:
                sim = self.cosine_similarity(sent_emb, kw_emb)
                if sim > best_sim:
                    best_sim = sim

            sentence_scores.append(best_sim)

        # Aggregate
        coverage_score = float(np.mean(sentence_scores))
        covered_count = sum(1 for s in sentence_scores if s >= self.coverage_threshold)

        if return_details:
            result = CoverageResult(
                coverage_score=coverage_score,
                num_sentences=len(sentences),
                num_keywords=len(keywords),
                sentence_scores=sentence_scores,
                avg_similarity=coverage_score,
                covered_sentences=covered_count
            )
            return coverage_score, result

        return coverage_score

    def keyword_relevance(
        self,
        keywords: List[str],
        text: str,
        sample_sentences: int = 20
    ) -> float:
        """
        Compute average relevance of keywords to full text.

        Samples sentences from text and measures average similarity
        between keywords and text content.

        Args:
            keywords: List of extracted keywords
            text: Full document text
            sample_sentences: Number of sentences to sample

        Returns:
            Relevance score (0.0 - 1.0)
        """
        if not keywords or not text:
            return 0.0

        sentences = self.split_sentences(text)
        if not sentences:
            return 0.0

        # Sample sentences if too many
        if len(sentences) > sample_sentences:
            # Sample evenly across document
            indices = np.linspace(0, len(sentences) - 1, sample_sentences, dtype=int)
            sentences = [sentences[i] for i in indices]

        # Get keyword embeddings
        keyword_embeddings = []
        for kw in keywords:
            emb = self.get_embedding(kw)
            if emb is not None:
                keyword_embeddings.append(emb)

        if not keyword_embeddings:
            return 0.0

        # Average embedding of keywords
        avg_kw_emb = np.mean(keyword_embeddings, axis=0)

        # Compute similarity with sampled sentences
        similarities = []
        for sent in sentences:
            sent_emb = self.get_embedding(sent)
            if sent_emb is not None:
                sim = self.cosine_similarity(avg_kw_emb, sent_emb)
                similarities.append(sim)

        if not similarities:
            return 0.0

        return float(np.mean(similarities))

    def keyword_diversity(self, keywords: List[str]) -> float:
        """
        Compute diversity of keywords (how different they are from each other).

        Low diversity = redundant keywords
        High diversity = keywords cover different aspects

        Args:
            keywords: List of keywords

        Returns:
            Diversity score (0.0 - 1.0)
        """
        if len(keywords) < 2:
            return 1.0  # Single keyword is maximally diverse

        embeddings = []
        for kw in keywords:
            emb = self.get_embedding(kw)
            if emb is not None:
                embeddings.append(emb)

        if len(embeddings) < 2:
            return 1.0

        # Compute pairwise similarities
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = self.cosine_similarity(embeddings[i], embeddings[j])
                similarities.append(sim)

        # Diversity = 1 - average similarity
        avg_sim = np.mean(similarities)
        return float(1.0 - avg_sim)

    def evaluate_document(
        self,
        keywords: List[str],
        abstract: str,
        full_text: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Full semantic evaluation for a document.

        Args:
            keywords: List of extracted keywords
            abstract: Document abstract
            full_text: Full document text (optional)

        Returns:
            Dict with all semantic metrics
        """
        results = {}

        # Abstract coverage (primary metric)
        coverage, details = self.abstract_coverage(keywords, abstract, return_details=True)
        results['abstract_coverage'] = coverage
        results['sentences_covered'] = details.covered_sentences
        results['total_sentences'] = details.num_sentences
        results['coverage_ratio'] = (
            details.covered_sentences / details.num_sentences
            if details.num_sentences > 0 else 0.0
        )

        # Keyword diversity
        results['keyword_diversity'] = self.keyword_diversity(keywords)

        # Text relevance (if full text provided)
        if full_text:
            results['text_relevance'] = self.keyword_relevance(keywords, full_text)

        return results


def create_coverage_evaluator(
    embedding_type: str = 'fasttext',
    fasttext_model=None,
    coverage_threshold: float = 0.5
) -> SemanticCoverageEvaluator:
    """
    Factory function to create SemanticCoverageEvaluator.

    Args:
        embedding_type: 'fasttext' or 'sbert'
        fasttext_model: Pre-loaded FastText model
        coverage_threshold: Threshold for covered sentence

    Returns:
        Configured evaluator
    """
    return SemanticCoverageEvaluator(
        embedding_type=embedding_type,
        fasttext_model=fasttext_model,
        coverage_threshold=coverage_threshold
    )
