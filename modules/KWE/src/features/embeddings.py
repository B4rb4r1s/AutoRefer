"""
Эмбеддинги для семантического слияния терминов (опциональный компонент).

Два бэкенда, выбор — `ExtractionConfig.embedding_backend` (при запуске):
- 'fasttext'     — модель cc.ru.300.bin (`embedding_model_path`); вектор фразы
                   = среднее векторов токенов (лемма, при неудаче — форма);
- 'transformers' — русскоязычный BERT (`embedding_model_name`, напр.
                   cointegrated/rubert-tiny2 или ai-forever/ruBert-base);
                   вектор фразы = mean-pooling скрытых состояний.

Зависимости импортируются лениво: при отсутствии пакета/модели
is_available() == False, сервис продолжает работу без слияния
(понятная ошибка в логе, не падение).
"""
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..kwe_types import Token, Candidate
from ..utils.logging import get_logger

logger = get_logger(__name__)


class _FastTextBackend:
    """fastText: пословные векторы, фраза — агрегация по токенам."""

    name = 'fasttext'

    def __init__(self, model_path: Optional[str]):
        self.model_path = model_path
        self.model = None
        self.load_error: Optional[str] = None

    def load(self) -> bool:
        try:
            import fasttext
        except ImportError:
            self.load_error = "пакет fasttext не установлен (pip install fasttext-wheel)"
            return False
        if not self.model_path or not Path(self.model_path).exists():
            self.load_error = f"файл модели не найден: {self.model_path}"
            return False
        logger.info(f"Loading fastText embeddings from {self.model_path}")
        self.model = fasttext.load_model(str(self.model_path))
        return True

    def get_word_vector(self, word: str) -> Optional[np.ndarray]:
        try:
            return self.model.get_word_vector(word.lower())
        except Exception as e:
            logger.debug(f"Could not get vector for '{word}': {e}")
            return None

    def get_token_vector(self, token: Token) -> Optional[np.ndarray]:
        # Сначала лемма, при неудаче — исходная форма
        vec = self.get_word_vector(token.lemma)
        if vec is None:
            vec = self.get_word_vector(token.text)
        return vec

    def get_phrase_vector(self, candidate: Candidate, method: str = 'mean') -> Optional[np.ndarray]:
        vectors = []
        for token in candidate.tokens:
            vec = self.get_token_vector(token)
            if vec is not None:
                vectors.append(vec)

        if not vectors:
            return None

        vectors = np.array(vectors)
        if method == 'sum':
            return np.sum(vectors, axis=0)
        if method == 'weighted_mean':
            # Вес обратно пропорционален позиции (первые слова важнее)
            weights = 1.0 / (np.arange(len(vectors)) + 1)
            weights = weights / weights.sum()
            return np.average(vectors, axis=0, weights=weights)
        return np.mean(vectors, axis=0)


class _TransformersBackend:
    """Русскоязычный BERT (HF transformers): контекстный вектор всей фразы."""

    name = 'transformers'

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.load_error: Optional[str] = None

    def load(self) -> bool:
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            self.load_error = "пакеты transformers/torch не установлены"
            return False
        try:
            logger.info(f"Loading transformers embeddings: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()
        except Exception as e:  # нет сети/кэша, битые веса и т.п.
            self.load_error = f"не удалось загрузить модель '{self.model_name}': {e}"
            self.tokenizer = None
            self.model = None
            return False
        return True

    def _encode(self, text: str) -> Optional[np.ndarray]:
        if not text or not text.strip():
            return None
        import torch
        with torch.no_grad():
            enc = self.tokenizer(text, return_tensors='pt',
                                 truncation=True, max_length=64)
            hidden = self.model(**enc).last_hidden_state[0]        # (seq, dim)
            mask = enc['attention_mask'][0].unsqueeze(-1)           # (seq, 1)
            vec = (hidden * mask).sum(dim=0) / mask.sum()
        return vec.numpy()

    def get_word_vector(self, word: str) -> Optional[np.ndarray]:
        return self._encode(word)

    def get_token_vector(self, token: Token) -> Optional[np.ndarray]:
        return self._encode(token.lemma or token.text)

    def get_phrase_vector(self, candidate: Candidate, method: str = 'mean') -> Optional[np.ndarray]:
        # Контекстная модель кодирует фразу целиком; method не используется
        return self._encode(candidate.normalized_surface)


class EmbeddingModel:
    """
    Фасад над бэкендами эмбеддингов. Публичный интерфейс не зависит от бэкенда:
    get_word_vector / get_token_vector / get_phrase_vector / cosine_similarity /
    compute_embeddings_for_candidates / is_available.
    """

    def __init__(self, backend: str = 'fasttext',
                 model_path: Optional[str] = None,
                 model_name: str = 'cointegrated/rubert-tiny2'):
        if backend == 'fasttext':
            self.backend = _FastTextBackend(model_path)
        elif backend == 'transformers':
            self.backend = _TransformersBackend(model_name)
        else:
            raise ValueError(f"Unknown embedding backend: {backend!r} "
                             "(ожидается 'fasttext' или 'transformers')")
        self._initialized = False
        self._available = False

    @classmethod
    def from_config(cls, config) -> 'EmbeddingModel':
        return cls(backend=config.embedding_backend,
                   model_path=config.embedding_model_path,
                   model_name=config.embedding_model_name)

    def _lazy_init(self):
        if self._initialized:
            return
        self._initialized = True
        try:
            self._available = self.backend.load()
        except Exception as e:
            self.backend.load_error = str(e)
            self._available = False
        if self._available:
            logger.info(f"Embedding backend '{self.backend.name}' loaded")
        else:
            logger.error(f"Эмбеддинги недоступны (бэкенд {self.backend.name}): "
                         f"{self.backend.load_error} — семантическое слияние пропускается")

    def is_available(self) -> bool:
        self._lazy_init()
        return self._available

    def get_word_vector(self, word: str) -> Optional[np.ndarray]:
        if not self.is_available():
            return None
        return self.backend.get_word_vector(word)

    def get_token_vector(self, token: Token) -> Optional[np.ndarray]:
        if not self.is_available():
            return None
        return self.backend.get_token_vector(token)

    def get_phrase_vector(self, candidate: Candidate, method: str = 'mean') -> Optional[np.ndarray]:
        if not self.is_available():
            return None
        return self.backend.get_phrase_vector(candidate, method)

    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Косинусная близость, отображённая в [0, 1]: (cos + 1) / 2."""
        if vec1 is None or vec2 is None:
            return 0.0

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = np.dot(vec1, vec2) / (norm1 * norm2)
        return max(0.0, min(1.0, (similarity + 1) / 2))

    def compute_embeddings_for_candidates(self, candidates: List[Candidate]) -> None:
        """Сохранить вектор фразы в candidate.features['embedding']."""
        if not self.is_available():
            logger.warning("Embedding model not available, skipping")
            return

        for candidate in candidates:
            vec = self.get_phrase_vector(candidate, method='mean')
            if vec is not None:
                candidate.features['embedding'] = vec
