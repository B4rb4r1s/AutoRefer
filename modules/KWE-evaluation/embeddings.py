"""
embeddings.py — Унифицированный слой для получения эмбеддингов текста.

Поддерживаемые бэкенды
───────────────────────
  fasttext   — gensim FastText/Word2Vec (.bin / .vec).
               Быстро, не требует GPU. Нужен путь к файлу модели.
  sbert_ru   — ai-forever/sbert_large_nlu_ru  (1024-dim).
               Специализирован для русского языка. Уже есть в HF-кеше.
  mbert      — bert-base-multilingual-cased  (768-dim).
               Многоязычный BERT, лёгкий. Уже есть в HF-кеше.
  sbert      — Произвольная sentence-transformers модель с HuggingFace.
               Передаётся через model_name.
  tfidf      — TF-IDF векторы (sklearn).
               Лексический fallback, всегда доступен, не нужна модель.

Кеширование HF-моделей
───────────────────────
По умолчанию HuggingFace кладёт модели в ~/.cache/huggingface.
Можно переопределить, передав cache_dir в load_model() или
в фабричную функцию. Директория создаётся автоматически.

Пример
───────
    from embeddings import load_model

    model = load_model("sbert_ru", cache_dir="./model_cache")
    emb   = model.encode(["нейронные сети", "машинное обучение"])
    # emb.shape == (2, 1024)
"""

import os
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import numpy as np

log = logging.getLogger(__name__)

# Sentence-transformers тянет за собой TF-код, который ломается при Keras 3.
# Установка USE_TF=0 до первого импорта решает проблему.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# Имена HF-моделей по псевдониму бэкенда
_BACKEND_MODEL: dict = {
    "sbert_ru": "ai-forever/sbert_large_nlu_ru",
    "mbert":    "bert-base-multilingual-cased",
}


# ── Базовый класс ────────────────────────────────────────────────────

class EmbeddingModel(ABC):
    """Интерфейс для всех бэкендов эмбеддингов."""

    @property
    @abstractmethod
    def dim(self) -> int:
        """Размерность векторов."""

    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Закодировать список текстов.

        Returns:
            np.ndarray shape (N, dim)
        """

    def embed_one(self, text: str) -> Optional[np.ndarray]:
        """Вернуть вектор для одного текста или None при ошибке."""
        try:
            result = self.encode([text])
            return result[0]
        except Exception as exc:
            log.debug("embed_one failed: %s", exc)
            return None

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Косинусное сходство двух векторов."""
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))


# ── FastText (gensim) ────────────────────────────────────────────────

class FastTextModel(EmbeddingModel):
    """
    Эмбеддинги через gensim FastText/Word2Vec.

    Поддерживает:
      - .bin   (Facebook FastText binary)  → load_facebook_model
      - .vec   (text word vectors)         → KeyedVectors.load_word2vec_format
      - .kv    (gensim KeyedVectors)       → KeyedVectors.load
    """

    def __init__(self, model_path: str):
        from pathlib import Path as _Path
        path = _Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"FastText model not found: {path}")

        log.info("Loading FastText model: %s", path)
        suffix = path.suffix.lower()

        try:
            if suffix == ".bin":
                from gensim.models.fasttext import load_facebook_model
                self._model = load_facebook_model(str(path))
                self._kv = self._model.wv
            elif suffix == ".vec":
                from gensim.models import KeyedVectors
                self._kv = KeyedVectors.load_word2vec_format(str(path), binary=False)
                self._model = None
            else:
                from gensim.models import KeyedVectors
                self._kv = KeyedVectors.load(str(path))
                self._model = None

            self._dim = self._kv.vector_size
            log.info("  FastText loaded: dim=%d  vocab=%d", self._dim, len(self._kv))
        except Exception as exc:
            raise RuntimeError(f"Cannot load FastText from {path}: {exc}") from exc

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: List[str]) -> np.ndarray:
        results = []
        for text in texts:
            tokens = text.lower().split()
            vectors = []
            for tok in tokens:
                try:
                    vectors.append(self._kv[tok])
                except KeyError:
                    pass
            if vectors:
                results.append(np.mean(vectors, axis=0))
            else:
                results.append(np.zeros(self._dim, dtype=np.float32))
        return np.array(results, dtype=np.float32)


# ── SBERT / mBERT (sentence-transformers) ───────────────────────────

class SBERTModel(EmbeddingModel):
    """
    Эмбеддинги через sentence-transformers.

    Требует USE_TF=0 (устанавливается автоматически при импорте этого модуля).
    Поддерживает любую модель с HuggingFace Hub.
    """

    def __init__(self, model_name: str, cache_dir: Optional[str] = None):
        # Убеждаемся, что флаг установлен до импорта
        os.environ["USE_TF"] = "0"

        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise ImportError(
                "sentence-transformers недоступен. "
                "Попробуйте: pip install sentence-transformers"
            ) from exc

        log.info("Loading SBERT model: %s", model_name)
        kwargs = {}
        if cache_dir:
            kwargs["cache_folder"] = str(cache_dir)

        self._model = SentenceTransformer(model_name, **kwargs)
        self._dim = self._model.get_sentence_embedding_dimension()
        log.info("  SBERT loaded: dim=%d", self._dim)

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts: List[str]) -> np.ndarray:
        return self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=64,
        )


# ── TF-IDF (sklearn, лексический fallback) ──────────────────────────

class TFIDFModel(EmbeddingModel):
    """
    Лексические эмбеддинги через TF-IDF (sklearn).

    Не требует модели. Фиттируется на переданных текстах при первом
    вызове encode(). Полезен как быстрый baseline для coverage-метрик.
    """

    def __init__(self, max_features: int = 10_000):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(
            max_features=max_features,
            token_pattern=r"[а-яёa-z]{2,}",
            lowercase=True,
        )
        self._fitted = False
        self._dim_value = max_features

    @property
    def dim(self) -> int:
        if self._fitted:
            return len(self._vec.vocabulary_)
        return self._dim_value

    def encode(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            self._vec.fit(texts)
            self._fitted = True
        matrix = self._vec.transform(texts)
        return matrix.toarray().astype(np.float32)


# ── Фабрика ──────────────────────────────────────────────────────────

# Кеш загруженных моделей: (backend, model_name, cache_dir) → EmbeddingModel
_model_cache: dict = {}


def load_model(
    backend: str,
    model_name: Optional[str] = None,
    cache_dir: Optional[str] = None,
    fasttext_path: Optional[str] = None,
) -> EmbeddingModel:
    """
    Загрузить (или вернуть из кеша) эмбеддинговую модель.

    Args:
        backend:      'fasttext' | 'sbert_ru' | 'mbert' | 'sbert' | 'tfidf'
        model_name:   Имя HuggingFace-модели (для backend='sbert').
                      Для 'sbert_ru' и 'mbert' подставляется автоматически.
        cache_dir:    Локальная директория для кеша HF-моделей.
                      Если None — используется ~/.cache/huggingface (HF default).
                      Если указана — переопределяет HF_HOME на время загрузки.
        fasttext_path: Путь к .bin/.vec/.kv файлу (для backend='fasttext').

    Returns:
        EmbeddingModel
    """
    cache_key = (backend, model_name, str(cache_dir), str(fasttext_path))
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    # Подготовка кеш-директории для HF-моделей
    if cache_dir is not None:
        cache_path = Path(cache_dir).resolve()
        cache_path.mkdir(parents=True, exist_ok=True)
        log.info("HF model cache dir: %s", cache_path)
        # sentence-transformers использует cache_folder, но для
        # huggingface_hub / transformers нужен HF_HOME
        os.environ["HF_HOME"] = str(cache_path)
        os.environ["TRANSFORMERS_CACHE"] = str(cache_path / "hub")

    model: EmbeddingModel

    if backend == "fasttext":
        if not fasttext_path:
            raise ValueError(
                "Для backend='fasttext' необходимо указать fasttext_path."
            )
        model = FastTextModel(fasttext_path)

    elif backend in ("sbert_ru", "mbert", "sbert"):
        resolved_name = model_name or _BACKEND_MODEL.get(backend)
        if not resolved_name:
            raise ValueError(
                f"Для backend='{backend}' нужно указать model_name. "
                f"Например: model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'"
            )
        model = SBERTModel(resolved_name, cache_dir=cache_dir)

    elif backend == "tfidf":
        model = TFIDFModel()

    else:
        raise ValueError(
            f"Неизвестный бэкенд: '{backend}'. "
            f"Доступные: fasttext, sbert_ru, mbert, sbert, tfidf"
        )

    _model_cache[cache_key] = model
    return model


def list_backends() -> dict:
    """Вернуть словарь доступных бэкендов с описаниями."""
    return {
        "fasttext": "gensim FastText/Word2Vec (.bin/.vec). Нужен --fasttext-path.",
        "sbert_ru": f"sentence-transformers: {_BACKEND_MODEL['sbert_ru']} (1024-dim, рус.).",
        "mbert":    f"sentence-transformers: {_BACKEND_MODEL['mbert']} (768-dim, многояз.).",
        "sbert":    "sentence-transformers: произвольная HF-модель (нужен --sbert-model).",
        "tfidf":    "TF-IDF (sklearn). Лексический baseline, всегда доступен.",
    }
