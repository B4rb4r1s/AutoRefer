"""Юнит-тесты бэкендов эмбеддингов (Ф1.4): fasttext | transformers.

Не требуют Stanza и полного пайплайна. Тест transformers использует
cointegrated/rubert-tiny2 (лёгкая модель; скипается без пакета/сети/кэша).
"""
import importlib.util
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.features.embeddings import EmbeddingModel  # noqa: E402
from src.kwe_types import Token, Candidate  # noqa: E402


def make_candidate(text: str) -> Candidate:
    tokens = [
        Token(text=w, lemma=w.lower(), pos='NOUN', start_char=0, end_char=0,
              sent_id=0, token_id=i)
        for i, w in enumerate(text.split())
    ]
    return Candidate(tokens=tokens,
                     canonical_lemmas=[t.lemma for t in tokens],
                     normalized_surface=text)


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        EmbeddingModel(backend='word2vec')


def test_fasttext_missing_model_degrades():
    """Нет файла модели — деградация без исключения (бриф §3.4)."""
    model = EmbeddingModel(backend='fasttext', model_path='./no/such/model.bin')
    assert model.is_available() is False
    assert model.get_phrase_vector(make_candidate('тестовая фраза')) is None


@pytest.mark.skipif(importlib.util.find_spec('transformers') is None,
                    reason='пакет transformers не установлен')
def test_transformers_backend_rubert_tiny2():
    model = EmbeddingModel(backend='transformers',
                           model_name='cointegrated/rubert-tiny2')
    if not model.is_available():
        pytest.skip(f'модель недоступна: {model.backend.load_error}')

    v1 = model.get_phrase_vector(make_candidate('извлечение ключевых слов'))
    v2 = model.get_phrase_vector(make_candidate('извлечение ключевых терминов'))
    v3 = model.get_phrase_vector(make_candidate('квантовая электродинамика'))
    assert v1 is not None and v2 is not None and v3 is not None

    sim_close = model.cosine_similarity(v1, v2)
    sim_far = model.cosine_similarity(v1, v3)
    assert 0.0 <= sim_far < sim_close <= 1.0
