"""Юнит-тесты конфигурации (Ф1): канонические дефолты и валидация диапазонов."""
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.config import ExtractionConfig  # noqa: E402


def test_canon_defaults():
    cfg = ExtractionConfig()
    # 4-признаковый канон: опциональные признаки обнулены
    assert cfg.weights.pos_pattern == 0.0
    assert cfg.weights.length_penalty == 0.0
    # Канонический порог слияния (решение Gate Ф0) и бэкенд по умолчанию
    assert cfg.semantic_merge_threshold == 0.95
    assert cfg.embedding_backend == 'fasttext'
    assert cfg.use_ml_ranker is False
    assert cfg.dep_max_depth == 6


def test_dep_max_depth_bounds():
    assert ExtractionConfig(dep_max_depth=1).dep_max_depth == 1
    assert ExtractionConfig(dep_max_depth=10).dep_max_depth == 10
    with pytest.raises(ValidationError):
        ExtractionConfig(dep_max_depth=0)
    with pytest.raises(ValidationError):
        ExtractionConfig(dep_max_depth=11)


def test_semantic_threshold_bounds():
    with pytest.raises(ValidationError):
        ExtractionConfig(semantic_merge_threshold=1.5)
    with pytest.raises(ValidationError):
        ExtractionConfig(embedding_backend='word2vec')
