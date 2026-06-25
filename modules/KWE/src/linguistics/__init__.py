# ============================================================
# src/linguistics/__init__.py
# ============================================================
"""Linguistic analysis modules"""

from .morph import MorphAnalyzer
from .parser import DependencyParser
from .chunker import NPChunker

__all__ = [
    'MorphAnalyzer',
    'DependencyParser',
    'NPChunker'
]