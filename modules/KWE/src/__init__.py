# ============================================================
# src/__init__.py
# ============================================================
"""
Keyword Extraction PoC
Extract keywords and key phrases from Russian scientific texts
"""

__version__ = "0.3.0"  # Phase 3
__author__ = "KWE Team"

from .service import KeywordExtractionService
from .kwe_types import Document, ExtractionOutput
from .config import ExtractionConfig, load_config

__all__ = [
    'KeywordExtractionService',
    'Document',
    'ExtractionOutput',
    'ExtractionConfig',
    'load_config'
]