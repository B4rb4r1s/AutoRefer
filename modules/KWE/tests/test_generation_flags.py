"""Тесты независимого переключения стратегий генерации кандидатов (абляция §4).

Токены с деревом конструируются вручную (без Stanza) — быстро и изолированно.
"""
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.config import ExtractionConfig  # noqa: E402
from src.candidates.generator import CandidateGenerator  # noqa: E402
from src.kwe_types import Token  # noqa: E402


def tok(text, pos, tid, head, dep):
    return Token(text=text, lemma=text.lower(), pos=pos, start_char=0, end_char=0,
                 sent_id=0, token_id=tid, head=head, dep_rel=dep)


# "открытые операционные системы" — системы(2) вершина, amod: открытые(0), операционные(1)
SENT = [
    tok("открытые", "ADJ", 0, 2, "amod"),
    tok("операционные", "ADJ", 1, 2, "amod"),
    tok("системы", "NOUN", 2, -1, "root"),
]


def origins(config: ExtractionConfig):
    gen = CandidateGenerator(config)
    cands = gen.generate_from_document([SENT])
    out = set()
    for c in cands:
        out |= c.origin
    return out


def test_full_all_strategies():
    o = origins(ExtractionConfig())
    assert "single" in o and "dep" in o and "ngram" in o


def test_without_dep_candidates():
    o = origins(ExtractionConfig(use_dep_candidates=False))
    assert "dep" not in o
    assert "single" in o and "ngram" in o


def test_without_single():
    o = origins(ExtractionConfig(use_single_candidates=False))
    assert "single" not in o
    assert "dep" in o and "ngram" in o


def test_without_ngram():
    o = origins(ExtractionConfig(use_ngram_candidates=False))
    assert "ngram" not in o
    assert "single" in o and "dep" in o


def test_only_dep():
    o = origins(ExtractionConfig(use_single_candidates=False,
                                 use_ngram_candidates=False))
    assert o == {"dep"} or o <= {"dep"}  # только дерево (+ возможные метки dep)
    assert "single" not in o and "ngram" not in o


def test_defaults_unchanged():
    cfg = ExtractionConfig()
    assert cfg.use_dep_candidates and cfg.use_single_candidates and cfg.use_ngram_candidates
