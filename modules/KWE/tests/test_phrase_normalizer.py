"""Тесты нормализации именных групп (согласованный им. падеж).

Токены конструируются с деревом зависимостей вручную (head = token_id
вершины, dep_rel) — так проверяется именно корректность на родительных
цепочках, где наивная эвристика ошибается.
"""
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT))

from src.kwe_types import Token  # noqa: E402
from src.linguistics.phrase_normalizer import PhraseNormalizer  # noqa: E402


def tok(text, pos, tid, head, dep, abbr=False):
    return Token(text=text, lemma=text.lower(), pos=pos, start_char=0, end_char=0,
                 sent_id=0, token_id=tid, head=head, dep_rel=dep, is_abbr=abbr)


# "открытых операционных систем": голова — систем(2), amod: открытых(0), операционных(1)
OPEN_OS = [
    tok("открытых", "ADJ", 0, 2, "amod"),
    tok("операционных", "ADJ", 1, 2, "amod"),
    tok("систем", "NOUN", 2, 9, "nmod"),  # вершина вне группы
]

# "рекурсивного обхода дерева зависимостей": голова — обхода(1);
# рекурсивного(0)=amod обхода; дерева(2)=nmod обхода; зависимостей(3)=nmod дерева
REC_TRAVERSAL = [
    tok("рекурсивного", "ADJ", 0, 1, "amod"),
    tok("обхода", "NOUN", 1, 9, "nmod"),
    tok("дерева", "NOUN", 2, 1, "nmod"),
    tok("зависимостей", "NOUN", 3, 2, "nmod"),
]

# "системы индексирования источников": голова — системы(0); genitive-цепочка
SYS_INDEX = [
    tok("системы", "NOUN", 0, 9, "nsubj"),
    tok("индексирования", "NOUN", 1, 0, "nmod"),
    tok("источников", "NOUN", 2, 1, "nmod"),
]


@pytest.fixture(scope="module")
def preserve():
    return PhraseNormalizer("preserve")


@pytest.fixture(scope="module")
def singular():
    return PhraseNormalizer("singular")


def test_agreement_preserve_number(preserve):
    assert preserve.normalize(OPEN_OS) == "открытые операционные системы"


def test_agreement_singular(singular):
    assert singular.normalize(OPEN_OS) == "открытая операционная система"


def test_genitive_chain_head_only(preserve):
    # Согласуется только "рекурсивный" с "обход"; родительные — как есть
    assert preserve.normalize(REC_TRAVERSAL) == "рекурсивный обход дерева зависимостей"


def test_genitive_chain_singular(singular):
    assert singular.normalize(REC_TRAVERSAL) == "рекурсивный обход дерева зависимостей"


def test_first_noun_head_kept(singular):
    # Голова — первое сущ.; родительный хвост "индексирования источников"
    # остаётся как в тексте. Ед. число однозначно -> "система".
    # ("системы" вне предложения омонимично род.ед/им.мн — число зависит от
    #  разбора pymorphy, поэтому пиним однозначный singular-режим.)
    assert singular.normalize(SYS_INDEX) == "система индексирования источников"


def test_single_noun(preserve, singular):
    сети = [tok("сетей", "NOUN", 0, 9, "nmod")]
    assert preserve.normalize(сети) == "сети"      # мн. сохраняется
    assert singular.normalize(сети) == "сеть"


def test_abbreviation_head_not_inflected(preserve):
    # "по УДК": голова-аббревиатура не склоняется -> None (оставить как есть)
    udk = [tok("УДК", "PROPN", 0, 9, "nmod", abbr=True)]
    assert preserve.normalize(udk) is None


def test_empty(preserve):
    assert preserve.normalize([]) is None


def test_case_preserved_for_capitalized(preserve):
    # "Нейронных сетей" в начале предложения -> регистр головы/определения сохраняется
    phrase = [tok("Нейронных", "ADJ", 0, 1, "amod"), tok("сетей", "NOUN", 1, 9, "nmod")]
    assert preserve.normalize(phrase) == "Нейронные сети"


def test_ambiguous_head_number_from_adjective(preserve):
    # "открытые системы": "системы" омонимично (род.ед/им.мн), но "открытые"
    # однозначно мн.ч. -> число головы берётся мн. (preserve сохраняет мн.)
    phrase = [tok("открытые", "ADJ", 0, 1, "amod"), tok("системы", "NOUN", 1, 9, "nmod")]
    assert preserve.normalize(phrase) == "открытые системы"


def test_invalid_number_policy():
    with pytest.raises(ValueError):
        PhraseNormalizer("dual")
