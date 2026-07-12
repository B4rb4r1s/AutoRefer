"""
Нормализация именной группы к согласованному именительному падежу.

Приводит главное слово фразы к начальной форме (им. падеж) и согласует с ним
зависимые прилагательные/причастия, оставляя родительные дополнения как есть:

    "открытых операционных систем"          -> "открытые операционные системы"
                                               (или ед.ч. "открытая операционная система")
    "рекурсивного обхода дерева зависимостей" -> "рекурсивный обход дерева зависимостей"

Ключ корректности — дерево зависимостей (Stanza): голова группы и прямые
`amod`-зависимые склоняются, а `nmod`/родительные цепочки не трогаются
(иначе на "обход дерева зависимостей" наивная эвристика согласует не то слово).

Склонение — pymorphy3. При любой неудаче разбора/склонения слово остаётся
как в тексте (мягкая деградация, не падение).
"""
from typing import List, Optional

import pymorphy3

from ..kwe_types import Token

# Прямые определения, которые согласуются с головой (склоняем вместе с ней)
_AGREEING_DEPS = {"amod"}
# UPOS склоняемых определений
_AGREEING_POS = {"ADJ"}
# Число для inflect
_NUMBER_GRAMMEME = {"preserve": None, "singular": "sing"}


class PhraseNormalizer:
    """Согласованная нормализация именных групп (pymorphy3 + дерево)."""

    def __init__(self, number_policy: str = "preserve"):
        """
        Args:
            number_policy: 'preserve' — сохранять число головы как в тексте;
                           'singular' — приводить к ед. числу (кроме pluralia
                           tantum — они остаются во мн. числе).
        """
        if number_policy not in _NUMBER_GRAMMEME:
            raise ValueError(f"number_policy must be one of "
                             f"{sorted(_NUMBER_GRAMMEME)}, got {number_policy!r}")
        self.number_policy = number_policy
        self.morph = pymorphy3.MorphAnalyzer()

    # ------------------------------------------------------------------
    # Разбор головы
    # ------------------------------------------------------------------
    def _noun_parse(self, word: str):
        """Разбор pymorphy с приоритетом существительного (для головы)."""
        parses = self.morph.parse(word)
        if not parses:
            return None
        for p in parses:
            if p.tag.POS == "NOUN":
                return p
        return parses[0]

    def _adj_parse(self, word: str):
        parses = self.morph.parse(word)
        if not parses:
            return None
        for p in parses:
            if p.tag.POS in ("ADJF", "PRTF"):
                return p
        return parses[0]

    @staticmethod
    def _match_case(sample: str, inflected: str) -> str:
        """Перенести регистр исходного слова на склонённую форму."""
        if sample.isupper():
            return inflected.upper()
        if sample[:1].isupper():
            return inflected[:1].upper() + inflected[1:]
        return inflected

    # ------------------------------------------------------------------
    # Поиск головы группы по дереву
    # ------------------------------------------------------------------
    @staticmethod
    def _find_head_index(tokens: List[Token]) -> int:
        """Индекс главного слова: его синтаксическая вершина вне группы."""
        if len(tokens) == 1:
            return 0
        ids = {t.token_id for t in tokens}
        for i, t in enumerate(tokens):
            if t.head is None or t.head == -1 or t.head not in ids:
                if t.pos in ("NOUN", "PROPN"):
                    return i
        # запасной вариант: самое правое существительное
        for i in range(len(tokens) - 1, -1, -1):
            if tokens[i].pos in ("NOUN", "PROPN"):
                return i
        return len(tokens) - 1

    # ------------------------------------------------------------------
    # Нормализация
    # ------------------------------------------------------------------
    def normalize(self, tokens: List[Token]) -> Optional[str]:
        """
        Вернуть согласованную нормализованную форму группы или None, если
        нормализация неприменима (тогда вызывающий оставляет прежнюю форму).
        """
        if not tokens:
            return None

        head_i = self._find_head_index(tokens)
        head_tok = tokens[head_i]

        # Аббревиатуры/пунктуацию как голову не склоняем
        if head_tok.is_abbr or head_tok.pos not in ("NOUN", "PROPN"):
            return None

        head_parse = self._noun_parse(head_tok.text)
        if head_parse is None or head_parse.tag.POS != "NOUN":
            return None  # PROPN и пр. оставляем как есть

        # Прямые согласуемые определения головы (amod) с их разборами
        agreeing = []  # (index, adj_parse)
        for i, tok in enumerate(tokens):
            if (i != head_i and tok.dep_rel in _AGREEING_DEPS
                    and tok.head == head_tok.token_id
                    and tok.pos in _AGREEING_POS and not tok.is_abbr):
                adj = self._adj_parse(tok.text)
                if adj is not None:
                    agreeing.append((i, adj))

        # Целевое число. Голову переразбираем pymorphy без контекста
        # предложения; для омонимичных окончаний (напр. "системы" род.ед/им.мн)
        # число берём по согласуемым определениям — они однозначнее и в
        # корректной группе совпадают с числом головы.
        if self.number_policy == "singular" and "Pltm" not in head_parse.tag:
            target_number = "sing"
        else:
            target_number = self._infer_number(head_parse, agreeing)

        head_infl = head_parse.inflect({"nomn", target_number})
        if head_infl is None:
            return None
        head_gender = head_parse.tag.gender

        agree_idx = {i: adj for i, adj in agreeing}
        out: List[str] = []
        for i, tok in enumerate(tokens):
            if i == head_i:
                out.append(self._match_case(tok.text, head_infl.word))
            elif i in agree_idx:
                grammemes = {"nomn", target_number}
                if target_number == "sing" and head_gender:
                    grammemes.add(head_gender)
                infl = agree_idx[i].inflect(grammemes)
                out.append(self._match_case(tok.text, infl.word) if infl else tok.text)
            else:
                # Родительные дополнения, предлоги, вложенные группы — как в тексте
                out.append(tok.text)

        return " ".join(out)

    @staticmethod
    def _infer_number(head_parse, agreeing) -> str:
        """Число головы в режиме preserve: по определениям, иначе по разбору."""
        for _, adj in agreeing:
            num = adj.tag.number
            if num in ("sing", "plur"):
                return num
        return head_parse.tag.number or "sing"
