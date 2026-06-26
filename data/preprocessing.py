"""
preprocessing.py — Очистка текстов научных публикаций.

Модуль предоставляет два класса:
    TextCleaner      — базовая очистка (BOM, пробелы, служебные маркеры)
    AbstractRemover  — удаление авторской аннотации из текста статьи

Использование при инференсе (без удаления аннотации):
    from preprocessing import TextCleaner
    cleaner = TextCleaner()
    clean = cleaner.clean(raw_text)

Использование для подготовки обучающих данных (с удалением аннотации):
    from preprocessing import TextCleaner, AbstractRemover
    cleaner = TextCleaner()
    remover = AbstractRemover()
    clean = cleaner.clean(raw_text)
    body  = remover.remove(clean, author_summary)
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)


# =========================================================================
# TextCleaner
# =========================================================================

class TextCleaner:
    """Базовая очистка сырого текста научной статьи.

    Шаги (по порядку):
        1. Удаление BOM (\\ufeff).
        2. Нормализация переносов строк (\\r\\n → \\n).
        3. (Опционально) удаление служебных маркеров: УДК, DOI, ISSN, ORCID.
        4. Схлопывание ≥ 3 пустых строк подряд до одной.
        5. Схлопывание множественных пробелов (с сохранением \\n).
        6. Обрезка пробелов по краям.
    """

    _SERVICE_PATTERNS: List[re.Pattern] = [
        re.compile(r"^\s*УДК\b[^\n]*$",           re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*DOI\s*:?\s*\S+\s*$",     re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*ISSN\s*[\w\-]+\s*$",     re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*e-?ISSN\s*[\w\-]+\s*$",  re.MULTILINE | re.IGNORECASE),
        re.compile(r"^\s*ORCID\s*:?\s*\S+\s*$",   re.MULTILINE | re.IGNORECASE),
    ]

    def __init__(self, remove_service_markers: bool = True) -> None:
        self.remove_service_markers = remove_service_markers

    def clean(self, text: str) -> str:
        """Вернуть очищенную версию *text*."""
        if not isinstance(text, str):
            return ""

        # 1. BOM
        text = text.replace("\ufeff", "")

        # 2. Переносы строк
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 3. Служебные маркеры
        if self.remove_service_markers:
            for pattern in self._SERVICE_PATTERNS:
                text = pattern.sub("", text)

        # 4. Лишние пустые строки
        text = re.sub(r"\n{3,}", "\n\n", text)

        # 5. Множественные пробелы (сохраняем \n)
        text = re.sub(r"[^\S\n]+", " ", text)

        # 6. Обрезка
        return text.strip()


# =========================================================================
# AbstractRemover
# =========================================================================

class AbstractRemover:
    """Удаление авторской аннотации из очищенного текста статьи.

    Стратегии удаления (по приоритету):
        1. Прямое совпадение — находим текст аннотации в теле статьи и вырезаем.
        2. Маркерный fallback — вырезаем текст между «Аннотация» и «Ключевые слова».
        3. Удаление строки «Ключевые слова: ...» (метаданные, не тело статьи).
        4. Удаление англоязычного хвоста (English title + Abstract + Keywords).

    Параметры
    ----------
    remove_keywords_line : bool
        Удалять строку «Ключевые слова: …» (по умолчанию True).
    remove_english_trailer : bool
        Удалять англоязычный дубль в конце статьи (по умолчанию True).
    min_body_len : int
        Если после удаления текст короче этого порога, вернуть оригинал.
    """

    _RE_ANNOT = re.compile(r"Аннотация\s*[.:]\s*", re.IGNORECASE)

    _RE_KW_RU = re.compile(
        r"^[ \t]*Ключевые слова\s*[:：\-–—]\s*[^\n]+\.?[ \t]*$",
        re.MULTILINE | re.IGNORECASE,
    )
    _RE_KW_EN = re.compile(
        r"^[ \t]*Key\s*words?\s*[:：]\s*[^\n]+\.?[ \t]*$",
        re.MULTILINE | re.IGNORECASE,
    )

    def __init__(
        self,
        remove_keywords_line: bool = True,
        remove_english_trailer: bool = True,
        min_body_len: int = 200,
    ) -> None:
        self.remove_keywords_line = remove_keywords_line
        self.remove_english_trailer = remove_english_trailer
        self.min_body_len = min_body_len

    # ----- Вспомогательные методы ----------------------------------------

    @staticmethod
    def _normalise_ws(text: str) -> str:
        """Схлопнуть все пробельные символы в одиночные пробелы."""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _map_norm_pos_to_orig(text: str, norm_pos: int) -> Optional[int]:
        """Преобразовать позицию в нормализованном тексте обратно в оригинальный."""
        count = 0
        in_ws = False
        for i, ch in enumerate(text):
            if ch in (" ", "\t", "\n", "\r"):
                if not in_ws and count > 0:
                    count += 1
                    if count >= norm_pos:
                        return i
                in_ws = True
            else:
                in_ws = False
                count += 1
                if count > norm_pos:
                    return i
        return len(text) if count >= norm_pos else None

    @staticmethod
    def _find_next_section(text: str, start: int) -> int:
        """Найти следующий заголовок раздела или 'Ключевые слова' после позиции *start*."""
        patterns = [
            re.compile(r"\n\s*Ключевые слова", re.IGNORECASE),
            re.compile(r"\n\s*Введение\b",     re.IGNORECASE),
            re.compile(r"\n\s*1\.\s+\S"),
            re.compile(r"\n\s*ВВЕДЕНИЕ\b"),
        ]
        best = len(text)
        for pat in patterns:
            m = pat.search(text, start)
            if m and m.start() < best:
                best = m.start()
        return best

    def _still_contains_abstract(self, text: str, summary: str) -> bool:
        """Быстрая проверка: остался ли реферат в тексте."""
        if not summary or len(summary) < 50:
            return False
        anchor = self._normalise_ws(summary[:50])
        return anchor in self._normalise_ws(text)

    # ----- Стратегия 1: прямое совпадение --------------------------------

    def _remove_by_direct_match(self, text: str, summary: str) -> str:
        if not summary or len(summary) < 30:
            return text

        # Попытка 1: точная подстрока
        idx = text.find(summary)
        if idx >= 0:
            return text[:idx] + text[idx + len(summary) :]

        # Попытка 2: по первым 80 символам (нормализованный пробел)
        anchor = self._normalise_ws(summary[:80])
        norm_text = self._normalise_ws(text)
        idx_norm = norm_text.find(anchor)
        if idx_norm < 0:
            return text

        orig_pos = self._map_norm_pos_to_orig(text, idx_norm)
        if orig_pos is None:
            return text

        # Ищем конец: последние ~60 символов аннотации
        summary_tail = self._normalise_ws(summary[-60:])
        end_norm = norm_text.find(summary_tail, idx_norm)
        if end_norm < 0:
            end_orig = self._find_next_section(text, orig_pos)
        else:
            end_orig = self._map_norm_pos_to_orig(text, end_norm + len(summary_tail))
            if end_orig is None:
                end_orig = self._find_next_section(text, orig_pos)

        return text[:orig_pos] + text[end_orig:]

    # ----- Стратегия 2: маркерный fallback -------------------------------

    def _remove_by_marker(self, text: str) -> str:
        m_start = self._RE_ANNOT.search(text)
        if not m_start:
            return text

        kw_match = self._RE_KW_RU.search(text, m_start.end())
        end = kw_match.start() if kw_match else self._find_next_section(text, m_start.end())

        return text[: m_start.start()] + text[end:]

    # ----- Стратегия 4: удаление англоязычного хвоста --------------------

    def _remove_english_section(self, text: str) -> str:
        cutoff = int(len(text) * 0.70)
        tail = text[cutoff:]

        m_abs = re.search(r"\n\s*Abstract\s*[.:]\s*", tail, re.IGNORECASE)
        if not m_abs:
            return text

        lines_before = tail[: m_abs.start()].split("\n")
        eng_start = m_abs.start()

        for i in range(len(lines_before) - 1, -1, -1):
            line = lines_before[i].strip()
            if not line:
                continue
            latin_ratio = sum(1 for c in line if c.isascii() and c.isalpha()) / max(1, len(line))
            if latin_ratio > 0.7 and len(line) > 15:
                eng_start = sum(len(l) + 1 for l in lines_before[:i])
                break
            cyrillic_ratio = sum(1 for c in line if "\u0400" <= c <= "\u04ff") / max(1, len(line))
            if cyrillic_ratio > 0.5:
                break

        return text[: cutoff + eng_start]

    # ----- Основной метод ------------------------------------------------

    def remove(self, text_clean: str, summary: str) -> str:
        """Удалить авторскую аннотацию из *text_clean*.

        Параметры
        ----------
        text_clean : str   Текст, уже прошедший через TextCleaner.
        summary    : str   Авторская аннотация (для поиска в тексте).

        Возвращает
        ----------
        str — текст без аннотации.
        """
        original = text_clean

        # Стратегия 1: прямое совпадение
        text_clean = self._remove_by_direct_match(text_clean, summary)

        # Стратегия 2: маркерный fallback
        if self._still_contains_abstract(text_clean, summary):
            text_clean = self._remove_by_marker(text_clean)

        # Стратегия 3: удаление строки «Ключевые слова: ...»
        if self.remove_keywords_line:
            text_clean = self._RE_KW_RU.sub("", text_clean)
            text_clean = self._RE_KW_EN.sub("", text_clean)

        # Стратегия 4: англоязычный хвост
        if self.remove_english_trailer:
            text_clean = self._remove_english_section(text_clean)

        # Финальная нормализация пустых строк
        text_clean = re.sub(r"\n{3,}", "\n\n", text_clean).strip()

        # Защита: если текст слишком короткий — вернуть оригинал
        if len(text_clean) < self.min_body_len:
            logger.warning(
                "AbstractRemover: текст слишком короткий после удаления (%d символов), "
                "возвращаем оригинал (%d символов)",
                len(text_clean),
                len(original),
            )
            return original

        return text_clean
