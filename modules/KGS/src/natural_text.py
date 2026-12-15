"""Acceptance checks for natural-language abstracts only."""
# Диапазон кириллицы (проверка целевого языка ru).
_CYRILLIC = (0x0400, 0x04FF)

_LANGUAGE_REMINDER = {
    "ru": "Напиши только готовый реферат на русском языке. Не добавляй рассуждения или вводные фразы.",
    "en": "Write only the finished abstract in English. Omit reasoning and introductory phrases.",
}


def _cyrillic_ratio(text: str) -> float:
    """Доля кириллических букв среди всех буквенных символов (0..1)."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if _CYRILLIC[0] <= ord(c) <= _CYRILLIC[1])
    return cyr / len(letters)


def _latin_ratio(text: str) -> float:
    """Доля латинских букв среди всех буквенных символов (0..1) — проверка EN."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    lat = sum(1 for c in letters
              if ("a" <= c.lower() <= "z"))
    return lat / len(letters)


def _script_ratio(text: str, lang: str) -> float:
    """Доля букв целевого письма для языка: en → латиница, иначе кириллица."""
    return _latin_ratio(text) if lang == "en" else _cyrillic_ratio(text)


def rejection(text, lang, min_chars, min_ratio):
    chars = len(text.strip())
    if chars < min_chars:
        return ("short_response", f"слишком короткий ответ ({chars} симв., минимум {min_chars})", None)
    if lang in _LANGUAGE_REMINDER:
        ratio = _script_ratio(text, lang)
        if ratio < min_ratio:
            return ("language", f"не пройдена проверка языка {lang}: "
                    f"доля букв требуемого письма {ratio:.0%}, минимум {min_ratio:.0%}",
                    _LANGUAGE_REMINDER[lang])
    return None
