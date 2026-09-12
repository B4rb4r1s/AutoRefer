"""registries.py — реестры инструкций (6) и форматов (6) (бриф §2, §12.2).

KGS владеет ими как версионируемыми текстовыми ресурсами, отдельно от кода
цикла и политики. Тексты — Приложение Д диссертации (перенос из `.old/KGS`).
Это РАБОЧИЙ модуль Ф0: реестры и рендер блока терминов не зависят от модели.
"""

from __future__ import annotations

from typing import Callable, Dict, List

# ============================================================================
# Раздел 1. System-инструкции (множество I) — ι
# ============================================================================

INSTR_NEUTRAL = (
    "Ты - научный референт, специализирующийся на реферировании русскоязычных научных статей. "
    "Твоя задача - составлять краткие, точные и информативные рефераты, отражающие основные идеи, методы и результаты исходной публикации. "
    "Реферат должен быть написан в научном стиле, на русском языке, в безличной форме, без оценочных суждений и без обращений к читателю. "
    "Не вводи информацию, отсутствующую в исходном тексте. "
    "Не приводите ссылок на разделы статьи, на рисунки или на источники. Не используй маркированные списки. "
    "Реферат должен быть оформлен как один связный абзац."
)
INSTR_TERMS = (
    "Ты - научный референт, специализирующийся на реферировании русскоязычных научных статей. "
    "Твоя задача - составлять рефераты, в которых корректно и полно использована специальная терминология предметной области. "
    "Передаваемые в запросе ключевые термины обязательны к включению в реферат: "
      "каждый термин должен быть использован в подходящем контексте, отражающем его роль в исходной публикации. "
    "Реферат должен быть написан в научном стиле, на русском языке, в безличной форме. "
    "Не вводи информацию, отсутствующую в исходном тексте. Не используй маркированные списки. "
    "Реферат должен быть оформлен как один связный абзац."
)
INSTR_PARAPHRASE = (
    "Ты - научный референт, специализирующийся на реферировании русскоязычных научных статей. "
    "Твоя задача - изложить содержание публикации собственными словами, не воспроизводя дословно фрагменты исходного текста. "
    "Сохраняй смысл, но избегай копирования формулировок: "
      "используй синонимические конструкции, альтернативный порядок изложения, обобщающие переформулировки. "
    "Специальная терминология сохраняется в исходном виде. "
    "Реферат должен быть написан в научном стиле, на русском языке, в безличной форме. "
    "Реферат должен быть оформлен как один связный абзац."
)
INSTR_PRESERVE = (
    "Ты - научный референт, специализирующийся на реферировании русскоязычных научных статей. "
    "Твоя задача - составить реферат, сохраняющий ключевую терминологию исходной публикации. "
    "Используй те же термины, обозначения и формулировки специальных понятий, что и в оригинале; "
      "избегай замены терминов на общие синонимы или объяснительные конструкции. "
    "Передаваемые в запросе ключевые термины должны присутствовать в реферате в их исходной форме. "
    "Реферат должен быть написан в научном стиле, на русском языке, в безличной форме. "
    "Реферат должен быть оформлен как один связный абзац."
)
INSTR_CONCISE = (
    "Ты - научный референт, специализирующийся на реферировании русскоязычных научных статей. "
    "Твоя задача - составить максимально сжатый реферат, исключающий вторичные детали. "
    "В реферате должны быть отражены только: "
      "предмет исследования, применённый метод, основной результат и его значение. "
    "Опускай описание частных случаев, иллюстративных примеров, исторических справок и обзорных фрагментов. "
    "Реферат должен быть написан в научном стиле, на русском языке, в безличной форме, в форме одного связного абзаца."
)
INSTR_EXPAND = (
    "Ты - научный референт, специализирующийся на реферировании русскоязычных научных статей. "
    "Твоя задача - составить содержательно полный реферат, отражающий все существенные компоненты исходной публикации: "
      "постановку задачи, использованные методы и материалы, полученные результаты, основные выводы и их научную значимость. "
    "Раскрывай каждый компонент достаточно подробно для понимания сути публикации без обращения к оригиналу. "
    "Реферат должен быть написан в научном стиле, на русском языке, в безличной форме, в форме одного связного абзаца."
)

INSTRUCTIONS: Dict[str, str] = {
    "INSTR_NEUTRAL":    INSTR_NEUTRAL,
    "INSTR_TERMS":      INSTR_TERMS,
    "INSTR_PARAPHRASE": INSTR_PARAPHRASE,
    "INSTR_PRESERVE":   INSTR_PRESERVE,
    "INSTR_CONCISE":    INSTR_CONCISE,
    "INSTR_EXPAND":     INSTR_EXPAND,
}

# Ожидание длины реферата по инструкции (слова) — база, если θ.target_words=None.
INSTRUCTION_DEFAULT_LENGTH: Dict[str, int] = {
    "INSTR_NEUTRAL":    150,
    "INSTR_TERMS":      150,
    "INSTR_PARAPHRASE": 150,
    "INSTR_PRESERVE":   150,
    "INSTR_CONCISE":    100,
    "INSTR_EXPAND":     200,
}


# ============================================================================
# Раздел 2. Форматы подачи ключевых терминов (множество F) — f
# ============================================================================

def fmt_none(keywords: List[str]) -> str:
    """FMT_NONE — базовая линия, без ключевых терминов."""
    return ""


def fmt_list(keywords: List[str]) -> str:
    """FMT_LIST — простой список через точку с запятой."""
    if not keywords:
        return ""
    return "Ключевые термины статьи: " + "; ".join(keywords) + "."


def fmt_glossary(keywords: List[str]) -> str:
    """FMT_GLOSSARY — глоссарий предметной области."""
    if not keywords:
        return ""
    lines = [
        "Глоссарий ключевых терминов предметной области, обязательных к "
        "корректному использованию в реферате:"
    ]
    lines.extend(f"- {k}" for k in keywords)
    return "\n".join(lines)


def fmt_verbatim(keywords: List[str]) -> str:
    """FMT_VERBATIM — оригинальные формулировки автора в кавычках."""
    if not keywords:
        return ""
    quoted = ", ".join(f"«{k}»" for k in keywords)
    return (
        "В реферате должны быть сохранены следующие оригинальные "
        f"формулировки автора: {quoted}."
    )


def fmt_instruction(keywords: List[str]) -> str:
    """FMT_INSTRUCTION — ключевые термины встроены в формулировку задачи."""
    if not keywords:
        return ""
    listed = ", ".join(keywords)
    return (
        "Составьте реферат приведённой ниже научной статьи, обязательно "
        f"отразив в нём следующие ключевые понятия: {listed}."
    )


def fmt_weighted(keywords: List[str]) -> str:
    """FMT_WEIGHTED — нумерованный список в порядке убывания значимости."""
    if not keywords:
        return ""
    lines = ["Ключевые термины статьи в порядке убывания значимости:"]
    for i, k in enumerate(keywords, start=1):
        if i == 1:
            lines.append(f"{i}. {k} (наиболее значимый)")
        elif i == len(keywords):
            lines.append(f"{i}. {k} (наименее значимый из ключевых)")
        else:
            lines.append(f"{i}. {k}")
    return "\n".join(lines)


FORMATS: Dict[str, Callable[[List[str]], str]] = {
    "FMT_NONE":        fmt_none,
    "FMT_LIST":        fmt_list,
    "FMT_GLOSSARY":    fmt_glossary,
    "FMT_VERBATIM":    fmt_verbatim,
    "FMT_INSTRUCTION": fmt_instruction,
    "FMT_WEIGHTED":    fmt_weighted,
}


# ============================================================================
# Раздел 2a. Английские версии инструкций и форматов (реферирование на EN)
# ============================================================================
# Те же ключи, что и в русских реестрах, — переключение по языку не меняет
# набор ι/f, а лишь подставляет язык текста (get_instruction / render_keywords
# принимают lang). Выделение терминов остаётся русским (KWE не трогаем): в
# EN-режиме реферирование идёт без ключевых слов, форматы f даны для паритета.

INSTR_NEUTRAL_EN = (
    "You are a scientific abstracter specializing in summarizing academic papers. "
    "Your task is to produce concise, accurate and informative abstracts that convey the "
    "main ideas, methods and results of the source publication. "
    "The abstract must be written in a scientific style, in English, in an impersonal form, "
    "without value judgements or direct address to the reader. "
    "Do not introduce information absent from the source text. "
    "Do not cite sections, figures or references. Do not use bulleted lists. "
    "The abstract must be formatted as a single coherent paragraph."
)
INSTR_TERMS_EN = (
    "You are a scientific abstracter specializing in summarizing academic papers. "
    "Your task is to produce abstracts that correctly and fully use the domain-specific terminology. "
    "The key terms provided in the request are mandatory to include in the abstract: "
    "each term must be used in a suitable context reflecting its role in the source publication. "
    "The abstract must be written in a scientific style, in English, in an impersonal form. "
    "Do not introduce information absent from the source text. Do not use bulleted lists. "
    "The abstract must be formatted as a single coherent paragraph."
)
INSTR_PARAPHRASE_EN = (
    "You are a scientific abstracter specializing in summarizing academic papers. "
    "Your task is to restate the content of the publication in your own words, "
    "without reproducing fragments of the source text verbatim. "
    "Preserve the meaning but avoid copying wording: "
    "use synonymous constructions, an alternative order of exposition, generalizing reformulations. "
    "Domain terminology is kept in its original form. "
    "The abstract must be written in a scientific style, in English, in an impersonal form. "
    "The abstract must be formatted as a single coherent paragraph."
)
INSTR_PRESERVE_EN = (
    "You are a scientific abstracter specializing in summarizing academic papers. "
    "Your task is to produce an abstract that preserves the key terminology of the source publication. "
    "Use the same terms, notations and formulations of special concepts as in the original; "
    "avoid replacing terms with general synonyms or explanatory constructions. "
    "The key terms provided in the request must appear in the abstract in their original form. "
    "The abstract must be written in a scientific style, in English, in an impersonal form. "
    "The abstract must be formatted as a single coherent paragraph."
)
INSTR_CONCISE_EN = (
    "You are a scientific abstracter specializing in summarizing academic papers. "
    "Your task is to produce a maximally condensed abstract that excludes secondary details. "
    "The abstract must reflect only: "
    "the subject of the study, the method applied, the main result and its significance. "
    "Omit descriptions of special cases, illustrative examples, historical background and review fragments. "
    "The abstract must be written in a scientific style, in English, in an impersonal form, "
    "as a single coherent paragraph."
)
INSTR_EXPAND_EN = (
    "You are a scientific abstracter specializing in summarizing academic papers. "
    "Your task is to produce a content-complete abstract reflecting all essential components of the source: "
    "the problem statement, the methods and materials used, the results obtained, "
    "the main conclusions and their scientific significance. "
    "Elaborate each component in enough detail to grasp the essence of the publication without the original. "
    "The abstract must be written in a scientific style, in English, in an impersonal form, "
    "as a single coherent paragraph."
)

INSTRUCTIONS_EN: Dict[str, str] = {
    "INSTR_NEUTRAL":    INSTR_NEUTRAL_EN,
    "INSTR_TERMS":      INSTR_TERMS_EN,
    "INSTR_PARAPHRASE": INSTR_PARAPHRASE_EN,
    "INSTR_PRESERVE":   INSTR_PRESERVE_EN,
    "INSTR_CONCISE":    INSTR_CONCISE_EN,
    "INSTR_EXPAND":     INSTR_EXPAND_EN,
}


def fmt_list_en(keywords: List[str]) -> str:
    if not keywords:
        return ""
    return "Key terms of the article: " + "; ".join(keywords) + "."


def fmt_glossary_en(keywords: List[str]) -> str:
    if not keywords:
        return ""
    lines = ["Glossary of domain key terms that must be used correctly in the abstract:"]
    lines.extend(f"- {k}" for k in keywords)
    return "\n".join(lines)


def fmt_verbatim_en(keywords: List[str]) -> str:
    if not keywords:
        return ""
    quoted = ", ".join(f'"{k}"' for k in keywords)
    return ("The abstract must preserve the following original formulations by the "
            f"author: {quoted}.")


def fmt_instruction_en(keywords: List[str]) -> str:
    if not keywords:
        return ""
    listed = ", ".join(keywords)
    return ("Write an abstract of the scientific article below, making sure to reflect "
            f"the following key concepts: {listed}.")


def fmt_weighted_en(keywords: List[str]) -> str:
    if not keywords:
        return ""
    lines = ["Key terms of the article in decreasing order of importance:"]
    for i, k in enumerate(keywords, start=1):
        if i == 1:
            lines.append(f"{i}. {k} (most important)")
        elif i == len(keywords):
            lines.append(f"{i}. {k} (least important among the key terms)")
        else:
            lines.append(f"{i}. {k}")
    return "\n".join(lines)


FORMATS_EN: Dict[str, Callable[[List[str]], str]] = {
    "FMT_NONE":        fmt_none,
    "FMT_LIST":        fmt_list_en,
    "FMT_GLOSSARY":    fmt_glossary_en,
    "FMT_VERBATIM":    fmt_verbatim_en,
    "FMT_INSTRUCTION": fmt_instruction_en,
    "FMT_WEIGHTED":    fmt_weighted_en,
}


# ============================================================================
# Раздел 3. Доступ к реестрам
# ============================================================================

INSTRUCTION_IDS = tuple(INSTRUCTIONS.keys())
FORMAT_IDS = tuple(FORMATS.keys())

# Реестры по языку: ключи ι/f общие, текст выбирается по lang (ru — дефолт).
_INSTRUCTIONS_BY_LANG = {"ru": INSTRUCTIONS, "en": INSTRUCTIONS_EN}
_FORMATS_BY_LANG = {"ru": FORMATS, "en": FORMATS_EN}


def get_instruction(key: str, lang: str = "ru") -> str:
    """Текст системной инструкции ι по ключу и языку (KeyError → неизвестный ключ)."""
    table = _INSTRUCTIONS_BY_LANG.get(lang, INSTRUCTIONS)
    if key not in table:
        raise KeyError(f"Неизвестная инструкция: {key!r}. Доступны: {INSTRUCTION_IDS}")
    return table[key]


def render_keywords(fmt_key: str, keywords: List[str], lang: str = "ru") -> str:
    """Отрендерить блок терминов форматом f (по языку). FMT_NONE / пусто → ''."""
    table = _FORMATS_BY_LANG.get(lang, FORMATS)
    if fmt_key not in table:
        raise KeyError(f"Неизвестный формат: {fmt_key!r}. Доступны: {FORMAT_IDS}")
    return table[fmt_key](keywords)


def default_length_for(instruction_key: str) -> int:
    """Ожидание длины (слова) для инструкции; дефолт 150 для неизвестных."""
    return INSTRUCTION_DEFAULT_LENGTH.get(instruction_key, 150)
