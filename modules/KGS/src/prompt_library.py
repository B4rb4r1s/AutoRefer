"""
prompt_library.py - Библиотека шаблонов промптов для метода
диагностически-управляемой интеграции ключевых слов (Алгоритм 2.1).

Реализует параметризацию запроса T(d, K, θ) из раздела 2.2.2 диссертации.

Совместим с существующим prompt.py - предоставляет build_messages_from_theta()
для использования вместо build_messages() + build_system_prompt().
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional
# import config as cfg

# ============================================================================
# Раздел 1. System-инструкции (множество I)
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

INSTRUCTION_DEFAULT_LENGTH: Dict[str, int] = {
    "INSTR_NEUTRAL":    150,
    "INSTR_TERMS":      150,
    "INSTR_PARAPHRASE": 150,
    "INSTR_PRESERVE":   150,
    "INSTR_CONCISE":    100,
    "INSTR_EXPAND":     200,
}

# ============================================================================
# Раздел 2. Форматы подачи ключевых слов (множество F)
# ============================================================================

def fmt_none(keywords: List[str]) -> str:
    """FMT_NONE - базовая линия, без ключевых слов."""
    return ""


def fmt_list(keywords: List[str]) -> str:
    """FMT_LIST - простой список через точку с запятой."""
    if not keywords:
        return ""
    return "Ключевые термины статьи: " + "; ".join(keywords) + "."


def fmt_glossary(keywords: List[str]) -> str:
    """FMT_GLOSSARY - глоссарий предметной области."""
    if not keywords:
        return ""
    lines = [
        "Глоссарий ключевых терминов предметной области, обязательных к "
        "корректному использованию в реферате:"
    ]
    lines.extend(f"- {k}" for k in keywords)
    return "\n".join(lines)


def fmt_verbatim(keywords: List[str]) -> str:
    """FMT_VERBATIM - оригинальные формулировки автора в кавычках."""
    if not keywords:
        return ""
    quoted = ", ".join(f"«{k}»" for k in keywords)
    return (
        "В реферате должны быть сохранены следующие оригинальные "
        f"формулировки автора: {quoted}."
    )


def fmt_instruction(keywords: List[str]) -> str:
    """FMT_INSTRUCTION - ключевые слова встроены в формулировку задачи."""
    if not keywords:
        return ""
    listed = ", ".join(keywords)
    return (
        "Составьте реферат приведённой ниже научной статьи, обязательно "
        f"отразив в нём следующие ключевые понятия: {listed}."
    )


def fmt_weighted(keywords: List[str]) -> str:
    """FMT_WEIGHTED - нумерованный список в порядке убывания значимости."""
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
# Раздел 3. Вектор управления θ и сборка промпта
# ============================================================================

K_MIN = 5
K_MAX = 30
DELTA_K_BASE = 5
DELTA_TAU_BASE = 0.2
TAU_MIN = 0.1
TAU_MAX = 0.9

# Границы и базовый шаг для target_words заданы относительно стартовой
# (пользовательской) цели, а не абсолютными числами. Это нужно, чтобы
# политика корректно работала и для дефолтных 150-словных рефератов
# (коридор ~75..300, базовый шаг ~25), и для 800-словных исследовательских
# (коридор ~400..1600, базовый шаг ~120). Безопасный нижний пол — 50 слов:
# короче этого реферат становится не научным.
TARGET_WORDS_MIN_FACTOR = 0.5     # нижняя граница = max(initial * 0.5, FLOOR)
TARGET_WORDS_MAX_FACTOR = 2.0     # верхняя граница = initial * 2.0
TARGET_WORDS_FLOOR = 50           # безусловный safety floor (слова)
DW_BASE_FRACTION = 0.15           # базовый шаг Δw ≈ 15% от стартового target


@dataclass
class Theta:
    """Вектор управляющих параметров формирования запроса (раздел 2.2.2).

    Параметры:
        instruction: идентификатор system-инструкции (ι)
        format: идентификатор формата подачи ключевых слов (f)
        k: количество ключевых слов, подаваемых в запрос
        temperature: температура декодирования LLM (τ_M)
        target_words: целевая длина реферата в словах (None = из инструкции)
    """
    instruction: str = "INSTR_NEUTRAL"
    format: str = "FMT_LIST"
    k: int = 15
    temperature: float = 0.3
    target_words: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instruction":  self.instruction,
            "format":       self.format,
            "k":            self.k,
            "temperature":  self.temperature,
            "target_words": self.target_words,
        }


# Унифицированный user-шаблон (раздел 4 библиотеки)
USER_TEMPLATE = (
    "Составь реферат данной статьи объёмом приблизительно {target_words} слов. "
    "Реферат должен быть написан на русском языке, оформлен как один связный абзац. "
    "Не используй маркированные списки, заголовки или ссылки. "
    "Не повторяй инструкцию. "
    "В ответе приведи только текст реферата без каких-либо вводных слов.\n\n"
    "=====\n"
    "Текст научной статьи:\n"
    "{document}\n"
    "=====\n\n"
    "{keywords_block}\n\n"
)


def build_prompt(
    theta: Theta,
    document: str,
    keywords_ranked: List[str],
) -> List[Dict[str, str]]:
    """Реализация отображения T(d, K, θ) → p из раздела 2.2.2.

    Args:
        theta: вектор управляющих параметров
        document: исходный документ d
        keywords_ranked: ключевые слова из K(d), отсортированные по убыванию
            веса w_i. Из них берутся первые theta.k.

    Returns:
        Список сообщений в формате chat template [system, user].
    """
    if theta.instruction not in INSTRUCTIONS:
        raise ValueError(f"Unknown instruction: {theta.instruction}")
    if theta.format not in FORMATS:
        raise ValueError(f"Unknown format: {theta.format}")
    if theta.k < 0:
        raise ValueError(f"k must be non-negative, got {theta.k}")

    # Отбор k ключевых слов с наибольшим весом
    selected = keywords_ranked[: theta.k] if theta.format != "FMT_NONE" else []

    # Формирование блока ключевых слов согласно текущему f
    keywords_block = FORMATS[theta.format](selected)

    # Целевая длина реферата
    target_words = theta.target_words or INSTRUCTION_DEFAULT_LENGTH[theta.instruction]

    # Сборка user-сообщения
    if keywords_block:
        user_content = USER_TEMPLATE.format(
            keywords_block=keywords_block,
            document=document,
            target_words=target_words,
        )
    else:
        user_content = USER_TEMPLATE.format(
            keywords_block="",
            document=document,
            target_words=target_words,
        ).lstrip("\n")

    system_content = INSTRUCTIONS[theta.instruction]

    return [
        {"role": "system", "content": system_content},
        {"role": "user",   "content": user_content},
    ]


# ============================================================================
# Раздел 3-bis. Edit-промпты для режима E4-rev
# ----------------------------------------------------------------------------
# Идея: в режиме «черновик → правка» на следующей итерации модель видит не
# только документ и КС, но и ПРЕДЫДУЩИЙ реферат, который надо доработать
# целевым образом (сократить / расширить / перефразировать). Это качественно
# отличается от regenerate-режима: модель не строит реферат с нуля, а правит
# уже существующий, опираясь на исходный текст.
#
# Калибровочные μ/σ/τ/q_thr_* при этом не затрагиваются - они посчитаны на
# парах (оригинал, авторский реферат), от способа машинной генерации не
# зависят. Сравнимость z-метрик между E4 и E4-rev сохраняется.
# ============================================================================

EDIT_SHORTEN = (
    "Ты - научный редактор русскоязычных публикаций. "
    "Тебе передаётся черновик реферата научной статьи и сама статья. "
    "Твоя задача - сократить черновик, сохранив главные идеи и не нарушая фактической точности. "
    "Опускай вторичные детали, иллюстративные примеры, исторические справки. "
    "Сохраняй безличный научный стиль и форму одного связного абзаца. "
    "Не вводи информацию, отсутствующую в исходном тексте."
)
EDIT_EXPAND = (
    "Ты - научный редактор русскоязычных публикаций. "
    "Тебе передаётся черновик реферата научной статьи и сама статья. "
    "Твоя задача - расширить черновик, дополнив его существенной информацией из исходного текста: "
      "уточнить постановку задачи, методы и материалы, ключевые количественные результаты и их значимость. "
    "Сохраняй безличный научный стиль и форму одного связного абзаца. "
    "Не вводи информацию, отсутствующую в исходном тексте."
)
EDIT_DEPLAGIARIZE = (
    "Ты - научный редактор русскоязычных публикаций. "
    "Тебе передаётся черновик реферата научной статьи и сама статья. "
    "В черновике обнаружено избыточное лексическое сходство с исходным текстом - фрагменты воспроизведены дословно. "
    "Твоя задача - переписать черновик собственными словами: "
      "использовать синонимические конструкции, иной порядок изложения, обобщающие переформулировки. "
    "Специальная терминология (термины, обозначения, названия методов) сохраняется в исходной форме. "
    "Смысл и фактическая точность должны быть сохранены полностью. "
    "Безличный научный стиль, форма одного связного абзаца."
)
EDIT_ENRICH_SEM = (
    "Ты - научный редактор русскоязычных публикаций. "
    "Тебе передаётся черновик реферата научной статьи и сама статья. "
    "В черновике обнаружена смысловая неполнота: ключевые содержательные компоненты раскрыты слабо. "
    "Твоя задача - дополнить черновик существенной информацией из исходного текста: "
      "постановкой задачи, описанием метода, основными результатами и их значением. "
    "Не вводи информацию, отсутствующую в исходном тексте. "
    "Безличный научный стиль, форма одного связного абзаца."
)
EDIT_ENRICH_LEX = (
    "Ты - научный редактор русскоязычных публикаций. "
    "Тебе передаётся черновик реферата научной статьи, сама статья и список ключевых терминов предметной области. "
    "В черновике обнаружена лексическая неполнота: "
      "ключевые термины автора используются недостаточно. "
    "Твоя задача - доработать черновик так, чтобы переданные ключевые термины были корректно использованы в нём в их исходной форме (без замены на общие синонимы). "
    "Безличный научный стиль, форма одного связного абзаца. "
    "Не вводи информацию, отсутствующую в исходном тексте."
)
# Скорректировать
EDIT_CALM_SEM = (
    "Ты - научный редактор русскоязычных публикаций. "
    "Тебе передаётся черновик реферата научной статьи, сама статья и список ключевых терминов предметной области. "
    "В черновике обнаружена лексическая неполнота: "
      "ключевые термины автора используются недостаточно. "
    "Твоя задача - доработать черновик так, чтобы переданные ключевые термины были корректно использованы в нём в их исходной форме (без замены на общие синонимы). "
    "Безличный научный стиль, форма одного связного абзаца. "
    "Не вводи информацию, отсутствующую в исходном тексте."
)

EDIT_INSTRUCTIONS: Dict[str, str] = {
    "EDIT_SHORTEN":      EDIT_SHORTEN,
    "EDIT_EXPAND":       EDIT_EXPAND,
    "EDIT_DEPLAGIARIZE": EDIT_DEPLAGIARIZE,
    "EDIT_ENRICH_SEM":   EDIT_ENRICH_SEM,
    "EDIT_ENRICH_LEX":   EDIT_ENRICH_LEX,
    "EDIT_CALM_SEM":     EDIT_CALM_SEM,
}

# Соответствие диагностических классов и edit-инструкций.
# Класс c1 (balanced) - петля останавливается извне, edit не нужен.
# Класс c7 (semantic reduntant) - оставляем regenerate-сброс через
# apply_policy: revise здесь рискован, т.к. сразу несколько осей сломаны.
EDIT_FOR_CLASS: Dict[int, str] = {
    2: "EDIT_DEPLAGIARIZE",
    3: "EDIT_ENRICH_SEM",
    4: "EDIT_ENRICH_LEX",
    5: "EDIT_SHORTEN",
    6: "EDIT_EXPAND",
    7: "EDIT_CALM_SEM",
}

# Безопасное умолчание: только классы, где revise заведомо выигрывает у
# regenerate без риска протечки галлюцинаций (c2 - перефраз, c5/c6 - длина).
# c3/c4 включаются явно через --revise-classes "all" / "2,3,4,5,6".
DEFAULT_REVISE_CLASSES: frozenset = frozenset({2, 5, 6})
ALL_REVISE_CLASSES: frozenset = frozenset({2, 3, 4, 5, 6, 7})


def parse_revise_classes(spec: Optional[str]) -> frozenset:
    """Парсит CLI-спецификацию множества revise-классов.

    Args:
        spec: 'safe' | 'all' | 'none' | '2,5,6' | None.
              None трактуется как 'safe'.

    Returns:
        frozenset[int] с допустимыми классами 2..7.
    """
    if spec is None or spec == "" or spec == "safe":
        return DEFAULT_REVISE_CLASSES
    if spec == "all":
        return ALL_REVISE_CLASSES
    if spec == "none":
        return frozenset()
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ci = int(part)
        except ValueError as exc:
            raise ValueError(
                f"revise-classes: ожидалось число, получено {part!r}"
            ) from exc
        if ci not in EDIT_FOR_CLASS:
            raise ValueError(
                f"revise-classes: класс c{ci} не поддерживает revise "
                f"(допустимы {sorted(EDIT_FOR_CLASS)})"
            )
        out.add(ci)
    return frozenset(out)


def select_edit_instruction(
    diagnostic_class: int,
    revise_classes: Optional[frozenset] = None,
) -> Optional[str]:
    """Возвращает ключ edit-инструкции, если для класса включён revise,
    иначе None (значит - обычный regenerate).
    """
    if not revise_classes:
        return None
    return EDIT_FOR_CLASS.get(diagnostic_class) if diagnostic_class in revise_classes else None


# Унифицированный user-шаблон для edit-режима.
# previous_summary идёт первым (он - главный объект правки), затем
# обогащающий контекст: документ и блок ключевых слов, затем явная
# постановка задачи с целевой длиной.
EDIT_USER_TEMPLATE = (
    "Доработайте черновик согласно инструкции в системном сообщении. "
    "Целевой объём итогового реферата - приблизительно {target_words} слов. "
    "Реферат должен быть оформлен как один связный абзац на русском языке в безличном научном стиле. "
    "В ответе приведите только итоговый текст реферата без пояснений, без заголовков и без дословного воспроизведения инструкции.\n\n"
    "=====\n"
    "Исходная научная статья:\n"
    "{document}\n"
    "=====\n"
    "Черновик реферата (требует правки):\n"
    "{previous_summary}\n"
    "=====\n"
    "{keywords_block}\n"
)


def build_edit_prompt(
    theta: Theta,
    document: str,
    keywords_ranked: List[str],
    previous_summary: str,
    edit_instruction: str,
) -> List[Dict[str, str]]:
    """Сборка двух-сообщенческого чата для режима E4-rev (revise предыдущего черновика).

    Отличия от build_prompt:
      - system - берётся из EDIT_INSTRUCTIONS[edit_instruction], а не из θ.instruction.
        θ.instruction в revise-итерации игнорируется намеренно: edit-инструкция
        задаёт роль редактора, что важнее, чем выбранная политикой стилистика.
      - user - содержит previous_summary + document (+ КС, если θ.format ≠ FMT_NONE).
      - target_words берётся из θ.target_words; если None - INSTRUCTION_DEFAULT_LENGTH
        для исходной θ.instruction (хранит ожидание длины из политики).

    Args:
        theta: текущий вектор управления (используется только k, format, target_words).
        document: исходный документ d.
        keywords_ranked: ключевые слова, отсортированные по убыванию веса.
        previous_summary: реферат предыдущей итерации (объект правки).
        edit_instruction: ключ из EDIT_INSTRUCTIONS.

    Returns:
        Список сообщений [system, user] в формате chat template.
    """
    if edit_instruction not in EDIT_INSTRUCTIONS:
        raise ValueError(f"Unknown edit instruction: {edit_instruction!r}")
    if theta.format not in FORMATS:
        raise ValueError(f"Unknown format: {theta.format}")
    if theta.k < 0:
        raise ValueError(f"k must be non-negative, got {theta.k}")
    if not previous_summary or not previous_summary.strip():
        raise ValueError("previous_summary не должен быть пустым в edit-режиме")

    selected = keywords_ranked[: theta.k] if theta.format != "FMT_NONE" else []
    keywords_block = FORMATS[theta.format](selected)
    if keywords_block:
        keywords_block = "\n" + keywords_block + "\n"

    target_words = theta.target_words or INSTRUCTION_DEFAULT_LENGTH[theta.instruction]

    system_content = EDIT_INSTRUCTIONS[edit_instruction]
    user_content = EDIT_USER_TEMPLATE.format(
        previous_summary=previous_summary,
        document=document,
        keywords_block=keywords_block,
        target_words=target_words,
    )
    return [
        {"role": "system", "content": system_content},
        {"role": "user",   "content": user_content},
    ]


# ============================================================================
# Раздел 4. Управляющая политика π (адаптивная версия)
# ============================================================================

def _adaptive_delta_k(z_value: float, base: int = DELTA_K_BASE) -> int:
    """Адаптивный шаг Δk, пропорциональный величине z-отклонения.

    Чем сильнее отклонение от нормы, тем агрессивнее коррекция.
    Δk_t = round(Δk_base * |z_trigger|), но не менее 2 и не более 10.
    """
    delta = round(base * abs(z_value))
    return max(2, min(delta, 10))


def _adaptive_delta_tau(z_value: float, base: float = DELTA_TAU_BASE) -> float:
    """Адаптивный шаг Δτ, пропорциональный величине z-отклонения.

    Δτ_t = Δτ_base * min(|z|, 2.0), ограничен [0.05, 0.3].
    """
    delta = base * min(abs(z_value), 2.0)
    return max(0.05, min(delta, 0.3))


def _resolve_initial_target_words(theta: Theta, theta_0: Optional[Theta]) -> int:
    """Возвращает базовый target_words для адаптивных границ политики.

    Приоритет: theta_0.target_words → theta.target_words →
    INSTRUCTION_DEFAULT_LENGTH[theta.instruction]. Это гарантирует, что
    политика всегда имеет осмысленный «масштаб» для расчёта коридора и Δw,
    даже если стартовый target не был задан явно.
    """
    if theta_0 is not None and theta_0.target_words:
        return int(theta_0.target_words)
    if theta.target_words:
        return int(theta.target_words)
    return INSTRUCTION_DEFAULT_LENGTH.get(theta.instruction, 150)


def _target_bounds(initial_tw: int) -> tuple[int, int]:
    """Адаптивные границы коридора target_words вокруг стартовой цели."""
    lo = max(int(initial_tw * TARGET_WORDS_MIN_FACTOR), TARGET_WORDS_FLOOR)
    hi = int(initial_tw * TARGET_WORDS_MAX_FACTOR)
    if hi < lo:  # защита от вырожденного случая (initial < FLOOR)
        hi = lo
    return lo, hi


def _adaptive_delta_w(z_value: float, initial_tw: int) -> int:
    """Адаптивный шаг Δw для target_words.

    Базовый размер шага пропорционален стартовой цели (DW_BASE_FRACTION),
    а сила шага — z-отклонению (как у Δk и Δτ). Минимум — 5 слов: меньше
    не имеет смысла на фоне дисперсии генерации.
    """
    dw_base = max(5, int(initial_tw * DW_BASE_FRACTION))
    return round(dw_base * min(abs(z_value), 2.0))


def apply_policy(
    theta: Theta,
    diagnostic_class: int,
    z_lex: float = 0.0,
    z_sem: float = 0.0,
    z_comp: float = 0.0,
    class_history: Optional[List[int]] = None,
    theta_0: Optional[Theta] = None,
) -> Theta:
    """Реализация функции ψ(θ, π(c)) из таблицы раздела 2.2.6.

    Адаптивная версия с:
    - Δk пропорциональным z-отклонению (вместо фиксированного Δk=5)
    - Δτ пропорциональным z-отклонению
    - Δw пропорциональным z-отклонению И стартовой цели (см. _adaptive_delta_w)
    - Границами коридора target_words относительно стартовой цели (см. _target_bounds)
    - Защитой от зацикливания между классами

    Args:
        theta: текущий вектор параметров
        diagnostic_class: индекс класса c ∈ {1, ..., 7}
        z_lex: z-отклонение лексической метрики
        z_sem: z-отклонение семантической метрики
        z_comp: z-отклонение коэффициента сжатия
        class_history: история диагностических классов предыдущих итераций
        theta_0: стартовая θ для расчёта адаптивных границ target_words.
            Если не задано — используется theta.target_words или дефолт
            инструкции.

    Returns:
        Новый Theta с скорректированными параметрами.
    """
    new = Theta(**theta.to_dict())

    # Адаптивный коридор target_words для всех веток политики.
    initial_tw = _resolve_initial_target_words(theta, theta_0)
    tw_min, tw_max = _target_bounds(initial_tw)

    if diagnostic_class == 1:
        # Сбалансированный - контур должен быть остановлен снаружи
        return new

    # --- Защита от зацикливания ---
    # Различаем два паттерна:
    #   (а) осциллирующая пара классов, напр. (2,3) - политика «пинг-понгует»,
    #       смягчаем шаг, чтобы не раскачивать θ;
    #   (б) застой на одном классе (c,c) - сам факт указывает, что текущая
    #       ветка политики недостаточна; в этом случае НЕ смягчаем, а
    #       позволяем веткам ниже варьировать формат/направление.
    oscillating = False
    stuck_on_class = False
    if class_history and len(class_history) >= 1:
        prev = class_history[-1]
        osc_pairs = {(2, 3), (3, 2), (2, 4), (4, 2), (5, 6), (6, 5)}
        if (prev, diagnostic_class) in osc_pairs:
            oscillating = True
        elif prev == diagnostic_class:
            stuck_on_class = True

    if diagnostic_class == 2:  # Копирование
        new.instruction = "INSTR_PARAPHRASE"
        # При застое чередуем формат - иначе при каждом повторе та же подача КС
        new.format = "FMT_INSTRUCTION" if (stuck_on_class and theta.format == "FMT_LIST") else "FMT_LIST"
        dk = _adaptive_delta_k(z_lex)
        dt = _adaptive_delta_tau(z_lex)
        if oscillating:
            dk = dk // 2
            dt = dt / 2
        new.k = max(K_MIN, theta.k - dk)
        new.temperature = min(TAU_MAX, theta.temperature + dt)

    elif diagnostic_class == 3:  # Семантическая неполнота
        new.instruction = "INSTR_TERMS"
        # При застое чередуем FMT_GLOSSARY ↔ FMT_WEIGHTED (разная структура подачи)
        if stuck_on_class and theta.format == "FMT_GLOSSARY":
            new.format = "FMT_WEIGHTED"
        else:
            new.format = "FMT_GLOSSARY"
        dk = _adaptive_delta_k(z_sem)
        if oscillating:
            dk = dk // 2
        new.k = min(K_MAX, theta.k + dk)
        # τ не переприсваиваем жёстко - слегка снижаем для детерминированности
        dt = _adaptive_delta_tau(z_sem) / 2
        new.temperature = max(TAU_MIN, theta.temperature - dt)

    elif diagnostic_class == 4:  # Лексическая неполнота
        new.instruction = "INSTR_PRESERVE"
        # При застое чередуем FMT_VERBATIM ↔ FMT_GLOSSARY
        if stuck_on_class and theta.format == "FMT_VERBATIM":
            new.format = "FMT_GLOSSARY"
        else:
            new.format = "FMT_VERBATIM"
        dk = _adaptive_delta_k(z_lex)  # |z_lex| - абсолютная величина, направление учли
        if oscillating:
            dk = dk // 2
        new.k = min(K_MAX, theta.k + dk)
        # Даём модели больше места под включение терминов: маленький
        # положительный шаг (15% базы) вверх по target.
        current_tw = theta.target_words or initial_tw
        bump = max(5, int(initial_tw * 0.10))
        new.target_words = min(tw_max, current_tw + bump)
        # Мягко понижаем τ для стабильности употребления терминов
        dt = _adaptive_delta_tau(z_lex) / 2
        new.temperature = max(TAU_MIN, theta.temperature - dt)

    elif diagnostic_class == 5:  # Информационная избыточность (реферат слишком длинный)
        new.instruction = "INSTR_CONCISE"
        current_tw = theta.target_words or initial_tw
        # Инкрементальный шаг Δw, пропорциональный отклонению И стартовой цели
        dw = _adaptive_delta_w(z_comp, initial_tw)
        if oscillating:
            dw = dw // 2
        new.target_words = max(tw_min, current_tw - dw)
        dk = _adaptive_delta_k(z_comp)
        if oscillating:
            dk = dk // 2
        new.k = max(K_MIN, theta.k - dk)
        # τ не трогаем - сжатие задаётся длиной и инструкцией, не температурой

    elif diagnostic_class == 6:  # Информационная недостаточность (реферат слишком короткий)
        new.instruction = "INSTR_EXPAND"
        current_tw = theta.target_words or initial_tw
        dw = _adaptive_delta_w(z_comp, initial_tw)
        if oscillating:
            dw = dw // 2
        new.target_words = min(tw_max, current_tw + dw)
        dk = _adaptive_delta_k(z_comp)
        if oscillating:
            dk = dk // 2
        new.k = min(K_MAX, theta.k + dk)
        # τ не переприсваиваем

    elif diagnostic_class == 7:  # Комбинированная аномалия
        # Стратегия: первый вызов - сброс в θ_safe; дальнейшие вызовы
        # (stuck на c7 или приход в c7 из θ_safe) - ротация по цепочке
        # форматов + постепенный рост τ. Это гарантирует, что повторные
        # аномалии не застывают в одном θ, а перебирают альтернативные
        # профили подачи КС.
        c7_chain = ["FMT_LIST", "FMT_INSTRUCTION", "FMT_WEIGHTED",
                    "FMT_GLOSSARY", "FMT_VERBATIM"]
        safe_same = (
            theta.instruction == "INSTR_NEUTRAL"
            and theta.format == "FMT_LIST"
            and theta.k == 15
            and abs(theta.temperature - 0.3) < 1e-4
            and theta.target_words is None
        )
        n_c7 = sum(1 for c in (class_history or []) if c == 7)
        new.instruction = "INSTR_NEUTRAL"

        if n_c7 == 0 and not safe_same:
            # Первый вызов c7 и θ ≠ safe - выполняем сброс в θ_safe.
            new.format = "FMT_LIST"
            new.k = 15
            new.temperature = 0.3
            new.target_words = None
        else:
            # Второй+ вызов c7 (или θ уже равен safe) - ротация формата
            # и постепенный разогрев. Индекс в c7_chain выбирается из
            # числа уже встречавшихся c7 в истории так, чтобы каждый новый
            # заход гарантированно давал другой format.
            idx = (n_c7 + (0 if safe_same else 1)) % len(c7_chain)
            new.format = c7_chain[idx]
            # k варьируется вокруг safe-значения 15
            new.k = 15 + 5 * ((idx % 3) - 1)  # {10, 15, 20}
            # τ мягко растёт: 0.3, 0.4, 0.5, 0.5, 0.5 (потолок TAU_MAX-0.2)
            new.temperature = min(0.5, 0.3 + 0.1 * idx)
            # target_words возвращаем к стартовой цели (а не к жёстким 150),
            # чтобы политика не уводила длину прочь от пользовательского запроса
            # на 800-словных сценариях.
            new.target_words = initial_tw

    return new


# ============================================================================
# Раздел 5. Точки входа и утилиты
# ============================================================================

def get_initial_theta() -> Theta:
    """θ_0 - начальная точка Алгоритма 2.1."""
    return Theta(
        instruction="INSTR_NEUTRAL",
        format="FMT_LIST",
        k=15,
        temperature=0.3,
        target_words=None,
    )


def get_baseline_theta() -> Theta:
    """Конфигурация для блока E2 (без ключевых слов)."""
    return Theta(
        instruction="INSTR_NEUTRAL",
        format="FMT_NONE",
        k=0,
        temperature=0.5,
        target_words=None,
    )


def get_safe_theta() -> Theta:
    """θ_safe - безопасная точка для сброса при аномалии."""
    return get_initial_theta()


def extract_keyword_strings(
    keywords_db: List[Dict[str, Any]],
    max_keywords: int = 30,
    min_score: float = 0.0,
) -> List[str]:
    """Извлекает строки ключевых слов из формата БД в формат prompt_library.

    Преобразует [{"word": str, "weight": float|None}, ...] → [str, ...]
    отсортированные по убыванию веса.

    Args:
        keywords_db: ключевые слова в формате db_reader
        max_keywords: максимум слов для отбора
        min_score: минимальный вес (0.0 = без фильтрации)

    Returns:
        Список строк ключевых слов, отсортированных по убыванию веса.
    """
    filtered = keywords_db[:max_keywords]
    if min_score > 0:
        filtered = [
            kw for kw in filtered
            if kw.get("weight") is None or kw["weight"] >= min_score
        ]

    # Сортировка по весу (убывание), авторские (weight=None) - первые
    filtered.sort(
        key=lambda x: x.get("weight") if x.get("weight") is not None else 999,
        reverse=True,
    )

    return [kw["word"] for kw in filtered]


# ============================================================================
# Раздел 6. Самотест
# ============================================================================

if __name__ == "__main__":
    # --- Тест build_prompt ---
    theta0 = get_initial_theta()
    keywords = [
        "семантический поиск",
        "векторное представление",
        "нейронная сеть",
        "обучение без учителя",
        "информационный поиск",
    ] * 4  # 20 ключевых слов
    document = "Краткий пример научной статьи..."

    messages = build_prompt(theta0, document, keywords)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "семантический поиск" in messages[1]["content"]
    assert "150" in messages[1]["content"]  # target_words
    print("OK: build_prompt - базовый тест")

    # --- Тест baseline (без ключевых слов) ---
    theta_base = get_baseline_theta()
    messages_base = build_prompt(theta_base, document, keywords)
    assert "семантический поиск" not in messages_base[1]["content"]
    print("OK: build_prompt - baseline без ключевых слов")

    # --- Тест apply_policy: семантическая неполнота ---
    theta1 = apply_policy(theta0, diagnostic_class=3, z_sem=-1.5)
    assert theta1.instruction == "INSTR_TERMS"
    assert theta1.format == "FMT_GLOSSARY"
    expected_dk = max(2, min(round(DELTA_K_BASE * 1.5), 10))  # 8
    assert theta1.k == theta0.k + expected_dk
    print(f"OK: apply_policy c3 - k: {theta0.k} → {theta1.k} (Δk={expected_dk})")

    # --- Тест apply_policy: копирование ---
    theta2 = apply_policy(theta0, diagnostic_class=2, z_lex=2.0)
    assert theta2.instruction == "INSTR_PARAPHRASE"
    assert theta2.temperature > theta0.temperature
    print(f"OK: apply_policy c2 - τ: {theta0.temperature} → {theta2.temperature}")

    # --- Тест защиты от зацикливания ---
    theta3 = apply_policy(
        theta0, diagnostic_class=3, z_sem=-1.5,
        class_history=[3, 2],  # осцилляция 2→3
    )
    theta3_no_osc = apply_policy(
        theta0, diagnostic_class=3, z_sem=-1.5,
        class_history=[],
    )
    assert theta3.k <= theta3_no_osc.k  # смягчённая коррекция
    print(f"OK: anti-cycling - k без осц.: {theta3_no_osc.k}, с осц.: {theta3.k}")

    # --- Тест адаптивного Δk ---
    dk_small = _adaptive_delta_k(0.5)
    dk_large = _adaptive_delta_k(2.0)
    assert dk_small < dk_large
    print(f"OK: adaptive Δk - z=0.5→Δk={dk_small}, z=2.0→Δk={dk_large}")

    # --- Тест extract_keyword_strings ---
    kw_db = [
        {"word": "NLP", "weight": 0.9},
        {"word": "токен", "weight": 0.3},
        {"word": "модель", "weight": 0.1},
    ]
    strings = extract_keyword_strings(kw_db, min_score=0.2)
    assert strings == ["NLP", "токен"], f"Expected ['NLP', 'токен'], got {strings}"
    strings_all = extract_keyword_strings(kw_db, min_score=0.0)
    assert len(strings_all) == 3
    print("OK: extract_keyword_strings")

    # --- Тест аномалии (сброс) ---
    theta_anom = apply_policy(theta2, diagnostic_class=7)
    assert theta_anom.instruction == "INSTR_NEUTRAL"
    assert theta_anom.k == 15
    assert theta_anom.temperature == 0.3
    print("OK: apply_policy c7 - сброс в θ_safe")

    # --- Тест apply_policy c4 (лексическая неполнота) ---
    # Ранее была no-op: только меняла instruction/format; теперь имеет Δk и Δwords.
    theta_c4_1 = apply_policy(theta0, diagnostic_class=4, z_lex=-1.5)
    assert theta_c4_1.instruction == "INSTR_PRESERVE"
    assert theta_c4_1.format == "FMT_VERBATIM"
    assert theta_c4_1.k > theta0.k, f"c4 должен увеличивать k, got {theta_c4_1.k}"
    assert theta_c4_1.target_words is not None and theta_c4_1.target_words > 150
    assert theta_c4_1.temperature < theta0.temperature, "c4 должен мягко понижать τ"
    print(f"OK: apply_policy c4 - k: {theta0.k}→{theta_c4_1.k}, "
          f"words→{theta_c4_1.target_words}, τ: {theta0.temperature}→{theta_c4_1.temperature:.3f}")

    # c4 повторно (застой на классе) → формат переключается на FMT_GLOSSARY
    theta_c4_2 = apply_policy(
        theta_c4_1, diagnostic_class=4, z_lex=-1.2,
        class_history=[4],  # предыдущий класс тоже 4 → stuck_on_class
    )
    assert theta_c4_2.format == "FMT_GLOSSARY", \
        f"c4-stuck должен переключать формат на FMT_GLOSSARY, got {theta_c4_2.format}"
    assert theta_c4_2.to_dict() != theta_c4_1.to_dict(), \
        "c4 при повторе должна менять хотя бы один параметр"
    print(f"OK: apply_policy c4 stuck - format {theta_c4_1.format}→{theta_c4_2.format}")

    # --- Тест apply_policy c5 (избыточность) ---
    theta_c5_1 = apply_policy(theta0, diagnostic_class=5, z_comp=1.8)
    assert theta_c5_1.instruction == "INSTR_CONCISE"
    tw_base = INSTRUCTION_DEFAULT_LENGTH["INSTR_NEUTRAL"]  # 150 - база для θ_0
    assert theta_c5_1.target_words < tw_base, \
        f"c5 должен снижать target_words (base={tw_base}), got {theta_c5_1.target_words}"
    assert theta_c5_1.k < theta0.k, "c5 должен уменьшать k"
    # Повторное применение c5 должно снова снизить words/k - не идемпотентно
    theta_c5_2 = apply_policy(
        theta_c5_1, diagnostic_class=5, z_comp=1.5,
        class_history=[5],
    )
    assert theta_c5_2.target_words < theta_c5_1.target_words or theta_c5_2.k < theta_c5_1.k, \
        "c5 при повторе должна продолжать снижать words или k"
    print(f"OK: apply_policy c5 - words: {tw_base}→{theta_c5_1.target_words}→{theta_c5_2.target_words}, "
          f"k: {theta0.k}→{theta_c5_1.k}→{theta_c5_2.k}")

    # --- Тест apply_policy c7 (повторная аномалия - эскалация) ---
    # Первый вызов - сброс в θ_safe
    theta_c7_1 = apply_policy(theta_c4_1, diagnostic_class=7)
    assert theta_c7_1.instruction == "INSTR_NEUTRAL" and theta_c7_1.format == "FMT_LIST"
    # Повторный вызов из θ_safe (stuck или safe_same) - альтернативный профиль
    theta_c7_2 = apply_policy(
        theta_c7_1, diagnostic_class=7,
        class_history=[7],
    )
    assert theta_c7_2.format == "FMT_INSTRUCTION", \
        f"c7-stuck должен уходить в FMT_INSTRUCTION, got {theta_c7_2.format}"
    assert theta_c7_2.to_dict() != theta_c7_1.to_dict(), \
        "c7 при повторе должна давать другой профиль"
    print(f"OK: apply_policy c7 escalation - "
          f"{theta_c7_1.format}→{theta_c7_2.format}, "
          f"τ={theta_c7_1.temperature}→{theta_c7_2.temperature}")

    # --- Тест: τ не сбрасывается жёстко в c3/c4/c5/c6 ---
    # Накачиваем τ высоко через c2, потом c3 не должен её обнулять до 0.3
    theta_hot = apply_policy(theta0, diagnostic_class=2, z_lex=2.0)
    assert theta_hot.temperature > 0.3
    theta_after_c3 = apply_policy(theta_hot, diagnostic_class=3, z_sem=-1.0)
    assert abs(theta_after_c3.temperature - 0.3) > 1e-4, \
        f"c3 не должна жёстко переприсваивать τ в 0.3, got {theta_after_c3.temperature}"
    # Допустимо слегка снизить, но не обнулить до дефолта
    assert theta_after_c3.temperature > 0.3 or theta_after_c3.temperature < theta_hot.temperature
    print(f"OK: τ не сбрасывается жёстко - c2: 0.3→{theta_hot.temperature:.3f}, "
          f"c3: →{theta_after_c3.temperature:.3f}")

    # --- Тест: детект застоя на одном классе через class_history ---
    # (4,4) раньше не попадал в osc_pairs - проверим, что теперь политика
    # реально меняет θ при повторном c4 (через чередование формата).
    theta_stuck_a = apply_policy(theta0, diagnostic_class=4, z_lex=-1.0)
    theta_stuck_b = apply_policy(
        theta_stuck_a, diagnostic_class=4, z_lex=-1.0,
        class_history=[4],
    )
    assert theta_stuck_a.to_dict() != theta_stuck_b.to_dict(), \
        "θ должна меняться при последовательном c4→c4"
    print("OK: застой на c4 - θ всё равно эволюционирует")

    print("\n=== Все тесты prompt_library пройдены ===")
