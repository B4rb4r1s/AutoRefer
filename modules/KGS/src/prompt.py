"""prompt.py — шаблон запроса T(d, K, θ) (бриф §2).

Собирает запрос из системного сообщения (инструкция ι из реестра) и
пользовательского (целевая длина s, текст документа d, блок первых k терминов
множества K в формате f). Возвращает список чат-сообщений `[system, user]` —
**backend-агностично**: чат-шаблон конкретной модели применяет генератор
(Transformers через `apply_chat_template`; Ollama — на стороне сервиса).

Режим ревизии (E5): `build_revise_prompt` дополнительно передаёт предыдущий
реферат для направленной доработки (бриф §5). Никакой математики метрики.
Логика — перенос из `.old/KGS/src/prompt_library.py` под новый θ и реестры.
"""

from __future__ import annotations

from typing import Dict, List

from .registries import default_length_for, get_instruction, render_keywords
from .schemas import Theta

# Общая «шапка» пользовательского сообщения (однопроходная генерация).
_USER_HEAD = (
    "Составь реферат данной статьи объёмом приблизительно {target_words} слов. "
    "Реферат должен быть написан на русском языке, оформлен как один связный абзац. "
    "Не используй маркированные списки, заголовки или ссылки. Не повторяй инструкцию. "
    "В ответе приведи только текст реферата без каких-либо вводных слов.\n\n"
    "=====\n"
    "Текст научной статьи:\n"
    "{document}\n"
    "====="
)

# Пользовательское сообщение режима ревизии (E5): правка предыдущего черновика.
_REVISE_HEAD = (
    "Доработай черновик реферата в соответствии с требованиями из системного "
    "сообщения. Целевой объём итогового реферата — приблизительно {target_words} "
    "слов. Реферат — один связный абзац на русском языке в безличном научном "
    "стиле; без списков, заголовков и ссылок. В ответе приведи только итоговый "
    "текст реферата без пояснений.\n\n"
    "=====\n"
    "Исходная научная статья:\n"
    "{document}\n"
    "=====\n"
    "Черновик реферата (требует доработки):\n"
    "{previous_summary}\n"
    "====="
)


def _select_keywords(theta: Theta, keywords: List[str]) -> List[str]:
    """Первые k терминов K (по убыванию веса). FMT_NONE → терминов нет."""
    if theta.fmt == "FMT_NONE":
        return []
    return keywords[: theta.k]


def _target_words(theta: Theta) -> int:
    """Целевая длина s: из θ, иначе дефолт инструкции (бриф §2)."""
    return theta.target_words or default_length_for(theta.instruction)


def _system(theta: Theta) -> str:
    """Системная инструкция ι: пользовательский текст (override) или из реестра."""
    return theta.instruction_text or get_instruction(theta.instruction)


def _render_block(theta: Theta, selected: List[str]) -> str:
    """Блок терминов: пользовательский шаблон ({keywords}) или штатный формат f."""
    if not selected:
        return ""
    if theta.format_template:
        joined = "; ".join(selected)
        tpl = theta.format_template
        return tpl.replace("{keywords}", joined) if "{keywords}" in tpl \
            else f"{tpl.rstrip()} {joined}"
    return render_keywords(theta.fmt, selected)


def _messages(system: str, user_head: str, keywords_block: str, **fmt) -> List[Dict[str, str]]:
    user = user_head.format(**fmt)
    if keywords_block:
        user = f"{user}\n\n{keywords_block}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def build_prompt(
    theta: Theta,
    document: str,
    keywords: List[str],
) -> List[Dict[str, str]]:
    """T(d, K, θ) → чат-сообщения [system, user] (однопроходная генерация)."""
    keywords_block = _render_block(theta, _select_keywords(theta, keywords))
    return _messages(
        system=_system(theta),
        user_head=_USER_HEAD,
        keywords_block=keywords_block,
        target_words=_target_words(theta),
        document=document,
    )


def build_revise_prompt(
    theta: Theta,
    document: str,
    keywords: List[str],
    previous_summary: str,
) -> List[Dict[str, str]]:
    """Запрос режима ревизии (E5): правка предыдущего реферата (бриф §5)."""
    if not previous_summary or not previous_summary.strip():
        raise ValueError("previous_summary не должен быть пустым в режиме ревизии")
    keywords_block = _render_block(theta, _select_keywords(theta, keywords))
    return _messages(
        system=_system(theta),
        user_head=_REVISE_HEAD,
        keywords_block=keywords_block,
        target_words=_target_words(theta),
        document=document,
        previous_summary=previous_summary,
    )
