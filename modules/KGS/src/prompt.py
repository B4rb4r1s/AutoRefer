"""prompt.py — шаблон запроса T(d, K, θ) (бриф §2).

Собирает запрос из системного сообщения (инструкция ι из реестра) и
пользовательского (целевая длина s, текст документа d, блок первых k терминов
множества K в формате f). Оба сообщения переопределяются из θ: системное —
`instruction_text`, пользовательское — `user_template`. Возвращает список
чат-сообщений `[system, user]` —
**backend-агностично**: чат-шаблон конкретной модели применяет генератор
(Transformers через `apply_chat_template`; Ollama — на стороне сервиса).

Режим ревизии (E5): `build_revise_prompt` дополнительно передаёт предыдущий
реферат для направленной доработки (бриф §5). Никакой математики метрики.
Логика — перенос из `.old/KGS/src/prompt_library.py` под новый θ и реестры.
"""

from __future__ import annotations

import json
from typing import Dict, List

from .registries import default_length_for, get_instruction, render_keywords
from .schemas import RunPrompts, Theta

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

# Английские «шапки» пользовательского сообщения (реферирование на EN).
_USER_HEAD_EN = (
    "Write an abstract of the article below, approximately {target_words} words long. "
    "The abstract must be written in English and formatted as a single coherent paragraph. "
    "Do not use bulleted lists, headings or references. Do not repeat the instruction. "
    "Return only the abstract text, without any introductory words.\n\n"
    "=====\n"
    "Scientific article text:\n"
    "{document}\n"
    "====="
)
_REVISE_HEAD_EN = (
    "Refine the draft abstract in accordance with the requirements in the system message. "
    "The target length of the final abstract is approximately {target_words} words. "
    "The abstract is a single coherent paragraph in English in an impersonal scientific "
    "style; without lists, headings or references. Return only the final abstract text, "
    "without explanations.\n\n"
    "=====\n"
    "Source scientific article:\n"
    "{document}\n"
    "=====\n"
    "Draft abstract (to be refined):\n"
    "{previous_summary}\n"
    "====="
)

_HEADS = {"ru": (_USER_HEAD, _REVISE_HEAD), "en": (_USER_HEAD_EN, _REVISE_HEAD_EN)}
_ASPECT_PROMPTS = {
    "ru": (
        "Предметная область",
        "Если в пользовательском сообщении задана предметная область, сосредоточь "
        "реферат на относящихся к ней целях, методах, результатах и выводах статьи. "
        "Оставь только необходимый контекст. Используй предложенные ключевые термины "
        "лишь там, где они относятся к этой области, даже если другие указания требуют "
        "включить весь список. Опирайся на исходную статью. Если сведений по этой "
        "области в ней нет, прямо укажи на это в ответе.",
    ),
    "en": (
        "Subject area",
        "If the user message specifies a subject area, focus the abstract on the "
        "article's objectives, methods, results and conclusions relevant to that area. "
        "Keep only essential context. Use supplied keywords only where relevant to "
        "that area, even if other instructions ask to include every keyword. Base the "
        "abstract on the source article. If it contains no information about that "
        "area, say so explicitly in the response.",
    ),
}


def _select_keywords(theta: Theta, keywords: List[str]) -> List[str]:
    """Первые k терминов K (по убыванию веса). FMT_NONE → терминов нет."""
    if theta.fmt == "FMT_NONE":
        return []
    return keywords[: theta.k]


def _target_words(theta: Theta) -> int:
    """Целевая длина s: из θ, иначе дефолт инструкции (бриф §2)."""
    return theta.target_words or default_length_for(theta.instruction)


def _system(theta: Theta, lang: str) -> str:
    """Системная инструкция ι: пользовательский текст (override) или из реестра."""
    return theta.instruction_text or get_instruction(theta.instruction, lang)


def _render_block(theta: Theta, selected: List[str], lang: str) -> str:
    """Блок терминов: пользовательский шаблон ({keywords}) или штатный формат f."""
    if not selected:
        return ""
    if theta.format_template:
        joined = "; ".join(selected)
        tpl = theta.format_template
        return tpl.replace("{keywords}", joined) if "{keywords}" in tpl \
            else f"{tpl.rstrip()} {joined}"
    return render_keywords(theta.fmt, selected, lang)


def _user(theta: Theta, user_head: str, **fmt) -> str:
    """Пользовательское сообщение: шаблон из θ (override) или штатная «шапка».

    В шаблоне оператора плейсхолдеры ({target_words}, {document}) подставляются
    простой заменой, а не `str.format`: посторонние фигурные скобки в свободном
    тексте не должны ронять сборку запроса. Если {document} не упомянут, текст
    документа дописывается в конец — иначе модель получила бы задание без него.
    """
    if not theta.user_template:
        return user_head.format(**fmt)
    user = theta.user_template
    for key, value in fmt.items():
        user = user.replace("{" + key + "}", str(value))
    if "{document}" not in theta.user_template:
        user = f"{user}\n\n=====\n{fmt['document']}\n====="
    return user


def _messages(system: str, user: str, keywords_block: str, *,
              lang: str, aspect: str | None, prompts: RunPrompts | None,
              target_words: int) -> List[Dict[str, str]]:
    if prompts:
        system = prompts.system or system
        if prompts.user:
            label = "Additional requirements" if lang == "en" else "Дополнительные требования"
            requirements = prompts.user.replace("{target_words}", str(target_words))
            user = f"{label}:\n{requirements}\n\n{user}"
    if aspect is not None:
        label, instruction = _ASPECT_PROMPTS.get(lang, _ASPECT_PROMPTS["ru"])
        system = f"{system}\n\n{instruction}"
        user = f"{label}: {json.dumps(aspect, ensure_ascii=False)}\n\n{user}"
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
    lang: str = "ru",
    *,
    aspect: str | None = None,
    prompts: RunPrompts | None = None,
) -> List[Dict[str, str]]:
    """T(d, K, θ) → чат-сообщения [system, user] (однопроходная генерация).

    ``lang`` (ru|en) выбирает язык инструкции ι, «шапки» запроса и формата f
    (EN-реферирование). Выделение терминов остаётся русским — при lang=en
    реферирование обычно идёт без ключевых слов (keywords=[]).

    θ.user_template, если задан, заменяет «шапку» целиком (см. `_user`)."""
    user_head = _HEADS.get(lang, _HEADS["ru"])[0]
    target_words = _target_words(theta)
    keywords_block = _render_block(theta, _select_keywords(theta, keywords), lang)
    return _messages(
        system=_system(theta, lang),
        user=_user(theta, user_head,
                   target_words=target_words, document=document),
        keywords_block=keywords_block,
        lang=lang,
        aspect=aspect,
        prompts=prompts,
        target_words=target_words,
    )


def build_revise_prompt(
    theta: Theta,
    document: str,
    keywords: List[str],
    previous_summary: str,
    lang: str = "ru",
    *,
    aspect: str | None = None,
    prompts: RunPrompts | None = None,
) -> List[Dict[str, str]]:
    """Запрос режима ревизии (E5): правка предыдущего реферата (бриф §5).

    «Шапка» ревизии передаёт черновик и при наличии дополняется prompts.user."""
    if not previous_summary or not previous_summary.strip():
        raise ValueError("previous_summary не должен быть пустым в режиме ревизии")
    user_head = _HEADS.get(lang, _HEADS["ru"])[1]
    target_words = _target_words(theta)
    keywords_block = _render_block(theta, _select_keywords(theta, keywords), lang)
    return _messages(
        system=_system(theta, lang),
        user=user_head.format(
            target_words=target_words,
            document=document,
            previous_summary=previous_summary,
        ),
        keywords_block=keywords_block,
        lang=lang,
        aspect=aspect,
        prompts=prompts,
        target_words=target_words,
    )
