"""
prompt.py — Сборка системного промпта и сообщений ChatML для KGS.
"""

from __future__ import annotations

from typing import List, Dict, Optional

from src.config import PromptConfig, KeywordsConfig


def format_keywords(
    keywords: list[dict],
    max_keywords: int = 20,
    min_score: float = 0.0,
) -> str:
    """Форматирует ключевые слова из БД в строку для промпта.

    Вход: list of {"word": str, "weight": float | None, ...}
    Выход: "слово1 (0.85), слово2 (0.62), ..."
           или "слово1, слово2, ..." для авторских (weight=None)
    """
    if not keywords:
        return ""

    filtered = keywords[:max_keywords]
    if min_score > 0:
        filtered = [
            kw for kw in filtered
            if kw.get("weight") is None or kw["weight"] >= min_score
        ]

    parts = []
    for kw in filtered:
        word = kw.get("word", "")
        weight = kw.get("weight")
        if weight is not None:
            parts.append(f"{word} ({weight:.2f})")
        else:
            parts.append(word)

    return ", ".join(parts)


def build_system_prompt(
    prompt_cfg: PromptConfig,
    use_keywords: bool = True,
) -> str:
    """Собирает системный промпт с/без блока про ключевые слова."""
    prompt = prompt_cfg.system_prompt_base.strip()
    if use_keywords:
        prompt += "\n" + prompt_cfg.system_prompt_keywords_addendum.strip()
    return prompt


def build_messages(
    text: str,
    keywords_str: str,
    system_prompt: str,
) -> List[Dict[str, str]]:
    """Строит список сообщений в формате ChatML."""
    user_content = ""
    if keywords_str:
        user_content += f"Ключевые слова: {keywords_str}\n\n"
    user_content += f"Текст статьи:\n{text}"

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def _safe_apply_chat_template(tokenizer, messages, **kwargs):
    """Вызывает apply_chat_template, игнорируя неподдерживаемые параметры."""
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        # Убираем enable_thinking если модель не поддерживает
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def truncate_text_to_fit(
    tokenizer,
    text: str,
    keywords_str: str,
    system_prompt: str,
    max_seq_len: int,
    reserve_tokens: int = 100,
    enable_thinking: bool = False,
) -> str:
    """Обрезает текст статьи, чтобы полный промпт влезал в max_seq_len.

    Сначала измеряет длину «обёртки» (system prompt + keywords + ChatML теги),
    затем обрезает текст, чтобы суммарно не превышать лимит.
    """
    shell_messages = build_messages("", keywords_str, system_prompt)
    chat_kwargs = dict(tokenize=False, add_generation_prompt=True)
    if not enable_thinking:
        chat_kwargs["enable_thinking"] = False
    shell_text = _safe_apply_chat_template(tokenizer, shell_messages, **chat_kwargs)
    shell_tokens = len(tokenizer.encode(shell_text, add_special_tokens=False))

    available = max_seq_len - shell_tokens - reserve_tokens
    if available <= 0:
        available = 512

    text_ids = tokenizer.encode(text, add_special_tokens=False)
    if len(text_ids) <= available:
        return text

    truncated_ids = text_ids[:available]
    truncated_text = tokenizer.decode(truncated_ids, skip_special_tokens=True)

    # Обрезаем до последнего полного предложения
    last_period = -1
    for i in range(len(truncated_text) - 1, max(0, len(truncated_text) - 200), -1):
        if truncated_text[i] in ".!?":
            last_period = i
            break

    if last_period > len(truncated_text) * 0.8:
        truncated_text = truncated_text[: last_period + 1]

    return truncated_text


def trim_to_last_sentence(text: str) -> str:
    """Обрезает текст до последнего полного предложения."""
    text = text.strip()
    if not text:
        return text
    if text[-1] in ".!?":
        return text

    for i in range(len(text) - 1, -1, -1):
        if text[i] in ".!?":
            return text[: i + 1]

    return text
