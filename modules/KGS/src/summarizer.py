"""
summarizer.py — Ядро генерации рефератов для KGS.

Используется и batch-обработкой (generate.py), и одиночным инференсом (infer.py),
и итеративным генератором (iterative_summarizer.py).

Предоставляет два интерфейса:
  - generate_summary(): оригинальный, работает через prompt.py + Config
  - generate_summary_from_theta(): новый, работает через prompt_library.Theta
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import Config
from src.prompt import (
    format_keywords,
    build_system_prompt,
    build_messages,
    truncate_text_to_fit,
    trim_to_last_sentence,
)
from src.prompt_library import Theta, build_prompt, build_edit_prompt

logger = logging.getLogger(__name__)


@dataclass
class SummaryResult:
    """Результат генерации реферата."""
    text: str
    keywords_used: str
    prompt_tokens: int
    generated_length: int


def _get_eos_token_id(tokenizer: AutoTokenizer) -> int:
    """Определяет eos_token_id для генерации.

    Qwen-модели используют <|im_end|>, остальные — стандартный eos_token.
    """
    # Qwen-семейство
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id != tokenizer.unk_token_id:
        return im_end_id
    return tokenizer.eos_token_id


@torch.inference_mode()
def generate_summary(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    text: str,
    keywords: list[dict],
    cfg: Config,
    use_keywords: bool = True,
) -> SummaryResult:
    """Генерирует реферат для одного документа.

    Args:
        model: загруженная LLM
        tokenizer: токенизатор
        text: текст статьи (clean_text или full_text)
        keywords: список ключевых слов [{"word": str, "weight": float | None}, ...]
        cfg: конфигурация
        use_keywords: использовать ли ключевые слова в промпте

    Returns:
        SummaryResult с текстом реферата и метаинформацией
    """
    # Форматируем ключевые слова
    if use_keywords and keywords:
        keywords_str = format_keywords(
            keywords, cfg.keywords.max_keywords, cfg.keywords.min_score,
        )
    else:
        keywords_str = ""

    # Собираем системный промпт
    system_prompt = build_system_prompt(
        cfg.prompt, use_keywords=bool(keywords_str),
    )

    # Обрезаем текст до допустимой длины
    text = truncate_text_to_fit(
        tokenizer=tokenizer,
        text=text,
        keywords_str=keywords_str,
        system_prompt=system_prompt,
        max_seq_len=cfg.model.max_seq_len,
        reserve_tokens=cfg.generation.max_new_tokens,
        enable_thinking=cfg.model.enable_thinking,
    )

    # Строим сообщения и токенизируем
    messages = build_messages(text, keywords_str, system_prompt)

    # enable_thinking: Qwen3 поддерживает "режим размышлений";
    # если модель не поддерживает этот параметр — передаём без него
    chat_kwargs = dict(tokenize=False, add_generation_prompt=True)
    if not cfg.model.enable_thinking:
        chat_kwargs["enable_thinking"] = False

    try:
        prompt_text = tokenizer.apply_chat_template(messages, **chat_kwargs)
    except TypeError:
        # Модель не поддерживает enable_thinking (Qwen2.5, Gemma и др.)
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    # Некоторые модели (GigaChat, Saiga-nemo и др.) не принимают
    # token_type_ids в generate(), хотя их возвращает токенизатор.
    inputs.pop("token_type_ids", None)

    prompt_len = inputs["input_ids"].shape[1]

    # Генерация
    gen_cfg = cfg.generation
    outputs = model.generate(
        **inputs,
        max_new_tokens=gen_cfg.max_new_tokens,
        min_new_tokens=gen_cfg.min_new_tokens,
        temperature=gen_cfg.temperature,
        top_p=gen_cfg.top_p,
        top_k=gen_cfg.top_k,
        repetition_penalty=gen_cfg.repetition_penalty,
        do_sample=gen_cfg.do_sample,
        num_beams=gen_cfg.num_beams,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=_get_eos_token_id(tokenizer),
    )

    generated_ids = outputs[0][prompt_len:]
    summary = tokenizer.decode(generated_ids, skip_special_tokens=True)
    summary = trim_to_last_sentence(summary.strip())

    return SummaryResult(
        text=summary,
        keywords_used=keywords_str,
        prompt_tokens=prompt_len,
        generated_length=len(summary),
    )


# ============================================================================
# Генерация через Theta (для итеративного контура, Алгоритм 2.1)
# ============================================================================

def _truncate_document_for_theta(
    tokenizer: AutoTokenizer,
    document: str,
    keywords_ranked: List[str],
    theta: Theta,
    max_seq_len: int,
    reserve_tokens: int = 800,
    enable_thinking: bool = False,
) -> str:
    """Обрезает документ, чтобы промпт из build_prompt влез в контекст модели."""
    # Строим «пустой» промпт для измерения shell-размера
    shell_messages = build_prompt(theta, "", keywords_ranked)

    chat_kwargs = dict(tokenize=False, add_generation_prompt=True)
    if not enable_thinking:
        chat_kwargs["enable_thinking"] = False

    try:
        shell_text = tokenizer.apply_chat_template(shell_messages, **chat_kwargs)
    except TypeError:
        shell_text = tokenizer.apply_chat_template(
            shell_messages, tokenize=False, add_generation_prompt=True,
        )

    shell_tokens = len(tokenizer.encode(shell_text, add_special_tokens=False))
    available = max_seq_len - shell_tokens - reserve_tokens
    if available <= 0:
        available = 512

    text_ids = tokenizer.encode(document, add_special_tokens=False)
    if len(text_ids) <= available:
        return document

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


@torch.inference_mode()
def generate_summary_from_theta(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    document_text: str,
    keywords_ranked: List[str],
    theta: Theta,
    max_seq_len: int = 32768,
    max_new_tokens: int = 800,
    min_new_tokens: int = 30,
    top_p: float = 0.9,
    top_k: int = 40,
    repetition_penalty: float = 1.05,
    do_sample: bool = True,
    enable_thinking: bool = False,
    previous_summary: Optional[str] = None,
    edit_instruction: Optional[str] = None,
    enforce_length: bool = False,
    length_buffer_words: int = 100,
    tokens_per_word: float = 2.0,
) -> Tuple[str, int]:
    """Генерирует реферат по вектору управления Theta.

    Используется итеративным генератором (iterative_summarizer.py).
    Температура берётся из theta.temperature.

    Поддерживает два режима:
      - regenerate (по умолчанию): build_prompt(θ, d, K) — реферат строится
        с нуля. Это поведение E2/E3/E4/E2-4.
      - revise: если переданы и `previous_summary`, и `edit_instruction`,
        собирается edit-промпт через build_edit_prompt(...). Используется
        режимом E4-rev для итераций, в которых класс предыдущего реферата
        входит в множество revise-классов.

    Args:
        model: загруженная LLM
        tokenizer: токенизатор
        document_text: текст научной статьи
        keywords_ranked: ключевые слова, отсортированные по убыванию веса
        theta: вектор управляющих параметров
        max_seq_len: максимальная длина контекста модели
        max_new_tokens: лимит новых токенов
        min_new_tokens: минимум новых токенов
        top_p: top-p sampling
        top_k: top-k sampling
        repetition_penalty: штраф за повторение
        do_sample: стохастическая генерация
        enable_thinking: режим размышлений (Qwen3)
        previous_summary: реферат предыдущей итерации (для revise-режима)
        edit_instruction: ключ из prompt_library.EDIT_INSTRUCTIONS, активирующий
            revise-режим. Совместно с previous_summary должен быть либо оба
            заданы, либо оба None.

    Returns:
        (summary_text, prompt_tokens)
    """
    # Согласованность revise-аргументов: либо оба заданы, либо оба None.
    # Половинчатый вызов — почти наверняка баг в вызывающем коде.
    use_edit = edit_instruction is not None and bool(previous_summary)
    if (edit_instruction is None) != (previous_summary is None or not previous_summary):
        raise ValueError(
            "previous_summary и edit_instruction должны быть заданы вместе "
            "или оба None (получено: previous_summary=%r, edit_instruction=%r)"
            % (bool(previous_summary), edit_instruction)
        )

    # ── Связь theta.target_words ↔ model.generate() ──────────────────────
    # Если включён enforce_length и в theta задана целевая длина — выводим
    # min/max_new_tokens из неё (с буфером в обе стороны и safety floor 30).
    # Иначе используем переданные max_new_tokens/min_new_tokens (defaults
    # из cfg.generation). Буфер выбран достаточно широким, чтобы диагностика
    # c5 («слишком длинно») не маскировалась жёстким max-кэпом — z_comp
    # увидит реальное переполнение, политика сможет среагировать.
    eff_max_new_tokens = max_new_tokens
    eff_min_new_tokens = min_new_tokens
    if enforce_length and theta.target_words:
        tw = int(theta.target_words)
        bw = int(length_buffer_words)
        tpw = float(tokens_per_word)
        eff_max_new_tokens = max(int((tw + bw) * tpw), 64)
        # Нижняя граница ставится мягко: target − 1.5·buffer, но не ниже 30,
        # чтобы избежать вынужденных репетиций при пограничной длине target.
        eff_min_new_tokens = max(int((tw - 1.5 * bw) * tpw), 30)
        # eff_min не может быть >= eff_max — на сильно узких target
        if eff_min_new_tokens >= eff_max_new_tokens:
            eff_min_new_tokens = max(30, eff_max_new_tokens // 4)

    # Обрезаем документ под обычный (regenerate) shell — это даёт нижнюю
    # оценку доступного места под текст. В revise-режиме user-сообщение
    # длиннее (содержит previous_summary), но размер реферата ≪ размера
    # документа, и резерв в reserve_tokens=max_new_tokens поглощает разницу.
    document_truncated = _truncate_document_for_theta(
        tokenizer, document_text, keywords_ranked, theta,
        max_seq_len=max_seq_len,
        reserve_tokens=eff_max_new_tokens,
        enable_thinking=enable_thinking,
    )

    # Строим сообщения через prompt_library — regenerate или revise.
    if use_edit:
        messages = build_edit_prompt(
            theta, document_truncated, keywords_ranked,
            previous_summary=previous_summary,
            edit_instruction=edit_instruction,
        )
    else:
        messages = build_prompt(theta, document_truncated, keywords_ranked)

    # Токенизация
    chat_kwargs = dict(tokenize=False, add_generation_prompt=True)
    if not enable_thinking:
        chat_kwargs["enable_thinking"] = False

    try:
        prompt_text = tokenizer.apply_chat_template(messages, **chat_kwargs)
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    inputs.pop("token_type_ids", None)
    prompt_len = inputs["input_ids"].shape[1]

    # Генерация с температурой и (опционально) ограничениями длины из Theta.
    outputs = model.generate(
        **inputs,
        max_new_tokens=eff_max_new_tokens,
        min_new_tokens=eff_min_new_tokens,
        temperature=theta.temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        num_beams=1,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=_get_eos_token_id(tokenizer),
    )

    generated_ids = outputs[0][prompt_len:]
    summary = tokenizer.decode(generated_ids, skip_special_tokens=True)
    summary = trim_to_last_sentence(summary.strip())

    return summary, prompt_len
