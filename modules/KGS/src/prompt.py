"""prompt.py — шаблон запроса T(d, K, θ) (бриф §2). СКЕЛЕТ → Ф2.

Ф2 собирает запрос из системного сообщения (инструкция ι из реестра) и
пользовательского (целевая длина s, текст документа d, блок первых k терминов
множества K в формате f), с учётом чат-шаблона конкретной модели. Режим ревизии
(E5) дополнительно передаёт предыдущий реферат для направленной правки.

Сигнатуры зафиксированы здесь; реализация — в Ф2 (перенос логики из
`.old/KGS/src/prompt_library.py`, без какой-либо математики метрики).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .schemas import Theta


def build_prompt(
    theta: Theta,
    document: str,
    keywords: List[str],
) -> List[Dict[str, str]]:
    """T(d, K, θ) → чат-сообщения [system, user] (Ф2)."""
    raise NotImplementedError("Сборка запроса T(d,K,θ) — Ф2")


def build_revise_prompt(
    theta: Theta,
    document: str,
    keywords: List[str],
    previous_summary: str,
) -> List[Dict[str, str]]:
    """Запрос режима ревизии (E5): правка предыдущего реферата (Ф2)."""
    raise NotImplementedError("Сборка запроса ревизии (E5) — Ф2")
