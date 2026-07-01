"""modes.py — пресеты режимов E1–E5 поверх единого цикла (бриф §5).

E1–E5 — это ШАБЛОНЫ (версии конфигурации) над тремя независимыми флагами:
- use_keywords — с ключевыми терминами / без них (наличие задаётся форматом f);
- use_feedback — итерационный алгоритм / однопроходная генерация (T_max=1);
- revise      — передача предыдущего реферата для направленной правки (E5).

Флаги можно задавать ВРУЧНУЮ; явные значения перекрывают пресет. Это Ф0-контракт:
`resolve_flags` — рабочая (данные + разрешение), а полный `resolve_run_config`
(флаги + θ0 + эффективный формат + t_max) — Ф4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .schemas import Theta


@dataclass
class ResolvedRun:
    """Разрешённая конфигурация одного запуска цикла (вход loop.run_loop).

    Пресет E1–E5 и/или ручные флаги уже сведены к трём булевым; θ0, t_max, модель
    и профиль — конкретные значения. Строится в `resolve_run_config` (Ф4) либо
    вручную (тесты цикла Ф3).
    """
    original_text: str
    profile_id: str
    theta0: Theta
    t_max: int
    use_keywords: bool
    use_feedback: bool
    revise: bool
    keywords: List[str] = field(default_factory=list)
    model_id: Optional[str] = None
    publication_id: Optional[int] = None
    mode: Optional[str] = None       # для отчёта resolved (если запуск по пресету)


# Таблица бриф §5: режим → (use_keywords, use_feedback, revise).
MODE_PRESETS: dict[str, dict] = {
    "E1": {"use_keywords": False, "use_feedback": False, "revise": False},
    "E2": {"use_keywords": True,  "use_feedback": False, "revise": False},
    "E3": {"use_keywords": False, "use_feedback": True,  "revise": False},
    "E4": {"use_keywords": True,  "use_feedback": True,  "revise": False},
    "E5": {"use_keywords": True,  "use_feedback": True,  "revise": True},
}

# Дефолт при полном отсутствии пресета и флагов — как E4 (КС + обратная связь).
_DEFAULT_FLAGS = {"use_keywords": True, "use_feedback": True, "revise": False}


def resolve_flags(
    mode: Optional[str] = None,
    use_keywords: Optional[bool] = None,
    use_feedback: Optional[bool] = None,
    revise: Optional[bool] = None,
) -> Tuple[bool, bool, bool]:
    """Свести пресет+флаги к эффективным (use_keywords, use_feedback, revise).

    База — пресет `mode` (если задан), иначе дефолт (E4-подобный). Любой явно
    переданный флаг (не None) перекрывает базу.
    """
    if mode is not None and mode not in MODE_PRESETS:
        raise ValueError(f"Неизвестный режим {mode!r}. Доступны: {tuple(MODE_PRESETS)}")
    base = dict(MODE_PRESETS[mode]) if mode is not None else dict(_DEFAULT_FLAGS)
    if use_keywords is not None:
        base["use_keywords"] = use_keywords
    if use_feedback is not None:
        base["use_feedback"] = use_feedback
    if revise is not None:
        base["revise"] = revise
    return base["use_keywords"], base["use_feedback"], base["revise"]


def resolve_run_config(request, settings):  # pragma: no cover — Ф4
    """Полное разрешение запуска: флаги + θ0 (+ эффективный f по use_keywords:
    FMT_NONE если False) + t_max. Возвращает структуру для loop.run_loop (Ф4)."""
    raise NotImplementedError("Полное разрешение конфигурации запуска — Ф4")
