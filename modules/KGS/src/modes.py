"""modes.py — пресеты режимов E1–E5 поверх единого цикла (бриф §5).

E1–E5 — это ШАБЛОНЫ (версии конфигурации) над тремя независимыми флагами:
- use_keywords — с ключевыми терминами / без них (наличие задаётся форматом f);
- use_feedback — итерационный алгоритм / однопроходная генерация (T_max=1);
- revise      — передача предыдущего реферата для направленной правки (E5).

Флаги можно задавать ВРУЧНУЮ; явные значения перекрывают пресет. Единый цикл при
этом один — меняется только конфигурация запуска (ResolvedRun).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .config import settings as _settings
from .selection import Strategy
from .policy import clamp_theta
from .schemas import IterateRequest, RunPrompts, Theta


@dataclass
class ResolvedRun:
    """Разрешённая конфигурация одного запуска цикла (вход loop.run_loop).

    Пресет E1–E5 и/или ручные флаги уже сведены к трём булевым; θ0, t_max, модель
    и профиль — конкретные значения. Строится в `resolve_run_config` (Ф4) либо
    вручную (тесты цикла Ф3).
    """
    original_text: str
    profile_id: Optional[str]        # нужен для диагноза (lang=ru); None для en
    theta0: Theta
    t_max: int
    use_keywords: bool
    use_feedback: bool
    revise: bool
    keywords: List[str] = field(default_factory=list)
    model_id: Optional[str] = None
    backend: Optional[str] = None    # бэкенд генерации (None → дефолт сервиса)
    think: Optional[bool] = None     # размышление (reasoning); None → дефолт конфига
    num_ctx: Optional[int] = None    # контекстное окно Ollama; None → максимум модели
    publication_id: Optional[int] = None
    mode: Optional[str] = None       # для отчёта resolved (если запуск по пресету)
    lang: str = "ru"                 # язык реферирования: ru | en
    # Считать ли диагноз TSM. По умолчанию True (ru); для en — False
    # (однопроходно, без TSM). Структура готова к включению EN-диагностики позже.
    diagnose: bool = True
    aspect: Optional[str] = None    # предметная область для генерации и ревизии
    prompts: Optional[RunPrompts] = None
    expected_encoder: Optional[str] = None
    expected_revision: Optional[str] = None
    selection_strategy: Strategy = "R0"
    max_generation_requests: Optional[int] = None
    seed: Optional[int] = None
    repeat: int = 0
    operator_target_words: Optional[int] = None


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


def default_theta(settings=_settings) -> Theta:
    """Стартовый θ0 из конфига (бриф §2): (ι0, f0, k0, τ0, s=None)."""
    return Theta(
        instruction=settings.instruction0,
        fmt=settings.fmt0,
        k=settings.k0,
        temperature=settings.tau0,
        target_words=None,
    )


def resolve_run_config(request: IterateRequest, settings=_settings) -> ResolvedRun:
    """IterateRequest → ResolvedRun (бриф §5): пресет + ручные флаги + θ0 + t_max.

    Правила:
    - флаги: `resolve_flags(mode, use_keywords, use_feedback, revise)` — пресет
      как база, явные значения перекрывают (бриф §5, уточнение заказчика);
    - θ0: если задан в запросе — берётся как есть (клампится в Θ); иначе дефолт,
      причём формат f выводится из use_keywords (FMT_NONE, если терминов нет,
      иначе f0). Явно заданный θ0 уважается и не переписывается;
    - t_max: из запроса, иначе из конфига (единый цикл сам сведёт к 1 при
      use_feedback=False);
    - модель/профиль/термины/publication_id — из запроса.
    """
    use_keywords, use_feedback, revise = resolve_flags(
        request.mode, request.use_keywords, request.use_feedback, request.revise,
    )
    # EN-режим (§ поддержка EN): реферирование однопроходное, без диагноза TSM и
    # без ключевых слов (KWE — только русский). Итерации без диагноза не имеют
    # сигнала, поэтому use_feedback/revise принудительно выключаются.
    lang = request.lang
    if lang == "en":
        use_keywords = False
        use_feedback = False
        revise = False

    if request.theta0 is not None:
        theta0 = clamp_theta(request.theta0, settings)        # явный θ0 уважаем
    else:
        theta0 = default_theta(settings)
        # Формат согласуем с наличием терминов: без КС — FMT_NONE.
        theta0 = theta0.model_copy(update={
            "fmt": settings.fmt0 if use_keywords else "FMT_NONE",
        })

    return ResolvedRun(
        original_text=request.original_text,
        operator_target_words=request.theta0.target_words if request.theta0 else None,
        selection_strategy=request.selection_strategy,
        max_generation_requests=request.max_generation_requests,
        seed=request.seed, repeat=request.repeat,
        profile_id=request.profile_id, expected_encoder=request.expected_encoder,
        expected_revision=request.expected_revision,
        theta0=theta0,
        t_max=request.t_max or settings.t_max,
        use_keywords=use_keywords,
        use_feedback=use_feedback,
        revise=revise,
        keywords=list(request.keywords),
        model_id=request.model,
        backend=request.backend,
        think=request.think,
        num_ctx=request.num_ctx,
        publication_id=request.publication_id,
        mode=request.mode,
        lang=lang,
        diagnose=(lang == "ru"),
        aspect=request.aspect,
        prompts=request.prompts,
    )
