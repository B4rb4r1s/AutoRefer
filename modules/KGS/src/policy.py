"""policy.py — корректирующая политика π и clamping в Θ (бриф §4).

KGS использует КЛАСС (c1…c7 от TSM) как сигнал; сам класс/Q/z считает TSM.
`apply_policy` реализует ψ(θ, π(c)) — таблицу «класс → действие» с механизмами
устойчивости (адаптивный шаг Δk от |z|, учёт истории классов: осцилляция →
смягчение, застой → смена дополнительного параметра, сброс c7 в θ_safe). Любое
изменение θ проходит через `clamp_theta` (гарантия θ_t ∈ Θ). Логика — перенос из
`.old/KGS/src/prompt_library.py: apply_policy` под новый θ, реестры и строковые
классы. Математики метрики здесь нет.
"""

from __future__ import annotations

from typing import List, Optional

from .config import settings
from .schemas import DiagClass, Theta, ZScores

# Таблица π: класс → человекочитаемое действие (бриф §4). Данные, не логика.
POLICY_ACTIONS: dict[str, str] = {
    "c1": "останов (целевая зона)",
    "c2": "ι→парафразирующая; повысить τ",
    "c3": "ι→терминологическая; f→глоссарий; увеличить k",
    "c4": "ι→сохраняющая терминологию; f→дословный; увеличить k, s; снизить τ",
    "c5": "ι→сжимающая; снизить s, k",
    "c6": "ι→детализирующая; увеличить s",
    "c7": "сброс θ в безопасный профиль θ_safe; при повторе — сменить формат",
}

# Параметры адаптивных шагов (перенос из .old).
_DELTA_K_BASE = 5
_DELTA_K_MIN, _DELTA_K_MAX = 2, 10
_DELTA_TAU_BASE = 0.2
_DELTA_TAU_MIN, _DELTA_TAU_MAX = 0.05, 0.3
_DW_BASE_FRACTION = 0.15
_DW_MIN = 5
_BUMP_FRACTION = 0.10
# Пары классов, между которыми политика склонна «пинг-понговать» (смягчаем шаг).
_OSC_PAIRS = {("c2", "c3"), ("c3", "c2"), ("c2", "c4"), ("c4", "c2"),
              ("c5", "c6"), ("c6", "c5")}
# Цепочка форматов для ротации при повторном c7.
_C7_CHAIN = ["FMT_LIST", "FMT_INSTRUCTION", "FMT_WEIGHTED", "FMT_GLOSSARY", "FMT_VERBATIM"]


def safe_theta(settings=settings) -> Theta:
    """θ_safe — безопасный профиль для сброса при c7 (бриф §4)."""
    return Theta(
        instruction=settings.instruction0,
        fmt=settings.fmt0,
        k=settings.k0,
        temperature=settings.tau0,
        target_words=None,
    )


def _target_corridor(settings=settings) -> tuple[int, int]:
    """Границы коридора s вокруг стартовой цели s0 (бриф §2)."""
    lo = max(int(settings.s0 * settings.target_words_min_factor),
             settings.target_words_floor)
    hi = int(settings.s0 * settings.target_words_max_factor)
    return lo, max(lo, hi)


def _clamp_k(k: float, settings=settings) -> int:
    return min(settings.k_max, max(settings.k_min, int(round(k))))


def _clamp_tau(tau: float, settings=settings) -> float:
    return min(settings.tau_max, max(settings.tau_min, float(tau)))


def _clamp_target(s: Optional[int], settings=settings) -> Optional[int]:
    if s is None:
        return None
    lo, hi = _target_corridor(settings)
    return min(hi, max(lo, int(s)))


def clamp_theta(theta: Theta, settings=settings) -> Theta:
    """Ограничение θ допустимыми границами Θ (clamping, бриф §2).

    k ∈ [k_min, k_max], τ ∈ [tau_min, tau_max], s (если задана) — в коридоре
    [max(0.5·s0, floor), 2·s0]. instruction/fmt валидируются схемой Theta.
    Пользовательские override (instruction_text/format_template) сохраняются —
    clamp применяется к θ0 из запроса. Возвращает НОВЫЙ Theta.
    """
    return Theta(
        instruction=theta.instruction,
        fmt=theta.fmt,
        k=_clamp_k(theta.k, settings),
        temperature=_clamp_tau(theta.temperature, settings),
        target_words=_clamp_target(theta.target_words, settings),
        instruction_text=theta.instruction_text,
        format_template=theta.format_template,
        user_template=theta.user_template,
    )


def _delta_k(z: float) -> int:
    """Адаптивный Δk ∝ |z|, в [2, 10]."""
    return max(_DELTA_K_MIN, min(round(_DELTA_K_BASE * abs(z)), _DELTA_K_MAX))


def _delta_tau(z: float) -> float:
    """Адаптивный Δτ ∝ min(|z|, 2), в [0.05, 0.3]."""
    return max(_DELTA_TAU_MIN, min(_DELTA_TAU_BASE * min(abs(z), 2.0), _DELTA_TAU_MAX))


def _delta_w(z: float, settings=settings) -> int:
    """Адаптивный Δw ∝ стартовой цели s0 и |z|."""
    dw_base = max(_DW_MIN, int(settings.s0 * _DW_BASE_FRACTION))
    return round(dw_base * min(abs(z), 2.0))


def apply_policy(
    theta: Theta,
    diag_class: DiagClass,
    z: ZScores,
    class_history: Optional[List[str]] = None,
    *, settings=settings,
) -> Theta:
    """ψ(θ, π(c)) — новая θ по классу c с механизмами устойчивости (бриф §4).

    class_history — классы предыдущих итераций (для детекции осцилляции/застоя).
    Результат гарантированно в Θ (через clamp_theta).
    """
    if diag_class == "c1":
        return theta  # целевая зона — контур останавливается снаружи

    prev = class_history[-1] if class_history else None
    oscillating = prev is not None and (prev, diag_class) in _OSC_PAIRS
    stuck = prev is not None and prev == diag_class
    cur_tw = theta.target_words or settings.s0

    instr, fmt = theta.instruction, theta.fmt
    k, tau, tw = float(theta.k), theta.temperature, theta.target_words

    if diag_class == "c2":  # избыточное копирование
        instr = "INSTR_PARAPHRASE"
        fmt = "FMT_INSTRUCTION" if (stuck and theta.fmt == "FMT_LIST") else "FMT_LIST"
        dk, dt = _delta_k(z.lex), _delta_tau(z.lex)
        if oscillating:
            dk, dt = dk // 2, dt / 2
        k = theta.k - dk
        tau = theta.temperature + dt

    elif diag_class == "c3":  # семантическая неполнота
        instr = "INSTR_TERMS"
        fmt = "FMT_WEIGHTED" if (stuck and theta.fmt == "FMT_GLOSSARY") else "FMT_GLOSSARY"
        dk = _delta_k(z.sem)
        if oscillating:
            dk //= 2
        k = theta.k + dk
        tau = theta.temperature - _delta_tau(z.sem) / 2

    elif diag_class == "c4":  # лексическая неполнота
        instr = "INSTR_PRESERVE"
        fmt = "FMT_GLOSSARY" if (stuck and theta.fmt == "FMT_VERBATIM") else "FMT_VERBATIM"
        dk = _delta_k(z.lex)
        if oscillating:
            dk //= 2
        k = theta.k + dk
        tw = cur_tw + max(_DW_MIN, int(settings.s0 * _BUMP_FRACTION))
        tau = theta.temperature - _delta_tau(z.lex) / 2

    elif diag_class == "c5":  # информационная избыточность (слишком длинный)
        instr = "INSTR_CONCISE"
        dw, dk = _delta_w(z.comp, settings), _delta_k(z.comp)
        if oscillating:
            dw, dk = dw // 2, dk // 2
        tw = cur_tw - dw
        k = theta.k - dk

    elif diag_class == "c6":  # информационная недостаточность (слишком короткий)
        instr = "INSTR_EXPAND"
        dw, dk = _delta_w(z.comp, settings), _delta_k(z.comp)
        if oscillating:
            dw, dk = dw // 2, dk // 2
        tw = cur_tw + dw
        k = theta.k + dk

    elif diag_class == "c7":  # семантический выброс / комбинированная аномалия
        instr = settings.instruction0
        n_c7 = sum(1 for c in (class_history or []) if c == "c7")
        safe_same = (
            theta.instruction == settings.instruction0 and theta.fmt == settings.fmt0
            and theta.k == settings.k0 and abs(theta.temperature - settings.tau0) < 1e-4
            and theta.target_words is None
        )
        if n_c7 == 0 and not safe_same:
            fmt, k, tau, tw = settings.fmt0, settings.k0, settings.tau0, None  # сброс в θ_safe
        else:
            idx = (n_c7 + (0 if safe_same else 1)) % len(_C7_CHAIN)
            fmt = _C7_CHAIN[idx]
            k = settings.k0 + 5 * ((idx % 3) - 1)          # {k0-5, k0, k0+5}
            tau = min(0.5, settings.tau0 + 0.1 * idx)
            tw = settings.s0

    # Клампим ВСЕ оси до конструирования Theta (иначе схема отвергнет tw<50/k>30).
    return Theta(
        instruction=instr,
        fmt=fmt,
        k=_clamp_k(k, settings),
        temperature=_clamp_tau(tau, settings),
        target_words=_clamp_target(tw, settings),
        instruction_text=theta.instruction_text,
        format_template=theta.format_template,
        user_template=theta.user_template,
    )
