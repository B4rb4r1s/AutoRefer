"""policy.py — корректирующая политика π и clamping в Θ (бриф §4).

Ф0: рабочая таблица «класс → действие» (данные, бриф §4) и рабочий
``clamp_theta`` (гарантия θ_t ∈ Θ при любой траектории). Тело адаптивной
``apply_policy`` (шаг Δk от |z|, учёт истории классов, сброс c7 в θ_safe) — Ф3
(перенос логики из `.old/KGS/src/prompt_library.py: apply_policy`).

KGS использует КЛАСС как сигнал; сам класс/Q/z считает TSM.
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


def safe_theta() -> Theta:
    """θ_safe — безопасный профиль для сброса при c7 (бриф §4)."""
    return Theta(
        instruction=settings.instruction0,
        fmt=settings.fmt0,
        k=settings.k0,
        temperature=settings.tau0,
        target_words=None,
    )


def clamp_theta(theta: Theta) -> Theta:
    """Ограничение θ допустимыми границами Θ (clamping, бриф §2).

    Гарантирует k ∈ [k_min, k_max], τ ∈ [tau_min, tau_max] и, если задана,
    s в коридоре [max(0.5·s0, floor), 2·s0]. instruction/fmt валидируются
    схемой Theta. Возвращает НОВЫЙ Theta (исходный не мутируется).
    """
    k = min(settings.k_max, max(settings.k_min, theta.k))
    tau = min(settings.tau_max, max(settings.tau_min, theta.temperature))
    s = theta.target_words
    if s is not None:
        lo = max(int(settings.s0 * settings.target_words_min_factor),
                 settings.target_words_floor)
        hi = int(settings.s0 * settings.target_words_max_factor)
        if hi < lo:
            hi = lo
        s = min(hi, max(lo, s))
    return Theta(
        instruction=theta.instruction,
        fmt=theta.fmt,
        k=k,
        temperature=tau,
        target_words=s,
    )


def apply_policy(
    theta: Theta,
    diag_class: DiagClass,
    z: ZScores,
    class_history: Optional[List[str]] = None,
) -> Theta:
    """ψ(θ, π(c)) — новая θ по классу c с механизмами устойчивости (Ф3).

    Ф3: адаптивный шаг Δk (растёт с |z|), учёт истории классов (осцилляция →
    смягчение, застой → смена доп. параметра), сброс c7 в θ_safe. Результат
    обязан проходить clamp_theta.
    """
    raise NotImplementedError("Адаптивная политика π — Ф3")
