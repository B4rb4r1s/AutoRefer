"""q_kernel.py — логическое ядро TSM (бриф §2). ЕДИНЫЙ источник математики.

И API, и дашборд зовут только этот файл; дублировать математику нельзя.

Формулы (бриф §2)
-----------------
Нормализация:   z_x = (s_x − μ_x) / σ_x,  x ∈ {lex, sem, comp}

Сигмоида:       σ(u) = 1 / (1 + e^{−u})

Искажение:      g(z, h, β) = z / (1 + (h−1)·σ(β·z))
                (h=1 — симметрично; h>1 — мягче на положительной полуоси)

Ядро штрафа:    Φ(z, h, β) = exp(−g(z, h, β)² / 2)

Покомпонентно (β из конфига/профиля; h_lex=1, h_sem=2.0, h_comp=1.5, β=2):
    q_lex   = Φ(z_lex,  h_lex,  β)
    q_sem   = Φ(z_sem,  h_sem,  β)
    q_comp  = Φ(z_comp, h_comp, β)
    q_align = exp(−(g(z_lex, h_lex, β) − g(z_sem, h_sem, β))² / 2)

Комбинированная метрика (равные веса 0.25×4, бриф §1):
    Q = ¼·(q_lex + q_sem + q_comp + q_align) ∈ (0, 1],  Q=1 ⇔ z=0

Пороги: q_thr,x — α-перцентиль распределения q_x на калибровке. Эффективные
границы ν_x,lo / ν_x,hi — два корня Φ(z, h_x, β) = q_thr,x (метод Брента),
хранятся в профиле как положительные величины (−ν_lo и +ν_hi).

Классификация κ(z) — приоритетная, первое сработавшее условие:
    1. z_comp > +ν_comp_hi  → c5 (информационная избыточность)
    2. z_comp < −ν_comp_lo  → c6 (информационная недостаточность)
    3. z_sem  < −ν_sem_lo   → c3 (семантическая неполнота)
    4. z_lex  > +ν_lex_hi   → c2 (избыточное копирование)
    5. z_lex  < −ν_lex_lo   → c4 (лексическая неполнота)
    6. z_sem  > +ν_sem_hi   → c7 (семантический выброс)
    7. иначе                → c1 (целевая зона)
"""

from __future__ import annotations

import math

from scipy.optimize import brentq

# Равные веса четырёх компонент (бриф §1). НЕ менять без согласования.
WEIGHT = 0.25

# Семь диагностических классов (бриф §1).
CLASS_LABELS = {
    "c1": "целевая зона",
    "c2": "избыточное копирование",
    "c3": "семантическая неполнота",
    "c4": "лексическая неполнота",
    # "c5": "информационная избыточность",
    # "c6": "информационная недостаточность",
    "c5": "недостаточное сжатие",
    "c6": "избыточное сжатие",
    "c7": "семантический выброс",
}


# ── Базовые функции ──────────────────────────────────────────────────────

def z_score(s: float, mu: float, sigma: float) -> float:
    """Нормализация z_x = (s_x − μ_x) / σ_x."""
    if not all(map(math.isfinite, (s, mu, sigma))) or sigma < 0:
        raise ValueError("Нужны конечные метрики и положительное σ")
    if sigma == 0:
        raise ValueError("sigma=0: нормализация невозможна (вырожденная ось)")
    return (s - mu) / sigma


def sigmoid(u: float) -> float:
    """σ(u) = 1 / (1 + e^{−u}). Численно устойчиво по знаку u."""
    if u >= 0:
        return 1.0 / (1.0 + math.exp(-u))
    eu = math.exp(u)
    return eu / (1.0 + eu)


def g(z: float, h: float, beta: float) -> float:
    """Асимметричное искажение g(z, h, β) = z / (1 + (h−1)·σ(β·z)).

    При h=1 тождественно z. При h>1 положительная полуось сжимается
    (мягче штрафуется), отрицательная — почти без изменений.
    """
    return z / (1.0 + (h - 1.0) * sigmoid(beta * z))


def phi(z: float, h: float, beta: float) -> float:
    """Ядро мягкого штрафа Φ(z, h, β) = exp(−g(z, h, β)² / 2) ∈ (0, 1]."""
    gv = g(z, h, beta)
    return math.exp(-(gv * gv) / 2.0)


# ── Покомпонентные оценки и Q ────────────────────────────────────────────

def component_scores(
    z_lex: float, z_sem: float, z_comp: float,
    h_lex: float, h_sem: float, h_comp: float, beta: float,
) -> dict[str, float]:
    """q_lex, q_sem, q_comp, q_align (бриф §2)."""
    g_lex = g(z_lex, h_lex, beta)
    g_sem = g(z_sem, h_sem, beta)
    q_align = math.exp(-((g_lex - g_sem) ** 2) / 2.0)
    return {
        "q_lex": math.exp(-(g_lex ** 2) / 2.0),
        "q_sem": math.exp(-(g_sem ** 2) / 2.0),
        "q_comp": phi(z_comp, h_comp, beta),
        "q_align": q_align,
    }


def combine_q(q_lex: float, q_sem: float, q_comp: float, q_align: float) -> float:
    """Q = ¼·(q_lex + q_sem + q_comp + q_align)."""
    return WEIGHT * (q_lex + q_sem + q_comp + q_align)


def quality(
    z_lex: float, z_sem: float, z_comp: float,
    h_lex: float, h_sem: float, h_comp: float, beta: float,
) -> tuple[float, dict[str, float]]:
    """Удобный обёртка: вернуть (Q, компоненты)."""
    comp = component_scores(z_lex, z_sem, z_comp, h_lex, h_sem, h_comp, beta)
    q = combine_q(comp["q_lex"], comp["q_sem"], comp["q_comp"], comp["q_align"])
    return q, comp


# ── Пороги: корни Φ(z, h, β) = q_thr ─────────────────────────────────────

def _solve_g(h: float, beta: float, target: float, max_expand: int = 60) -> float:
    """Найти z, при котором g(z, h, β) = target. g монотонна по z (h≥1, β>0)."""
    f = lambda z: g(z, h, beta) - target  # noqa: E731
    if target >= 0.0:
        a, b = 0.0, 1.0
        for _ in range(max_expand):
            if f(b) >= 0.0:
                break
            b *= 2.0
        else:
            raise ValueError("не удалось локализовать положительный корень g(z)=target")
        return brentq(f, a, b)
    a, b = -1.0, 0.0
    for _ in range(max_expand):
        if f(a) <= 0.0:
            break
        a *= 2.0
    else:
        raise ValueError("не удалось локализовать отрицательный корень g(z)=target")
    return brentq(f, a, b)


def solve_nu_bounds(h: float, beta: float, q_thr: float) -> tuple[float, float]:
    """Два корня Φ(z, h, β) = q_thr → (ν_lo, ν_hi), положительные величины.

    Возвращает (ν_lo, ν_hi): отрицательный корень = −ν_lo, положительный = +ν_hi.
    При h=1 (симметрично) ν_lo == ν_hi.
    """
    if not (0.0 < q_thr <= 1.0):
        raise ValueError(f"q_thr должен быть в (0, 1], получено {q_thr}")
    if q_thr >= 1.0:
        return (0.0, 0.0)
    # Φ = q_thr ⟺ |g| = sqrt(−2·ln q_thr)
    target_g = math.sqrt(-2.0 * math.log(q_thr))
    pos_root = _solve_g(h, beta, +target_g)
    neg_root = _solve_g(h, beta, -target_g)
    return (-neg_root, pos_root)


# ── Классификация ────────────────────────────────────────────────────────

def classify(
    z_lex: float, z_sem: float, z_comp: float,
    nu: dict[str, dict[str, float]],
) -> str:
    """Приоритетная классификация κ(z) → один из c1…c7 (таблица в docstring модуля).

    nu: {"lex": {"lo": .., "hi": ..}, "sem": {...}, "comp": {...}} —
    положительные величины границ.
    """
    if not all(map(math.isfinite, (z_lex, z_sem, z_comp))):
        raise ValueError("Неконечное z нельзя классифицировать")
    if z_comp > nu["comp"]["hi"]:
        return "c5"
    if z_comp < -nu["comp"]["lo"]:
        return "c6"
    if z_sem < -nu["sem"]["lo"]:
        return "c3"
    if z_lex > nu["lex"]["hi"]:
        return "c2"
    if z_lex < -nu["lex"]["lo"]:
        return "c4"
    if z_sem > nu["sem"]["hi"]:
        return "c7"
    return "c1"
