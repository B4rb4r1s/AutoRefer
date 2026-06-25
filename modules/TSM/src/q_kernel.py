"""
q_kernel.py — Единое ядро мягких штрафов для Q-метрик.

Реализует семейство параметризованных ядер, использующихся при вычислении
компонент композитной метрики качества:

    Q = α·q_sem + β·q_lex + γ·q_align + δ·q_comp

Каждая q-компонента вычисляется через `q_kernel(z, ...)` и возвращает
значение в [0, 1], где 1 — «на эталоне» (z=0, типичный авторский реферат),
0 — «сильное отклонение».

Семейство применяется как в оффлайн-оценке (TSM, reference-based Q),
так и в inference-оценке (KGS, reference-free Q_inf). Это гарантирует
единообразие штрафов между двумя компонентами методики.

Ключевая особенность (после рефакторинга 2026-04):
    Толерантная зона [τ_lo, τ_hi] УБРАНА. Внутри прежней зоны q ≡ 1 был
    математически неудобен: классификация через q < q_thr теряла точку
    отсчёта (центр распределения авторских рефератов) и не давала
    непрерывной градации Q_inf вокруг 0. Теперь центр в z=0, любое
    отклонение даёт штраф, а порог отсечения нарушений задаётся
    эмпирическими q_thr_i (α-перцентиль на OA).

Возможности ядра:
    1. Симметричная гауссиана exp(-z²/2) — baseline.
    2. Асимметричное искажение через g_funk(z, h, k) — задаёт разную
       «крутизну» падения q(z) слева и справа от 0:
         - h > 1 + k > 0 — softens RIGHT side (для z_comp: длинный реферат
                                              штрафуется мягче короткого);
         - h > 1 + k < 0 — softens LEFT side  (для z_align = z_lex − z_sem:
                                              качественный парафраз).
       Для семантической оси (sem) применяется аналогично с ASYM_SEM_*.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------
# Сигмоидальное искажение (для асимметрии)
# ---------------------------------------------------------------------------

def sigmoid(x, k: float = 3.0):
    """Численно устойчивая сигмоида 1 / (1 + exp(-k·x)).

    Работает и со скаляром, и с numpy/pandas массивом. Для больших |x|
    защищает от переполнения через ветвление по знаку.
    """
    if hasattr(x, "__len__") or isinstance(x, np.ndarray):
        x_arr = np.asarray(x, dtype=float)
        pos = x_arr >= 0
        out = np.empty_like(x_arr)
        out[pos] = 1.0 / (1.0 + np.exp(-k * x_arr[pos]))
        ex = np.exp(k * x_arr[~pos])
        out[~pos] = ex / (1.0 + ex)
        return out

    if x >= 0:
        return 1.0 / (1.0 + math.exp(-k * x))
    ex = math.exp(k * x)
    return ex / (1.0 + ex)


def g_funk(x, h: float = 2.0, k: float = 2.0):
    """Искажение g(x, h, k) = x / (1 + (h-1)·σ(x, k)).

    Работает со скаляром и с массивом. При h > 1 одна из сторон сжимается
    относительно другой; знак k задаёт, какая именно:
      - k > 0: сжимается ПРАВАЯ (положительная) сторона;
      - k < 0: сжимается ЛЕВАЯ (отрицательная) сторона.
    При h = 1 возвращает x без искажения.
    """
    return x / (1.0 + (h - 1.0) * sigmoid(x, k))


# ---------------------------------------------------------------------------
# Основное ядро
# ---------------------------------------------------------------------------

def q_kernel(
    z: float,
    shape: str = "gaussian",
    h: float = 2.0,
    k: float = 3.0,
) -> float:
    """Мягкое ядро штрафа для нормализованного отклонения z.

    Args:
        z: z-отклонение (нормализованное).
        shape: 'gaussian' — симметричная гауссиана exp(-z²/2);
               'gaussian_asymmetric' — то же, но с предварительным g_funk(z, h, k),
               что даёт разную «крутизну» падения q(z) на левой и правой стороне
               относительно z=0.
        h, k: параметры g_funk (учитываются только при shape='gaussian_asymmetric').

    Returns:
        q ∈ (0, 1], где 1 достигается при z=0 (центр распределения OA).
    """
    if shape == "gaussian_asymmetric":
        z = g_funk(z, h=h, k=k)
    elif shape != "gaussian":
        raise ValueError(f"Unknown shape: {shape!r}")
    return math.exp(-(z ** 2) / 2.0)


# ---------------------------------------------------------------------------
# Сборка Q_inf через режимы
# ---------------------------------------------------------------------------

# Канонические веса диссертации — равные 0.25 ×4 (см. docs/decisions.md ADR-0002).
# Историческая рукописная baseline-развесовка (0.35/0.30/0.10/0.25) больше НЕ
# используется. Активный путь (KGS/src/diagnostics.compute_q_inf) и так передаёт
# веса явно; эти дефолты выровнены, чтобы прямые вызовы compute_q_inf_* не давали
# иной (неканонической) Q. q_inf == Q (reference-independent quality metric).
Q_ALPHA = 0.25
Q_BETA  = 0.25
Q_GAMMA = 0.25
Q_DELTA = 0.25


def compute_q_inf_symmetric(
    z_lex: float, z_sem: float, z_comp: float,
    alpha: float = Q_ALPHA, beta: float = Q_BETA,
    gamma: float = Q_GAMMA, delta: float = Q_DELTA,
) -> float:
    """Симметричная Q_inf (baseline из рукописи диссертации).

    Q_inf = α·exp(-z_sem²/2) + β·exp(-z_lex²/2)
          + γ·exp(-(z_lex−z_sem)²/2) + δ·exp(-z_comp²/2)
    """
    q_sem   = q_kernel(z_sem)
    q_lex   = q_kernel(z_lex)
    q_align = q_kernel(z_lex - z_sem)
    q_comp  = q_kernel(z_comp)
    return alpha*q_sem + beta*q_lex + gamma*q_align + delta*q_comp


# Параметры асимметрии: h управляет силой сжатия, знак k — стороной.
# k > 0  → сжимается правая (положительная) сторона
# k < 0  → сжимается левая  (отрицательная) сторона
ASYM_SEM_H   = 2.0
ASYM_COMP_H  = 1.5
ASYM_ALIGN_H = 2.0

ASYM_SEM_B   =  3.0   # softens high z_sem (богатая семантика — мягче штраф)
ASYM_COMP_B  =  3.0   # softens high z_comp (длинный реферат — мягче штраф)
ASYM_ALIGN_B = -3.0   # softens negative (z_lex − z_sem) (качественный парафраз)


def compute_q_inf_asymmetric(
    z_lex: float, z_sem: float, z_comp: float,
    alpha: float = Q_ALPHA, beta: float = Q_BETA,
    gamma: float = Q_GAMMA, delta: float = Q_DELTA,
) -> float:
    """Асимметричная Q_inf (новый основной вариант).

    - q_sem:   gaussian_asymmetric, ASYM_SEM_*  (высокий z_sem мягче, низкий — жёстче)
    - q_lex:   симметричный гаусс (и копирование, и полный парафраз — плохо)
    - q_align: gaussian_asymmetric, ASYM_ALIGN_* (z_lex>z_sem — копирующий паттерн жёстче)
    - q_comp:  gaussian_asymmetric, ASYM_COMP_*  (длинный реферат мягче короткого)
    """
    q_sem   = q_kernel(z_sem,         shape="gaussian_asymmetric",
                       h=ASYM_SEM_H,   k=ASYM_SEM_B)
    q_lex   = q_kernel(z_lex,         shape="gaussian")
    q_align = q_kernel(z_lex - z_sem, shape="gaussian_asymmetric",
                       h=ASYM_ALIGN_H, k=ASYM_ALIGN_B)
    q_comp  = q_kernel(z_comp,        shape="gaussian_asymmetric",
                       h=ASYM_COMP_H,  k=ASYM_COMP_B)
    return alpha*q_sem + beta*q_lex + gamma*q_align + delta*q_comp


# ---------------------------------------------------------------------------
# Высокоуровневые шорткаты для Q_inf
# ---------------------------------------------------------------------------

def q_sem_asymmetric(z_sem: float) -> float:
    """Семантическая типичность: асимметричный гаусс, мягче на высоких z_sem."""
    return q_kernel(z_sem, shape="gaussian_asymmetric",
                    h=ASYM_SEM_H, k=ASYM_SEM_B)


def q_lex_symmetric(z_lex: float) -> float:
    """Лексическая типичность: симметричный гаусс."""
    return q_kernel(z_lex, shape="gaussian")


def q_comp_asymmetric(z_comp: float, h: float = ASYM_COMP_H,
                      k: float = ASYM_COMP_B) -> float:
    """Типичность сжатия: асимметрия, длинный реферат штрафуется мягче короткого."""
    return q_kernel(z_comp, shape="gaussian_asymmetric", h=h, k=k)


def q_align_asymmetric(z_lex: float, z_sem: float) -> float:
    """Согласованность: копирующий паттерн (z_lex>z_sem) штрафуется жёстче парафраза."""
    return q_kernel(z_lex - z_sem, shape="gaussian_asymmetric",
                    h=ASYM_ALIGN_H, k=ASYM_ALIGN_B)


def q_align_symmetric(z_lex: float, z_sem: float) -> float:
    """Согласованность лекс./сем. профилей, симметричный вариант (baseline)."""
    return q_kernel(z_lex - z_sem, shape="gaussian")


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Базовая симметричная гауссиана
    assert abs(q_kernel(0.0) - 1.0) < 1e-9
    assert abs(q_kernel(2.0) - math.exp(-2)) < 1e-9
    assert abs(q_kernel(-2.0) - math.exp(-2)) < 1e-9
    print("OK: симметричная гауссиана — q(0)=1, q(±2)=exp(-2)")

    # g_funk: h=1 тождественен, h>1 сжимает одну из сторон
    assert abs(g_funk( 2.0, h=1.0) - 2.0) < 1e-9
    assert abs(g_funk(-2.0, h=1.0) - (-2.0)) < 1e-9
    pos = g_funk( 2.0, h=2.0, k=2.0)
    neg = g_funk(-2.0, h=2.0, k=2.0)
    assert abs(pos) < 2.0 and abs(neg) < 2.0
    assert abs(neg) > abs(pos), "k>0 → отрицательная сторона должна остаться сильнее"
    print(f"OK: g_funk k>0 — g(+2)={pos:.4f}, g(-2)={neg:.4f}")

    # k<0 переключает асимметрию на левую сторону
    pos_neg_k = g_funk( 2.0, h=2.0, k=-2.0)
    neg_neg_k = g_funk(-2.0, h=2.0, k=-2.0)
    assert abs(pos_neg_k) > abs(neg_neg_k), "k<0 → положительная сторона жёстче"
    print(f"OK: g_funk k<0 — g(+2)={pos_neg_k:.4f}, g(-2)={neg_neg_k:.4f}")

    # Векторизованные sigmoid/g_funk
    arr = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    sig_vec = sigmoid(arr, k=2.0)
    sig_scalar = np.array([sigmoid(float(v), k=2.0) for v in arr])
    assert np.allclose(sig_vec, sig_scalar)
    g_vec = g_funk(arr, h=2.0, k=2.0)
    g_scalar = np.array([g_funk(float(v), h=2.0, k=2.0) for v in arr])
    assert np.allclose(g_vec, g_scalar)
    print("OK: vec sigmoid/g_funk эквивалентны скалярным")

    # q_comp_asymmetric: длинный мягче короткого
    v_pos = q_comp_asymmetric( 2.0)
    v_neg = q_comp_asymmetric(-2.0)
    assert v_pos > v_neg, "длинный реферат (z_comp>0) должен штрафоваться мягче короткого"
    print(f"OK: q_comp_asymmetric — q(+2)={v_pos:.4f} > q(-2)={v_neg:.4f}")

    # q_align_asymmetric: парафраз мягче копирования (но оба штрафуются)
    v_copy = q_align_asymmetric(z_lex=2.0, z_sem=0.0)   # z_lex - z_sem = +2 (copy)
    v_para = q_align_asymmetric(z_lex=0.0, z_sem=2.0)   # z_lex - z_sem = -2 (paraphrase)
    assert 0.0 < v_copy < v_para < 1.0, \
        f"парафраз должен быть мягче копирования: copy={v_copy:.4f}, para={v_para:.4f}"
    print(f"OK: q_align_asymmetric — copy={v_copy:.4f} < para={v_para:.4f} (оба < 1)")

    # q_sem_asymmetric: высокий z_sem мягче низкого (но оба штрафуются)
    v_high = q_sem_asymmetric( 2.0)
    v_low  = q_sem_asymmetric(-2.0)
    assert v_low < v_high < 1.0, \
        f"низкий z_sem жёстче, оба < 1: low={v_low:.4f}, high={v_high:.4f}"
    print(f"OK: q_sem_asymmetric — low={v_low:.4f} < high={v_high:.4f} (оба < 1)")

    # Q_inf на эталоне
    Q_perfect_sym  = compute_q_inf_symmetric(0.0, 0.0, 0.0)
    Q_perfect_asym = compute_q_inf_asymmetric(0.0, 0.0, 0.0)
    assert abs(Q_perfect_sym  - 1.0) < 1e-9
    assert abs(Q_perfect_asym - 1.0) < 1e-9
    print("OK: Q_inf(0,0,0) = 1 для обоих режимов")

    # Семантически богатый реферат: asym должен быть ≥ sym
    z_lex, z_sem, z_comp = 0.2, 2.0, 0.5
    Q_sym  = compute_q_inf_symmetric(z_lex, z_sem, z_comp)
    Q_asym = compute_q_inf_asymmetric(z_lex, z_sem, z_comp)
    assert Q_asym >= Q_sym - 1e-9, f"asym={Q_asym:.4f} должен быть ≥ sym={Q_sym:.4f}"
    print(f"OK: семантически богатый реферат — sym={Q_sym:.4f}, asym={Q_asym:.4f}")

    # Копирующий реферат: для информации
    z_lex, z_sem, z_comp = 2.0, 0.2, 0.5
    Q_sym  = compute_q_inf_symmetric(z_lex, z_sem, z_comp)
    Q_asym = compute_q_inf_asymmetric(z_lex, z_sem, z_comp)
    print(f"OK: копирующий реферат — sym={Q_sym:.4f}, asym={Q_asym:.4f}")

    print("\n=== Все тесты q_kernel пройдены ===")
