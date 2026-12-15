"""stats.py — парная статистика для сравнений режимов/методов (план §0).

Решения (утверждены):
    * парные сравнения ТОЛЬКО по пересечению документов двух условий;
    * критерий — Wilcoxon signed-rank (Q не нормальна), двусторонний;
    * множественность — поправка Холма внутри семейства гипотез;
    * размер эффекта — matched-pairs rank-biserial r;
    * приросты — абсолютный ΔQ и относительный ΔQ/Q_базы (§1.4 брифа).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps


def paired_frame(df: pd.DataFrame, cond_col: str, a: str, b: str,
                 value: str = "q",
                 unit: str = "publication_id") -> pd.DataFrame:
    """Широкая таблица unit × {a, b} по пересечению документов условий."""
    pv = (df[df[cond_col].isin([a, b])]
          .dropna(subset=[unit])
          .pivot(index=unit, columns=cond_col, values=value)
          .reindex(columns=[a, b])
          .replace([np.inf, -np.inf], np.nan))
    return pv.dropna(subset=[a, b])


def rank_biserial(diff: np.ndarray) -> float:
    """Matched-pairs rank-biserial r = (W⁺ − W⁻) / (W⁺ + W⁻); нули отброшены."""
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    ranks = sps.rankdata(np.abs(d))
    w_pos = ranks[d > 0].sum()
    w_neg = ranks[d < 0].sum()
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total else 0.0


def wilcoxon_paired(base: np.ndarray, treat: np.ndarray) -> dict:
    """Парный Wilcoxon: treat против base. Возвращает показатели строкой таблицы."""
    base = np.asarray(base, dtype=float)
    treat = np.asarray(treat, dtype=float)
    if base.ndim != 1 or base.shape != treat.shape:
        raise ValueError("Нужны два парных одномерных массива одной длины")
    valid = np.isfinite(base) & np.isfinite(treat)
    if not valid.any():
        raise ValueError("Нет полных пар")
    base, treat = base[valid], treat[valid]
    diff = treat - base
    n = len(diff)
    n_nonzero = int((diff != 0).sum())
    if n_nonzero == 0:
        w, p = np.nan, 1.0
    else:
        w, p = sps.wilcoxon(treat, base, zero_method="wilcox",
                            alternative="two-sided", method="auto")
    mean_base = float(base.mean())
    d_abs = float(diff.mean())
    return {
        "n_pairs": n,
        "mean_base": round(mean_base, 4),
        "mean_treat": round(float(treat.mean()), 4),
        "delta_abs": round(d_abs, 4),
        "delta_rel_pct": round(100.0 * d_abs / mean_base, 2) if mean_base else np.nan,
        "median_delta": round(float(np.median(diff)), 4),
        "W": None if np.isnan(w) else float(w),
        "p": float(p),
        "r_rb": round(rank_biserial(diff), 3),
    }


def holm(pvals: list[float]) -> list[float]:
    """Поправка Холма (step-down); монотонность обеспечивается."""
    if any(not np.isfinite(p) or not 0 <= p <= 1 for p in pvals):
        raise ValueError("Для поправки Холма нужны конечные p в [0, 1]")
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def bootstrap_ci_mean(x, n_boot: int = 10_000, seed: int = 42,
                      level: float = 0.95) -> tuple[float, float]:
    """Перцентильный bootstrap-CI среднего (для таблиц/усов на рисунках)."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def stars(p: float) -> str:
    """Условные обозначения значимости для таблиц диссертации."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "н.з."
