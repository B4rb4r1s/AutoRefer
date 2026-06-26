"""Рисунки Главы 4 в едином стиле (Фаза 5).

Все фигуры сохраняются в PNG, backend Agg (без дисплея). Единый стиль —
`set_style()`. Источник данных — выгрузки раннера (см. analysis.aggregate).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MODE_ORDER = ["E1", "E2", "E3", "E4", "E5"]
# Без КС / с КС — для подписи ablation (E1,E3 — без; E2,E4,E5 — с КС).
_KW_MODES = {"E2", "E4", "E5"}


def set_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.axisbelow": True,
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "savefig.bbox": "tight",
    })


def _present_modes(df: pd.DataFrame) -> list[str]:
    return [m for m in MODE_ORDER if (df["mode"] == m).any()]


def fig_q_by_mode(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Распределение Q по режимам E1–E5 (boxplot)."""
    set_style()
    modes = _present_modes(df)
    data = [df.loc[df["mode"] == m, "q_inf"].to_numpy() for m in modes]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(data, tick_labels=modes, showmeans=True)
    ax.set_xlabel("Режим"); ax.set_ylabel("Q (q_inf)")
    ax.set_title("Распределение Q по режимам E1–E5")
    out_path = Path(out_path); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def fig_qt_dynamics(traj: pd.DataFrame, out_path: str | Path) -> Path:
    """Динамика среднего Q_t по итерациям (для режимов с ОС)."""
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plotted = False
    if not traj.empty:
        for m in MODE_ORDER:
            sub = traj[traj["mode"] == m]
            if sub.empty:
                continue
            means = sub.groupby("iteration")["q_inf"].mean()
            if len(means) > 1:
                ax.plot(means.index, means.to_numpy(), marker="o", label=m)
                plotted = True
    ax.set_xlabel("Итерация t"); ax.set_ylabel("средний Q_t")
    ax.set_title("Динамика Q_t по итерациям")
    if plotted:
        ax.legend(title="Режим")
    else:
        ax.text(0.5, 0.5, "нет итеративных прогонов", ha="center", transform=ax.transAxes)
    out_path = Path(out_path); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def fig_diagnostic_scatter(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Диагностическая диаграмма рассеяния: z_lex × z_sem, цвет = класс c1..c7."""
    set_style()
    fig, ax = plt.subplots(figsize=(6, 5.5))
    sc = ax.scatter(df["z_lex"], df["z_sem"], c=df["diagnostic_class"],
                    cmap="tab10", vmin=1, vmax=7, alpha=0.75, edgecolors="none")
    ax.axhline(0, color="gray", lw=0.7); ax.axvline(0, color="gray", lw=0.7)
    ax.set_xlabel("z_lex"); ax.set_ylabel("z_sem")
    ax.set_title("Диагностическая диаграмма рассеяния")
    cb = fig.colorbar(sc, ax=ax, ticks=range(1, 8)); cb.set_label("класс c")
    out_path = Path(out_path); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path


def fig_kwe_ablation(agg: pd.DataFrame, out_path: str | Path) -> Path:
    """Вклад KWE: средняя Q по режимам, с пометкой наличия ключевых слов (§4.4.5)."""
    set_style()
    means = agg.groupby("mode")["q_mean"].mean()
    modes = [m for m in MODE_ORDER if m in means.index]
    vals = [means[m] for m in modes]
    colors = ["#4C78A8" if m in _KW_MODES else "#BAB0AC" for m in modes]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(modes, vals, color=colors)
    for b, m in zip(bars, modes):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                "КС" if m in _KW_MODES else "—", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Режим"); ax.set_ylabel("средняя Q")
    ax.set_title("Вклад KWE: средняя Q по режимам (синие — с ключевыми словами)")
    out_path = Path(out_path); fig.savefig(out_path, dpi=150); plt.close(fig)
    return out_path
