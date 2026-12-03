"""style.py — единый стиль рисунков и экспорт таблиц (бриф §4).

Палитра — валидированный референс-набор (dataviz): категориальные слоты в
ФИКСИРОВАННОМ порядке (порядок — механизм CVD-безопасности: worst adjacent
ΔE 24.2 на светлой поверхности; префиксные подмножества слотов наследуют
гарантию). Цвет закреплён за сущностью и не меняется между рисунками.
Подписи осей и текст — русские; текст всегда чернильными цветами, не цветом
серии. Рисунки печатные (PNG 200 dpi), к каждому — CSV-таблица тех же чисел.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
# results живёт внутри analysis/ (единое место, ср. data.SNAPSHOT).
RESULTS_DIR = ROOT / "analysis" / "results" / "refer"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# ── Палитра (референс-инстанс dataviz, светлая поверхность) ──────────────
SLOTS = [
    "#2a78d6",  # 0 blue
    "#1baf7a",  # 1 aqua
    "#eda100",  # 2 yellow
    "#008300",  # 3 green
    "#4a3aa7",  # 4 violet
    "#e34948",  # 5 red
    "#8C1BE9",  # 6
]

INK = "#0b0b0b"          # основной текст
INK_2 = "#52514e"        # подписи осей
INK_MUTED = "#898781"    # вторичные метки
GRID = "#e1e0d9"         # сетка (hairline)
AXIS = "#c3c2b7"         # оси/базовая линия

# Домены кодирования (цвет следует за сущностью, фиксирован на весь анализ).
MODE_COLORS = {"E1": SLOTS[0], "E2": SLOTS[1], "E3": SLOTS[2], "E4": SLOTS[3]}
MODEL_COLORS = {  # порядок моделей — как в брифе
    "YandexGPT-5-Lite-8B": SLOTS[0], "GigaChat3-10B-A1.8B": SLOTS[1],
    "Qwen3-4B": SLOTS[2], "Qwen3-8B": SLOTS[3], "Qwen2.5-7B": SLOTS[4],
}
TERMS_COLORS = {  # dep_tree (предложенный KWE) — всегда слот 1
    "dep_tree": SLOTS[0], "tfidf": SLOTS[1], "spacy": SLOTS[2],
    "keybert": SLOTS[3], "textrank": SLOTS[4], "rutermextract": SLOTS[5],
}
FAMILY_COLORS = {
    "LLM": SLOTS[0], 
    "трансформер": SLOTS[6],
    "экстрактивный": SLOTS[2]
}
FAMILY_MARKERS = {"LLM": "o", "трансформер": "s", "экстрактивный": "^"}

# Классы c1…c7 — ЕДИНЫЕ цвета с TSM-дашбордом и порталом
# (modules/TSM/dashboard/styling.CLASS_COLORS).
CLASS_COLORS = {"c1": "#2ecc71", "c2": "#3498db", "c3": "#9b59b6",
                "c4": "#f39c12", "c5": "#e74d3c", "c6": "#008f8f",
                "c7": "#95a5a6"}

# Режимы сопоставления внутренней оценки KWE.
MATCH_COLORS = {"exact": SLOTS[0], "lemma": SLOTS[1], "partial": SLOTS[2]}
MATCH_MARKERS = {"exact": "o", "lemma": "s", "partial": "^"}

# Семейства методов извлечения КС (kwe_evaluation.ipynb); слоты фиксированы.
KWE_FAMILY_COLORS = {
    "предложенный": SLOTS[0], "статистический": SLOTS[1],
    "графовый": SLOTS[2], "лингвистический": SLOTS[3],
    "нейросетевой": SLOTS[4],
}
KWE_FAMILY_MARKERS = {
    "предложенный": "o", "статистический": "s", "графовый": "^",
    "лингвистический": "D", "нейросетевой": "v",
}

# Маркеры — вторичное кодирование (ч/б печать, CVD): свой маркер на сущность.
MODEL_MARKERS = {"YandexGPT-5-Lite-8B": "o", "GigaChat3-10B-A1.8B": "s",
                 "Qwen3-4B": "^", "Qwen3-8B": "D", "Qwen2.5-7B": "v"}
MODE_MARKERS = {"E1": "o", "E2": "s", "E3": "^", "E4": "D"}


def apply_style() -> None:
    """rcParams: тонкие метки, ненавязчивая сетка, русская типографика."""
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "DejaVu Sans",     # кириллица из коробки
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


# ── Зоны плотности на диаграммах рассеяния ──────────────────────────────

def hdr_levels(grid, masses=(0.5, 0.9)) -> list[float]:
    """Уровни плотности, выше которых лежит заданная доля массы (HDR).

    Ячейки сетки равновелики, поэтому доля массы — доля суммы плотностей.
    """
    import numpy as np

    flat = np.sort(np.asarray(grid).ravel())[::-1]
    share = np.cumsum(flat) / flat.sum()
    return [float(flat[min(int(np.searchsorted(share, m)), flat.size - 1)])
            for m in masses]


def density_zone(ax, x, y, colour, *, hatch=None, ls="-", masses=(0.5, 0.9),
                 fill=True, lw=1.9, alpha_fill=0.15, alpha_hatch=0.55,
                 alpha_outer=0.45, zorder=2, seed=0) -> None:
    """Область, занимаемая группой точек, вместо самих точек.

    При тысячах наблюдений облака перекрывают друг друга и ничего не
    показывают; вместо них рисуются контуры ядерной оценки плотности:
    внутренний охватывает `masses[0]` массы (с заливкой и штриховкой),
    внешний — `masses[1]` тонкой линией.

    Вырожденная ось (нулевая дисперсия — так ведёт себя лексическая ось у
    экстрактивных методов, где метрика упирается в потолок) обрабатывается
    отдельно: оценка плотности там неприменима, рисуется размах по второй
    оси — межквартильная коробка и ус от 5-го до 95-го процентиля.

    Пределы осей должны быть заданы ДО вызова: от них зависит ширина
    вырожденной коробки.
    """
    import numpy as np
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle
    from scipy import stats as sps

    x, y = np.asarray(x, float), np.asarray(y, float)
    inner, outer = masses

    if x.std() < 1e-9 or y.std() < 1e-9:
        flat_x = x.std() < 1e-9
        pos = float(np.median(x if flat_x else y))
        other = y if flat_x else x
        q1, q3 = np.percentile(other, [25, 75])
        p5, p95 = np.percentile(other, [5, 95])
        span = np.diff(ax.get_xlim() if flat_x else ax.get_ylim())[0]
        half = 0.012 * span
        xy = (pos - half, q1) if flat_x else (q1, pos - half)
        w, h = (2 * half, q3 - q1) if flat_x else (q3 - q1, 2 * half)
        ax.add_patch(Rectangle(
            xy, w, h, hatch=hatch, edgecolor=colour, lw=lw, ls=ls,
            facecolor=to_rgba(colour, alpha_fill) if fill else "none",
            zorder=zorder + 1))
        line = ([pos, pos], [p5, p95]) if flat_x else ([p5, p95], [pos, pos])
        ax.plot(*line, color=colour, ls=ls, lw=lw * 0.55,
                alpha=alpha_outer, zorder=zorder + 1)
        return

    rng = np.random.default_rng(seed)
    sub = slice(None) if x.size <= 1200 else rng.choice(x.size, 1200, False)
    kde = sps.gaussian_kde(np.vstack([x[sub], y[sub]]))
    pad_x, pad_y = 0.12 * np.ptp(x), 0.12 * np.ptp(y)
    gx = np.linspace(x.min() - pad_x, x.max() + pad_x, 160)
    gy = np.linspace(y.min() - pad_y, y.max() + pad_y, 160)
    GX, GY = np.meshgrid(gx, gy)
    ZZ = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
    l_in, l_out = hdr_levels(ZZ, (inner, outer))
    top = [l_in, ZZ.max() * 1.01]

    if fill:
        ax.contourf(GX, GY, ZZ, levels=top,
                    colors=[to_rgba(colour, alpha_fill)], zorder=zorder)
    if hatch:
        hs = ax.contourf(GX, GY, ZZ, levels=top, colors=["none"],
                         hatches=[hatch], zorder=zorder)
        hs.set_edgecolor(to_rgba(colour, alpha_hatch))
        hs.set_linewidth(0)
    ax.contour(GX, GY, ZZ, levels=[l_in], colors=[colour], linestyles=ls,
               linewidths=lw, zorder=zorder + 1)
    ax.contour(GX, GY, ZZ, levels=[l_out], colors=[to_rgba(colour, alpha_outer)],
               linestyles=ls, linewidths=lw * 0.47, zorder=zorder + 1)


def savefig(fig: plt.Figure, name: str, subdir: str | None = None) -> Path:
    """PNG в results/figures/[subdir]/ (200 dpi, поля по контенту)."""
    out = FIGURES_DIR / subdir if subdir else FIGURES_DIR
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white", dpi=600)
    return path


# ── Таблицы ──────────────────────────────────────────────────────────────

def show(df, index: bool = False, **kwargs):
    """Аккуратный вывод таблицы в ноутбуке (display вместо print.to_string).

    В Jupyter рендерит HTML-таблицу; вне ноутбука — печатает текстом. Для
    DataFrame по умолчанию скрывает служебный индекс (index=False).
    """
    try:
        from IPython.display import display
    except Exception:
        display = None
    if display is None:
        print(df.to_string(index=index) if isinstance(df, pd.DataFrame)
              else df)
        return
    if isinstance(df, pd.DataFrame) and not index:
        try:
            display(df.style.hide(axis="index"))
            return
        except Exception:
            pass
    display(df)


def df_to_markdown(df: pd.DataFrame, float_fmt: str = "{:.4g}") -> str:
    """Markdown-таблица без внешних зависимостей (tabulate не нужен)."""
    def cell(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else float_fmt.format(v)
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, name: str,
               markdown: bool = False, latex: bool = False,
               index: bool = False, subdir: str | None = None) -> Path:
    """CSV в results/tables/[subdir]/ (+опционально .md/.tex)."""
    out_dir = TABLES_DIR / subdir if subdir else TABLES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=index)
    if markdown:
        out = df.reset_index() if index else df
        (out_dir / f"{name}.md").write_text(
            df_to_markdown(out), encoding="utf-8")
    if latex:
        (out_dir / f"{name}.tex").write_text(
            df.to_latex(index=index, float_format="%.4g", na_rep=""),
            encoding="utf-8")
    return path
