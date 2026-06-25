"""TSM & KGS — визуализация диагностического модуля и итеративного цикла.

Файл организован в стиле jupytext: каждая секция, начинающаяся с `# %%`,
становится отдельной ячейкой при конвертации в .ipynb (через
`jupytext --to notebook tsm_kgs_visualization.py` или плагин в VS Code/Jupyter).

Структура
---------
Часть А — TSM (синтетика, БД не нужна):
    A1. Формы ядер q_lex/q_sem/q_comp(z), асимметрия sem/comp.
    A2. Карта классов в плоскости (z_lex, z_comp): tau_zscore vs kernel.
    A3. Численное сравнение порогов: ±τ против ±q_thr.
    A4. Происхождение q_thr_i из α-перцентиля распределения q_i на OA
        (реальные OA-пары при доступной БД, иначе синтетика).
    A5. Поверхность Q_inf(z_lex, z_comp).
    A6. apply_policy: эффект защиты от зацикливания (мини-эксперимент).
    A7. Интерактивный «зонд» z → (q, Q_inf, class).

Часть Б — KGS (живые данные из БД, graceful fallback):
    B0. Подключение и каталог режимов в БД.
    B1. Распределение final_class_code по режимам.
    B2. Q_inf и T_stop по режимам — boxplot.
    B3. Drilldown: одна публикация, траектория z и метрик по итерациям.
    B4. E4-rev: разбивка edit_mode (regenerate vs revise).
    B5. Авторский vs машинный реферат — scatter (lex × sem).
    B6. E4 vs E4-rev на одной публикации side-by-side.

Запуск как скрипта (без интерактива):
    cd KGS && PYTHONPATH=. python notebooks/tsm_kgs_visualization.py
В Jupyter — конвертить в .ipynb и выполнять по ячейкам.
"""

# %% [markdown]
# # TSM & KGS — визуализация

# %% Setup: пути, импорты
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Корень KGS (для импорта src.* и записи в figures)
KGS_ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() \
    else Path.cwd().parent
if str(KGS_ROOT) not in sys.path:
    sys.path.insert(0, str(KGS_ROOT))

FIG_DIR = KGS_ROOT / "notebooks" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Импорты из проекта KGS/TSM
from src.diagnostics import (  # noqa: E402
    CalibrationParams,
    classify,
    classify_kernel,
    compute_q_axes,
    compute_q_inf,
    diagnose,
    CLASS_NAMES,
    CLASS_CODES,
    CLASS_BALANCED,
)
from src.prompt_library import (  # noqa: E402
    apply_policy,
    get_initial_theta,
)
from TSM.src.q_kernel import (  # noqa: E402
    ASYM_COMP_B,
    ASYM_COMP_H,
    ASYM_SEM_B,
    ASYM_SEM_H,
    q_kernel,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
logger = logging.getLogger("viz")

DB_DSN = "postgresql://user:1234@10.36.60.78:5534/articles"
CALIB_PATH = KGS_ROOT / "calibration" / "calib_480_q.json"

print(f"KGS root:  {KGS_ROOT}")
print(f"Figures:   {FIG_DIR}")
print(f"Calib:     {CALIB_PATH}  (exists={CALIB_PATH.exists()})")

# %% [markdown]
# ## Стиль (можно править вручную)
# Все настройки matplotlib/seaborn собраны в одной ячейке: меняйте под свои
# предпочтения, остальной код их подхватит.

# %% Style settings
STYLE = {
    "seaborn_style": "whitegrid",          # 'whitegrid' / 'darkgrid' / 'white' / 'dark'
    "context": "notebook",                 # 'paper' / 'notebook' / 'talk' / 'poster'
    "font_family": "DejaVu Sans",          # для русского текста
    "font_size": 11,
    "title_size": 13,
    "label_size": 11,
    "fig_dpi": 110,
    "save_dpi": 160,
    "cmap_classes": "tab10",               # для классов c1..c7
    "cmap_heatmap": "RdYlGn_r",            # «зелёное хорошо, красное плохо» для нарушений
    "cmap_qinf":    "viridis",
    "color_legacy": "#d62728",             # tau_zscore (красный — старое)
    "color_kernel": "#2ca02c",             # kernel (зелёное — новое)
    "save_figures": True,
}

sns.set_theme(style=STYLE["seaborn_style"], context=STYLE["context"])
mpl.rcParams.update({
    "font.family": STYLE["font_family"],
    "font.size": STYLE["font_size"],
    "axes.titlesize": STYLE["title_size"],
    "axes.labelsize": STYLE["label_size"],
    "figure.dpi": STYLE["fig_dpi"],
    "savefig.dpi": STYLE["save_dpi"],
    "savefig.bbox": "tight",
    "axes.unicode_minus": False,
})

# Цвета классов c1..c7 — фиксированная палитра, чтобы графики были сравнимы
CLASS_COLORS = {
    1: '#2ecc71',   # balanced
    2: '#3498db',   # copying
    3: '#9b59b6',   # sem incomplete
    4: '#f39c12',   # lex incomplete
    5: '#008f8f',   # comp redundant
    6: '#e74c3c',   # comp incomplete
    7: '#95a5a6',   # sem redundant
}


def _save(fig, name: str):
    """Сохраняет фигуру в FIG_DIR/<name>.png, если STYLE['save_figures']."""
    if STYLE["save_figures"]:
        out = FIG_DIR / f"{name}.png"
        fig.savefig(out, dpi=STYLE["save_dpi"])
        print(f"  → {out.relative_to(KGS_ROOT)}")


# %% [markdown]
# ## Загрузка калибровки
# Берём `calibration/calib_480.json` и аккуратно обрабатываем легаси-формат
# (нет `classification_mode`/`q_thr_*`/`lex_mode` — они появились в Stage B.1/B.2):
# заполняем недостающие поля разумными умолчаниями. Это позволяет
# параметрически рисовать ядра/Q_inf на реальных μ/σ/τ. Для kernel-режима
# q_thr_* доcчитываем синтетически (чтобы плоты не зависели от наличия OA).

# %% Load calibration with fallback
def load_calib_with_fallback(path: Path) -> CalibrationParams:
    """Загружает калибровку. Если файл легаси — мягко достраивает поля."""
    if not path.exists():
        raise FileNotFoundError(f"Калибровка не найдена: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Ключевые поля, которые обязательны в новом формате — но в legacy-файле
    # их может не быть. Подкладываем умолчания, чтобы CalibrationParams(...)
    # инициализировался корректно для целей визуализации.
    defaults = {
        "lex_mode": "rouge1",
        "rouge_measure": "f",
        "compression_unit": "words",
        "lemmatize": False,
        "classification_mode": "tau_zscore",
        "classification_alpha": 10.0,
        "q_thr_lex": None,
        "q_thr_sem": None,
        "q_thr_comp": None,
    }
    for k, v in defaults.items():
        data.setdefault(k, v)

    keep = {
        f for f in CalibrationParams.__dataclass_fields__.keys()
    }
    init = {k: v for k, v in data.items() if k in keep}
    params = CalibrationParams(**init)

    # Если q_thr_* не заданы — оцениваем через симуляцию OA-подобного шума:
    # генерим N точек со стандартным гауссовым z и берём α-перцентиль q_i.
    # Это даёт «эталонные» q_thr для kernel-режима в визуализации.
    if any(getattr(params, f) is None for f in ("q_thr_lex", "q_thr_sem", "q_thr_comp")):
        rng = np.random.default_rng(42)
        N = 5000
        z = rng.standard_normal(N)
        ql = np.array([compute_q_axes(zi, 0.0, 0.0, params)[0] for zi in z])
        qs = np.array([compute_q_axes(0.0, zi, 0.0, params)[1] for zi in z])
        qc = np.array([compute_q_axes(0.0, 0.0, zi, params)[2] for zi in z])
        alpha = params.classification_alpha
        params.q_thr_lex = float(np.percentile(ql, alpha))
        params.q_thr_sem = float(np.percentile(qs, alpha))
        params.q_thr_comp = float(np.percentile(qc, alpha))
        logger.warning(
            "q_thr_* отсутствовали в калибровке — оценены синтетически "
            "(α=%.1f%%): lex=%.4f, sem=%.4f, comp=%.4f",
            alpha, params.q_thr_lex, params.q_thr_sem, params.q_thr_comp,
        )

    # Досчитываем ν-пороги (численная инверсия q(z) = q_thr) — нужны для
    # plot_kernel_shapes / threshold_compare и для classify_kernel.
    from src.diagnostics import _fill_nu_from_q_thr
    if any(getattr(params, f) is None for f in (
            "nu_lex_lo", "nu_lex_hi", "nu_sem_lo", "nu_sem_hi",
            "nu_comp_lo", "nu_comp_hi")):
        _fill_nu_from_q_thr(params)
    return params


CALIB = load_calib_with_fallback(CALIB_PATH)
print("μ_lex={:.4f}  σ_lex={:.4f}  τ_lex=[{:.3f}, {:.3f}]".format(
    CALIB.mu_lex, CALIB.sigma_lex, CALIB.tau_lex_lo, CALIB.tau_lex_hi))
print("μ_sem={:.4f}  σ_sem={:.4f}  τ_sem=[{:.3f}, {:.3f}]".format(
    CALIB.mu_sem, CALIB.sigma_sem, CALIB.tau_sem_lo, CALIB.tau_sem_hi))
print("μ_comp={:.4f} σ_comp={:.4f} τ_comp=[{:.3f}, {:.3f}]".format(
    CALIB.mu_comp, CALIB.sigma_comp, CALIB.tau_comp_lo, CALIB.tau_comp_hi))
print("q_thr: lex={:.4f}  sem={:.4f}  comp={:.4f}  (α={:.1f}%)".format(
    CALIB.q_thr_lex, CALIB.q_thr_sem, CALIB.q_thr_comp, CALIB.classification_alpha))


# %% [markdown]
# ## Real-data калибровка (опционально)
#
# Считаем `lex/sem/comp` на реальных OA-парах прямо здесь, чтобы графики
# A4 (распределения q_i) и A5 (Q_inf) использовали эмпирические
# распределения, а не синтетический шум. Параметры (α, режимы метрик,
# объём выборки) задаются явно — удобно для сравнения «как менялся q_thr
# при разных α» и т.п.
#
# Тяжёлые этапы (BERTScore — GPU; ROUGE-L lemmatize — несколько секунд на
# документ) кэшируются в `notebooks/cache/oa_metrics_*.parquet`. При повторном
# запуске с теми же параметрами кэш переиспользуется.
#
# Если БД недоступна, ячейка молча установит `OA_DF = None`, и A4 откатится
# на синтетический хвост (как было).

# %% A0bis. Recompute calibration on real OA pairs
def recompute_calibration_realtime(
    source: str = "480",
    alpha: float = 10.0,
    lex_mode: str = "rougeL",
    rouge_measure: str = "p",
    sem_mode: str = "bertscore",
    bertscore_measure: str = "f",
    compression_unit: str = "chars",
    cache: bool = True,
    dsn: str = DB_DSN,
):
    """Берёт ПРЕДВЫЧИСЛЕННЫЕ метрики OA-пар из таблицы similarity_metrics
    (через TSM/tsm_db.prepare_dataframe_from_db), считает μ/σ/q_thr/ν на их
    основе. Никакой повторной генерации метрик в ноутбуке не происходит —
    всё уже посчитано и сохранено в БД.

    Args:
        source: фильтр publications.source ('480' и т.п.).
        alpha: α-перцентиль для q_thr_* (нижний хвост распределения q^OA).
        lex_mode/rouge_measure: имя лексической метрики в БД (через
            _LEXICAL_DB_NAME_FACTORY: 'rouge1'|'rougeL' × 'p'|'f'|'r').
        sem_mode/bertscore_measure: имя семантической метрики в БД
            (по умолчанию 'bertscore' × 'f' → BERTScore-F1).
        compression_unit: 'chars' | 'words' (имя компрессионной метрики).
        cache: parquet-кэш по ключу из всех параметров.

    Returns:
        (CalibrationParams, df) или (None, None) при недоступной БД.
        df содержит pub_id, lex, sem, comp, z_*, q_*.
    """
    import hashlib

    cache_dir = KGS_ROOT / "notebooks" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(json.dumps({
        "source": source, "alpha": alpha, "lex_mode": lex_mode,
        "rouge_measure": rouge_measure, "sem_mode": sem_mode,
        "bertscore_measure": bertscore_measure,
        "compression_unit": compression_unit,
    }, sort_keys=True).encode()).hexdigest()[:10]
    cache_file = cache_dir / f"oa_metrics_{key}.parquet"

    if cache and cache_file.exists():
        df = pd.read_parquet(cache_file)
        print(f"[real-data] Загружено из кэша: {cache_file.name} ({len(df)} строк)")
    else:
        # TSM/tsm_db.prepare_dataframe_from_db умеет одним SQL-запросом
        # достать все нужные метрики, в т.ч. для OT-AR (авторский ↔ оригинал).
        tsm_dir = (KGS_ROOT.parent / "TSM").resolve()
        if str(tsm_dir) not in sys.path:
            sys.path.insert(0, str(tsm_dir))
        try:
            from tsm_db import prepare_dataframe_from_db  # type: ignore
            from db import Database  # type: ignore
        except ImportError as exc:
            print(f"[real-data] ImportError: {exc}")
            return None, None
        try:
            db = Database(dsn)
            tsm_df = prepare_dataframe_from_db(
                db, source=source,
                lex_mode=lex_mode,
                sem_mode=sem_mode,
                rouge_measure=rouge_measure,
                bertscore_measure=bertscore_measure,
                compression_unit=compression_unit,
                verbose=False,
            )
            db.close()
        except Exception as exc:
            print(f"[real-data] не удалось загрузить метрики из БД: {exc}")
            return None, None

        oa = tsm_df[tsm_df["comparison"] == "OT-AR"].copy()

        if oa.empty:
            print(f"[real-data] нет OT-AR записей для source={source!r}")
            return None, None
        
        df = oa.rename(columns={
            "lexical": "lex",
            "semantic": "sem",
            "compression_ratio": "comp",
        })[["publication_id", "lex", "sem", "comp"]].rename(
            columns={"publication_id": "pub_id"}
        ).reset_index(drop=True)
        if cache and len(df) > 0:
            df.to_parquet(cache_file)
            print(f"[real-data] Сохранено: {cache_file.name} ({len(df)} строк)")

    if df.empty:
        print("[real-data] OA-пары не получены")
        return None, None

    # μ/σ по реальным метрикам
    mu_lex,  sigma_lex  = float(df["lex"].mean()),  float(df["lex"].std(ddof=1))
    mu_sem,  sigma_sem  = float(df["sem"].mean()),  float(df["sem"].std(ddof=1))
    mu_comp, sigma_comp = float(df["comp"].mean()), float(df["comp"].std(ddof=1))

    df["z_lex"]  = (df["lex"]  - mu_lex)  / sigma_lex
    df["z_sem"]  = (df["sem"]  - mu_sem)  / sigma_sem
    df["z_comp"] = (df["comp"] - mu_comp) / sigma_comp

    # q_i по тем же ядрам, что и compute_q_axes в diagnostics.py
    df["q_lex"]  = df["z_lex"].apply( lambda z: q_kernel(float(z), shape="gaussian"))
    df["q_sem"]  = df["z_sem"].apply( lambda z: q_kernel(float(z), shape="gaussian_asymmetric", h=ASYM_SEM_H,  k=ASYM_SEM_B))
    df["q_comp"] = df["z_comp"].apply(lambda z: q_kernel(float(z), shape="gaussian_asymmetric", h=ASYM_COMP_H, k=ASYM_COMP_B))

    q_thr_lex  = float(np.nanpercentile(df["q_lex"],  alpha))
    q_thr_sem  = float(np.nanpercentile(df["q_sem"],  alpha))
    q_thr_comp = float(np.nanpercentile(df["q_comp"], alpha))

    # Возвращаем clone calib с пересчитанными μ/σ/q_thr и автозаполненными ν
    new_calib = CalibrationParams(**{f.name: getattr(CALIB, f.name) for f in CALIB.__dataclass_fields__.values()})
    
    new_calib.mu_lex, new_calib.sigma_lex = mu_lex, sigma_lex
    new_calib.mu_sem, new_calib.sigma_sem = mu_sem, sigma_sem
    new_calib.mu_comp, new_calib.sigma_comp = mu_comp, sigma_comp
    new_calib.q_thr_lex  = q_thr_lex
    new_calib.q_thr_sem  = q_thr_sem
    new_calib.q_thr_comp = q_thr_comp
    new_calib.classification_alpha = alpha
    new_calib.classification_mode = "kernel"
    new_calib.lex_mode = lex_mode
    new_calib.rouge_measure = rouge_measure
    new_calib.compression_unit = compression_unit
    new_calib.corpus_size = len(df)
    # ν-пороги — инверсия q_thr через те же ядра (см. diagnostics._fill_nu_from_q_thr)
    from src.diagnostics import _fill_nu_from_q_thr
    _fill_nu_from_q_thr(new_calib)

    print(f"[real-data] N={len(df)}, "
          f"μ=({mu_lex:.3f}, {mu_sem:.3f}, {mu_comp:.3f}), "
          f"σ=({sigma_lex:.3f}, {sigma_sem:.3f}, {sigma_comp:.3f})")
    print(f"[real-data] q_thr (α={alpha}%): "
          f"lex={q_thr_lex:.4f}, sem={q_thr_sem:.4f}, comp={q_thr_comp:.4f}")
    print(f"[real-data] ν-пороги: "
          f"lex=[{new_calib.nu_lex_lo:.3f}, {new_calib.nu_lex_hi:.3f}], "
          f"sem=[{new_calib.nu_sem_lo:.3f}, {new_calib.nu_sem_hi:.3f}], "
          f"comp=[{new_calib.nu_comp_lo:.3f}, {new_calib.nu_comp_hi:.3f}]")
    return new_calib, df


# Запуск: метрики берутся из БД, ничего не пересчитывается → быстро.
# Меняйте параметры (alpha, lex_mode, rouge_measure, compression_unit)
# чтобы сравнить разные конвенции — каждая комбинация имеет свой parquet-кэш.
CALIB_REAL, OA_DF = recompute_calibration_realtime(
    source="480",
    alpha=10.0,
    lex_mode="rougeL",
    rouge_measure="p",
    sem_mode="bertscore",
    bertscore_measure="f",
    compression_unit="chars",
    cache=True,
)


# %% [markdown]
# # Часть А. TSM
#
# ## A1. Формы ядер по осям
#
# Ядро `q_kernel(z)` определяет «штраф» за отклонение метрики от типичного
# поведения авторских рефератов. Под `q_inf_mode='asymmetric'`:
#  - **lex** — симметричная гауссиана внутри толерантной зоны `[τ_lex_lo, τ_lex_hi]`;
#  - **sem** — `gaussian_asymmetric` с параметрами `h=ASYM_SEM_H`, `k=ASYM_SEM_B`:
#    правый хвост (высокий sem — «реферат семантически богат») почти не штрафуется;
#  - **comp** — то же `gaussian_asymmetric` с другими константами: разные
#    «крутизны» падения в стороны «слишком сжато» и «слишком длинно».


# %% A1. Kernel shapes
H_LEX = 1
H_SEM = 2
H_COMP = 1.5

K_LEX = 1
K_SEM = 3
K_COMP = 3

# From A3. Threshold table
def find_q_threshold_z(axis: str, calib: CalibrationParams) -> Tuple[float, float]:
    """Возвращает (z_lo, z_hi), при которых q_axis(z) = q_thr_axis."""
    z_grid = np.linspace(-8, 8, 8001)
    if axis == "lex":
        q = np.array([compute_q_axes(z, 0.0, 0.0, calib)[0] for z in z_grid])
        qt = calib.q_thr_lex
    elif axis == "sem":
        q = np.array([compute_q_axes(0.0, z, 0.0, calib, h_sem=H_SEM, k_sem=K_SEM)[1] for z in z_grid])
        qt = calib.q_thr_sem
    else:
        q = np.array([compute_q_axes(0.0, 0.0, z, calib, h_comp=H_COMP, k_comp=K_COMP)[2] for z in z_grid])
        qt = calib.q_thr_comp
    # Точки пересечения q(z) = q_thr — там, где знак (q-qt) меняется.
    diff = q - qt
    cross_idx = np.where(np.diff(np.sign(diff)) != 0)[0]
    if len(cross_idx) == 0:
        return float("nan"), float("nan")
    z_lo = float(z_grid[cross_idx[0]])
    z_hi = float(z_grid[cross_idx[-1]])
    return z_lo, z_hi

def plot_kernel_shapes(calib: CalibrationParams):
    """Рисует q_lex/q_sem/q_comp как функции z, отмечая толерантные зоны и q_thr."""
    z_grid = np.linspace(-3, 7, 401)

    q_lex =  np.array([compute_q_axes(z, 0.0, 0.0, calib, h_lex=H_LEX,   k_lex=K_LEX)[0] for z in z_grid])
    q_sem =  np.array([compute_q_axes(0.0, z, 0.0, calib, h_sem=H_SEM,   k_sem=K_SEM)[1]  for z in z_grid])
    q_comp = np.array([compute_q_axes(0.0, 0.0, z, calib, h_comp=H_COMP, k_comp=K_COMP)[2] for z in z_grid])
    
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    # ν-пороги берём из самой калибровки — они уже посчитаны при load() или
    # calibrate() через _fill_nu_from_q_thr (точки пересечения q(z) = q_thr).
    panels = [
        (axes[0], "lex (симметричная)",   q_lex,  calib.q_thr_lex,  calib.nu_lex_lo,  calib.nu_lex_hi),
        (axes[1], "sem (асимметричная)",  q_sem,  calib.q_thr_sem,  calib.nu_sem_lo,  calib.nu_sem_hi),
        (axes[2], "comp (асимметричная)", q_comp, calib.q_thr_comp, calib.nu_comp_lo, calib.nu_comp_hi),
    ]

    for ax, title, q, qt, nu_lo, nu_hi in panels:
        ax.plot(z_grid, q, lw=2.2, color="#333")
        ax.axhline(qt, color="#d62728", lw=1.3, ls="--", label=r"$q_{thr}$" + f" = {qt:.3f}")
        ax.axvline(0.0, color="#333333", lw=1.0, ls="-")
        ax.axhline(0.0, color="#333333", lw=0.75, ls="-")

        if nu_lo is not None:
            ax.axvline(nu_lo, color="#d62728", lw=1.3, ls=":", label=r"$-\nu$" + f" = {nu_lo:.3f}", ymax=qt)
        if nu_hi is not None:
            ax.axvline(nu_hi, color="#d62728", lw=1.3, ls=":", label=r"$+\nu$" + f" = {nu_hi:.3f}", ymax=qt)

        ax.fill_between(z_grid, 0, q, where=(q < qt), color="#d62728", alpha=0.18, label=r"нарушение ($q < q_{thr}$)")
        ax.set_xlabel(r"значение $z$")
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.05)
        ax.legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel(r"Значение штрафной функции $q(z)$")
    fig.suptitle(r"Формы ядер $q_i(z)$ с порогами $q_{thr}$ "
                 r"и эффективными $\pm \nu$", y=1.02)
    fig.tight_layout()
    _save(fig, "A1_kernel_shapes")
    plt.show()


plot_kernel_shapes(CALIB)


# %% [markdown]
# ## A2. Карта диагностических классов: tau_zscore (legacy) vs kernel (новое)
#
# Двумерная плоскость `(z_lex, z_comp)` при `z_sem = 0` — самый показательный
# срез: видна «толерантная зона» (c1) и направления выхода в c2/c4/c5/c6/c7.
# Слева — старая классификация по жёстким `±τ`-порогам; справа — новая
# через `q_i < q_thr_i` (с асимметричными ядрами).

# %% A2. Class regions
def class_region_map(calib: CalibrationParams, mode: str,
                     z_sem_zero: float = 0.0,
                     n_grid: int = 400) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Сетка z_lex × z_sem → класс c ∈ {1..7}."""
    zl = np.linspace(-4, 4, n_grid)
    zs = np.linspace(-3, 5, n_grid)
    Z = np.zeros((n_grid, n_grid), dtype=int)
    # cur = CalibrationParams(**{f.name: getattr(calib, f.name) for f in calib.__dataclass_fields__.values()})
    # cur.classification_mode = mode
    calib.classification_mode = mode
    for i, x in enumerate(zl):
        for j, y in enumerate(zs):
            if mode == "kernel":
                Z[j, i] = classify_kernel(x, y, z_sem_zero, calib)
            else:
                Z[j, i] = classify(x, y, z_sem_zero, calib)
    return zl, zs, Z


def plot_class_regions(calib: CalibrationParams, z_sem_zero: float = 0.0,
                       oa_df: Optional[pd.DataFrame] = None):
    """Слева tau_zscore, справа kernel — карта классов в (z_lex, z_sem).

    Если передан oa_df — поверх рисуются точки реальных OA-пар.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=False)

    # Цветовая карта по классам
    classes_present = sorted(CLASS_COLORS.keys())
    cmap = mpl.colors.ListedColormap([CLASS_COLORS[c] for c in classes_present])
    bounds = [c - 0.5 for c in classes_present] + [classes_present[-1] + 0.5]
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

    for ax, mode, title in [
        (axes[0], "tau_zscore", r"Legacy: tau_zscore (по $±\tau$)"),
        (axes[1], "kernel",     r"Новый: kernel (по $q_i < q_{thr\ i}$, без зоны)"),
    ]:
        zl, zs, Z = class_region_map(calib, mode=mode, z_sem_zero=z_sem_zero)
        ax.pcolormesh(zl, zs, Z, alpha=0.7, cmap=cmap, norm=norm, shading="auto")
        # τ-границы legacy — рисуем как ориентир
        ax.axvline(calib.nu_lex_lo, color="k", lw=0.6, alpha=0.5)
        ax.axvline(calib.nu_lex_hi, color="k", lw=0.6, alpha=0.5)
        ax.axhline(calib.nu_sem_lo, color="k", lw=0.6, alpha=0.5)
        ax.axhline(calib.nu_sem_hi, color="k", lw=0.6, alpha=0.5)
        # Реальные OA-точки в (z_lex, z_sem) — где живут авторские рефераты
        if oa_df is not None and {"z_lex", "z_sem"}.issubset(oa_df.columns):
            ax.scatter(oa_df["z_lex"], oa_df["z_sem"],
                       s=25, color="white", edgecolor="black", lw=0.4,
                       alpha=0.7, label=f"OA-пары (N={len(oa_df)})")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel(r"$z_{lex}$")
        ax.set_title(title)
    axes[0].set_ylabel(r"$z_{sem}$")
    
    # Общая легенда
    handles = [
        mpl.patches.Patch(color=CLASS_COLORS[c], label=f"c{c}: {CLASS_NAMES.get(c, '?')}")
        for c in classes_present
    ]
    fig.legend(handles=handles, loc="lower center",
               ncol=len(classes_present), bbox_to_anchor=(0.5, -0.05),
               fontsize=9)
    fig.suptitle(r"Карта классов в ($z_{lex}$, $z_{sem}$) при $z_{sem}$"+f" = {z_sem_zero:.2f}", y=1.0)
    fig.tight_layout()
    _save(fig, "A2_class_regions")
    plt.show()


plot_class_regions(CALIB, z_sem_zero=0.0, oa_df=OA_DF)


# %% [markdown]
# ## A3. Численное сравнение порогов: ±τ (legacy) vs τ_eff (новое)

# После удаления толерантной зоны эффективная z-граница класса задаётся как
# `τ_eff = √(−2 ln q_thr)` для симметричного ядра (lex). Для асимметричных
# осей (sem, comp) — численно: `z_lo` и `z_hi` находятся как точки, в которых
# `q_i(z) = q_thr_i`. Колонка `Δ` показывает, насколько новые границы
# жёстче/мягче старых ±τ.

# %% A3. Threshold table
rows = []
for axis, tau_lo, tau_hi, q_thr, nu_lo, nu_hi in [
    ("lex",  CALIB.tau_lex_lo,  CALIB.tau_lex_hi,  CALIB.q_thr_lex,
        CALIB.nu_lex_lo,  CALIB.nu_lex_hi),
    ("sem",  CALIB.tau_sem_lo,  CALIB.tau_sem_hi,  CALIB.q_thr_sem,
        CALIB.nu_sem_lo,  CALIB.nu_sem_hi),
    ("comp", CALIB.tau_comp_lo, CALIB.tau_comp_hi, CALIB.q_thr_comp,
        CALIB.nu_comp_lo, CALIB.nu_comp_hi),
]:
    # Аналитическая инверсия для симметричного гаусса: ν_sym = ±√(−2 ln q_thr).
    # Для sem/comp (асимметричные ядра) реальные ν_lo/ν_hi берём из калибровки
    # (численная инверсия), а столбец ν_sym показан для сравнения.
    nu_sym = float(np.sqrt(-2.0 * np.log(q_thr))) if q_thr and q_thr > 0 else float("nan")
    rows.append({
        "ось":             axis,
        "q_thr":           round(q_thr, 4) if q_thr is not None else None,
        "ν_sym (анал.)":   round(nu_sym, 3),
        "τ_lo (legacy)":   round(tau_lo, 3),
        "τ_hi (legacy)":   round(tau_hi, 3),
        "ν_lo":            round(nu_lo, 3) if nu_lo is not None else None,
        "ν_hi":            round(nu_hi, 3) if nu_hi is not None else None,
        "Δ_lo (ν−τ)":      round(nu_lo - tau_lo, 3) if nu_lo is not None else None,
        "Δ_hi (ν−τ)":      round(nu_hi - tau_hi, 3) if nu_hi is not None else None,
    })
THR_DF = pd.DataFrame(rows)
print(THR_DF.to_string(index=False))


def plot_threshold_compare(calib: CalibrationParams, df: pd.DataFrame):
    """Барный плот: τ-границы и z-эквивалент q_thr-границ для каждой оси."""
    fig, ax = plt.subplots(figsize=(10, 4))
    axes_names = df["ось"].tolist()
    x = np.arange(len(axes_names))
    width = 0.18
    ax.bar(x - 1.5*width, df["τ_lo (legacy)"], width, color="#d62728", label=r"$\tau_{lo}$ (legacy)")
    ax.bar(x + 0.5*width, df["τ_hi (legacy)"], width, color="#d62728", label=r"$\tau_{hi}$ (legacy)")
    ax.bar(x - 0.5*width, df["ν_lo"], width, color="#2ca02c", label=r"$\nu_{lo}$ (новое)")
    ax.bar(x + 1.5*width, df["ν_hi"], width, color="#2ca02c", label=r"$\nu_{hi}$ (новое)")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(axes_names)
    ax.set_ylabel("z (стандартизованное отклонение)")
    ax.set_title(r"Пороги классификации: legacy $\pm\tau$ (перцентили z) vs новые $\nu_{lo,hi}$ (из $q_{thr}$)")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    _save(fig, "A3_threshold_compare")
    plt.show()


plot_threshold_compare(CALIB, THR_DF)


# %% [markdown]
# ## A4. Происхождение порогов q_thr_i

# `q_thr_i` — это α-перцентиль распределения `q_i` на OA-корпусе. Чем меньше
# α, тем строже порог (меньше «нормальных» точек попадёт в нарушение). По
# умолчанию α = 10%.

# Здесь — синтетическая иллюстрация: для каждой оси рисуем гистограмму
# `q_i` на 5000 точек с z ∼ N(0, 1) и отмечаем α-перцентиль.

# %% A4. q_thr derivation
def plot_qthr_derivation(calib: CalibrationParams,
                         oa_df: Optional[pd.DataFrame] = None,
                         n: int = 5000, seed: int = 42):
    """Гистограммы q_i и α-перцентиль.

    Если передан oa_df с колонками q_lex/q_sem/q_comp — используем
    реальные распределения. Иначе — синтетика (z ~ N(0,1)) как fallback.
    """
    if oa_df is not None and {"q_lex", "q_sem", "q_comp"}.issubset(oa_df.columns):
        ql = oa_df["q_lex"].dropna().values
        qs = oa_df["q_sem"].dropna().values
        qc = oa_df["q_comp"].dropna().values
        source = f"реальный OA, N={len(oa_df)}"
    else:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(n)
        ql = np.array([compute_q_axes(zi, 0.0, 0.0, calib)[0] for zi in z])
        qs = np.array([compute_q_axes(0.0, zi, 0.0, calib)[1] for zi in z])
        qc = np.array([compute_q_axes(0.0, 0.0, zi, calib)[2] for zi in z])
        source = f"синтетический z~N(0,1), N={n}"

    alpha = calib.classification_alpha
    p_lex  = float(np.percentile(ql, alpha)) if len(ql)  else float("nan")
    p_sem  = float(np.percentile(qs, alpha)) if len(qs)  else float("nan")
    p_comp = float(np.percentile(qc, alpha)) if len(qc)  else float("nan")

    p_lex_90  = float(np.percentile(ql, 90)) if len(ql)  else float("nan")
    p_sem_90  = float(np.percentile(qs, 90)) if len(qs)  else float("nan")
    p_comp_90 = float(np.percentile(qc, 90)) if len(qc)  else float("nan")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)
    for ax, q, p, name in [
        (axes[0], ql, p_lex,  "lex"),
        (axes[1], qs, p_sem,  "sem"),
        (axes[2], qc, p_comp, "comp"),
    ]:
        sns.histplot(q, bins=40, ax=ax, color="#7f7f7f", edgecolor="white", alpha=0.85)
        ax.axvline(p, color=STYLE["color_legacy"], ls="--", lw=1.6,
                   label=f"α={alpha:.0f}% перцентиль = {p:.3f}")
        ax.set_xlabel(f"q_{name}")
        ax.set_title(f"q_{name}")
        ax.legend(fontsize=9)
    for ax, q, p, name in [
        (axes[0], ql, p_lex_90,  "lex"),
        (axes[1], qs, p_sem_90,  "sem"),
        (axes[2], qc, p_comp_90, "comp"),
    ]:
        sns.histplot(q, bins=40, ax=ax, color="#7f7f7f", edgecolor="white", alpha=0.85)
        ax.axvline(p, color="#163EC4", ls="--", lw=1.6,
                   label=f"α={90:.0f}% перцентиль = {p:.3f}")
        ax.legend(fontsize=9, loc='upper left')

    axes[0].set_title(f"Значения " + r"$q$ " + f"для лексического отклонения", fontsize=10)
    axes[1].set_title(f"Значения " + r"$q$ " + f"для семантического отклонения", fontsize=10)
    axes[2].set_title(f"Значения " + r"$q$ " + f"для отклонения по сжатию", fontsize=10)
    axes[0].set_xlabel(r"$q_{lex}$")
    axes[1].set_xlabel(r"$q_{sem}$")
    axes[2].set_xlabel(r"$q_{comp}$")
    axes[0].set_ylabel("плотность точек")
    axes[1].set_ylabel("плотность точек")
    axes[2].set_ylabel("плотность точек")
    fig.suptitle(r"Распределения $q_i$ и пороги $q_{thr\ i}$" + f"({source})", y=1.02)
    fig.tight_layout()
    _save(fig, "A4_qthr_derivation")
    plt.show()


plot_qthr_derivation(CALIB, oa_df=OA_DF)

# %% [markdown]
# ## A5. Поверхность Q_inf

# `Q_inf(d, r) = q_lex · q_sem · q_comp` — итоговая ссылочно-независимая
# метрика качества. Здесь — её heatmap по плоскости `(z_lex, z_comp)` при
# `z_sem = 0`. Светлая зона в центре — «target» (R*).

# %% A5. Q_inf surface
def plot_qinf_surface(calib: CalibrationParams, z_sem: float = 0.0, n: int = 200,
                      oa_df: Optional[pd.DataFrame] = None):
    zl = np.linspace(-3, 4, n)
    zs = np.linspace(-3, 5, n)
    Q = np.zeros((n, n))
    for i, x in enumerate(zl):
        for j, y in enumerate(zs):
            Q[j, i] = compute_q_inf(x, z_sem, y, params=calib)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    pcm = ax.pcolormesh(zl, zs, Q, cmap=STYLE["cmap_qinf"], shading="auto",
                        vmin=0, vmax=1)
    cbar = plt.colorbar(pcm, ax=ax)
    cbar.set_label("Q_inf")

    # Контур ранней остановки
    # cs = ax.contour(zl, zs, Q, levels=[calib.q_inf_early_stop], colors=["white"], linewidths=1.4)
    # ax.clabel(cs, fmt={calib.q_inf_early_stop: f"q_inf_early_stop = {calib.q_inf_early_stop:.2f}"})

    # legacy τ-зона остаётся как ориентир для глаза (классификация её больше
    # не использует) — позволяет увидеть, насколько сместились границы
    rect = mpl.patches.Rectangle(
        (calib.tau_lex_lo, calib.tau_sem_lo),
        calib.tau_lex_hi - calib.tau_lex_lo,
        calib.tau_sem_hi - calib.tau_sem_lo,
        fill=False, edgecolor="#ec3e3e", linestyle="--", lw=1.0, alpha=0.7,
        label=r"$\tau$-зона"
    )
    ax.add_patch(rect)

    rect = mpl.patches.Rectangle(
        (calib.nu_lex_lo,  calib.nu_sem_lo),
         calib.nu_lex_hi - calib.nu_lex_lo,
         calib.nu_sem_hi - calib.nu_sem_lo,
        fill=False, edgecolor="#ffffff", linestyle="--", lw=1.0, alpha=0.8,
        label=r"$\nu$-зона"
    )
    ax.add_patch(rect)

    # Реальные OA-точки
    if oa_df is not None and {"z_lex", "z_sem"}.issubset(oa_df.columns):
        ax.scatter(oa_df["z_lex"], oa_df["z_sem"],
                   s=20, color="white", edgecolor="black", lw=0.4,
                   alpha=0.7, label=f"OA-пары (N={len(oa_df)})")
    ax.set_xlabel(r"$z_{lex}$")
    ax.set_ylabel(r"$z_{sem}$")
    ax.set_title(f"Q_inf по (z_lex, z_sem) при z_sem={z_sem:.2f}")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    _save(fig, "A5_qinf_surface")
    plt.show()


plot_qinf_surface(CALIB, oa_df=OA_DF)


# %% [markdown]
# ## A6. apply_policy: эффект защиты от зацикливания

# Сравниваем два режима применения политики на синтетическом сценарии:
# модель «осциллирует» между классами c2 и c3 (типичный паттерн «копирующий
# / семантически бедный»). В защищённой версии политика смягчает шаги
# `Δk` и `Δτ` при обнаружении пары осцилляций — это видно как менее
# амплитудная траектория θ.

# %% A6. apply_policy anti-cycling
def simulate_policy_traj(class_seq, anti_cycle: bool):
    theta = get_initial_theta()
    history = []
    for t, cls in enumerate(class_seq):
        # Имитация z: кладём в нужное направление на ±2.0
        zl = 2.0 if cls == 2 else (-1.0 if cls == 4 else 0.0)
        zs = -1.5 if cls == 3 else 0.0
        zc = 2.0 if cls == 5 else (-2.0 if cls == 6 else 0.0)
        ch = list(class_seq[:t]) if anti_cycle else None
        new_theta = apply_policy(
            theta, diagnostic_class=cls,
            z_lex=zl, z_sem=zs, z_comp=zc,
            class_history=ch,
        )
        history.append({
            "iter": t, "class": cls,
            "k": new_theta.k, "tau": new_theta.temperature,
        })
        theta = new_theta
    return pd.DataFrame(history)


def plot_anti_cycling():
    seq = [2, 3, 2, 3, 2, 3]  # осцилляция
    df_no = simulate_policy_traj(seq, anti_cycle=False)
    df_yes = simulate_policy_traj(seq, anti_cycle=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, ylab, col in [(axes[0], "k", "k"), (axes[1], "τ (temperature)", "tau")]:
        ax.plot(df_no["iter"],  df_no[col],  "o-", color=STYLE["color_legacy"],
                label="без защиты от зацикливания")
        ax.plot(df_yes["iter"], df_yes[col], "s-", color=STYLE["color_kernel"],
                label="с защитой (осциллирующая пара)")
        ax.set_xlabel("итерация (sequence c2↔c3)")
        ax.set_ylabel(ylab)
        ax.legend(fontsize=9)
    fig.suptitle("apply_policy: эффект защиты от зацикливания на паре c2↔c3", y=1.02)
    fig.tight_layout()
    _save(fig, "A6_anti_cycling")
    plt.show()


plot_anti_cycling()


# %% [markdown]
# ## A7. Интерактивный «зонд»: z → (q, Q_inf, class)
#
# Слайдеры под `ipywidgets` позволяют потрогать диагностический модуль
# вручную. Если `ipywidgets` не установлен/не активирован — секция
# отрисует статичную «заглушку» при тех же z.

# %% A7. Interactive probe
def render_probe(z_lex: float, z_sem: float, z_comp: float, mode: str = "kernel",
                 calib: CalibrationParams = CALIB):
    """Отрисовка одного «снимка» зонда: q-бары, Q_inf, класс."""
    cur = CalibrationParams(**{f.name: getattr(calib, f.name)
                               for f in calib.__dataclass_fields__.values()})
    cur.classification_mode = mode
    state = diagnose(0.5, 0.7, 0.05, cur)  # затравка для unused
    # Считаем напрямую — не трогаем сырые метрики
    q_lex, q_sem, q_comp = compute_q_axes(z_lex, z_sem, z_comp, cur)
    q_inf = compute_q_inf(z_lex, z_sem, z_comp, params=cur)
    if mode == "kernel":
        cls = classify_kernel(z_lex, z_sem, z_comp, cur)
    else:
        cls = classify(z_lex, z_sem, z_comp, cur)
    cls_code = CLASS_CODES.get(cls, f"c{cls}")
    cls_name = CLASS_NAMES.get(cls, "?")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    # Левая панель: q_i и пороги
    names = ["q_lex", "q_sem", "q_comp"]
    qs = [q_lex, q_sem, q_comp]
    qts = [cur.q_thr_lex, cur.q_thr_sem, cur.q_thr_comp]
    bar_colors = [
        STYLE["color_legacy"] if (mode == "kernel" and qi < qti) else "#5b9bd5"
        for qi, qti in zip(qs, qts)
    ]
    bars = axes[0].bar(names, qs, color=bar_colors, edgecolor="black", lw=0.5)
    for i, qti in enumerate(qts):
        axes[0].hlines(qti, i - 0.4, i + 0.4, colors="k", linestyles="--", lw=1.2)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title(f"q_i  (mode={mode})")
    axes[0].set_ylabel("q")
    for b, v in zip(bars, qs):
        axes[0].annotate(f"{v:.3f}", (b.get_x() + b.get_width()/2, v),
                         ha="center", va="bottom", fontsize=9)

    # Правая панель: класс и Q_inf
    cls_color = CLASS_COLORS.get(cls, "#999")
    axes[1].axis("off")
    axes[1].text(0.5, 0.78, f"класс: {cls_code}",
                 fontsize=18, ha="center", color=cls_color, weight="bold",
                 transform=axes[1].transAxes)
    axes[1].text(0.5, 0.62, cls_name, fontsize=12, ha="center",
                 transform=axes[1].transAxes)
    axes[1].text(0.5, 0.42, f"Q_inf = {q_inf:.4f}", fontsize=14, ha="center",
                 transform=axes[1].transAxes)
    axes[1].text(0.5, 0.22,
                 f"z = ({z_lex:+.2f}, {z_sem:+.2f}, {z_comp:+.2f})",
                 fontsize=11, ha="center", color="#555",
                 transform=axes[1].transAxes)
    fig.tight_layout()
    return fig


def make_interactive_probe(calib: CalibrationParams = CALIB):
    """Создаёт ipywidgets-интерфейс для зонда. Возвращает виджет."""
    try:
        from ipywidgets import interact, FloatSlider, Dropdown
    except ImportError:
        print("ipywidgets не установлен — рендерим статичный снимок при z=(0.5, 0, -0.3).")
        render_probe(0.5, 0.0, -0.3, mode="kernel", calib=calib); plt.show()
        return None

    def _show(z_lex, z_sem, z_comp, mode):
        fig = render_probe(z_lex, z_sem, z_comp, mode=mode, calib=calib)
        plt.show()

    return interact(
        _show,
        z_lex=FloatSlider(value=0.0, min=-4, max=4, step=0.05, description="z_lex"),
        z_sem=FloatSlider(value=0.0, min=-4, max=4, step=0.05, description="z_sem"),
        z_comp=FloatSlider(value=0.0, min=-4, max=4, step=0.05, description="z_comp"),
        mode=Dropdown(options=["kernel", "tau_zscore"], value="kernel",
                      description="режим"),
    )


# В Jupyter раскомментируйте следующую строку, чтобы появились слайдеры:
# make_interactive_probe(CALIB)
# В .py-режиме просто рендерим статический снимок:
fig = render_probe(0.5, 0.0, -0.3, mode="kernel", calib=CALIB)
_save(fig, "A7_probe_static_demo")
plt.show()


# %% [markdown]
# # Часть Б. KGS — данные из БД
#
# Подключаемся к Postgres, забираем все машинные рефераты с `keywords_config`,
# вытаскиваем из них режим (E2/E3/E4/E2-4/E4-rev) и метрики траектории.

# %% B0. Connect & catalog
def fetch_kgs_dataframe(dsn: str = DB_DSN) -> pd.DataFrame:
    """Возвращает плоский DataFrame с одной строкой на машинный реферат.

    Поля: pub_id, abs_id, mode, model_id, model_name, model_version,
    final_class_code, q_inf, total_iterations, reached_target, stop_reason,
    timing_total_s, keywords_config (целиком — для drilldown).
    """
    try:
        from src.db_reader import KGSDatabase
    except ImportError as exc:
        raise RuntimeError(
            f"Не получилось импортировать KGSDatabase: {exc}. "
            f"Запускайте скрипт из KGS/ или с PYTHONPATH=KGS."
        )

    db = KGSDatabase(dsn)
    rows = []
    sql = """
        SELECT a.id            AS abs_id,
               a.publication_id AS pub_id,
               a.text           AS abs_text,
               a.model_id,
               a.keywords_config,
               m.name           AS model_name,
               m.version        AS model_version
        FROM abstracts a
        JOIN models m ON m.id = a.model_id
        WHERE a.abstract_type = 'machine'
          AND a.keywords_config IS NOT NULL
          AND a.keywords_config ? 'mode'
    """
    with db.db.cursor(commit=False) as cur:
        cur.execute(sql)
        for r in cur.fetchall():
            kc = r["keywords_config"] or {}
            rows.append({
                "abs_id": r["abs_id"],
                "pub_id": r["pub_id"],
                "abs_text": r["abs_text"],
                "model_id": r["model_id"],
                "model_name": r["model_name"],
                "model_version": r["model_version"],
                "mode": kc.get("mode"),
                "final_class_code": kc.get("final_class_code"),
                "diagnostic_class": kc.get("diagnostic_class"),
                "q_inf": kc.get("q_inf"),
                "total_iterations": kc.get("total_iterations"),
                "reached_target": kc.get("reached_target"),
                "stop_reason": kc.get("stop_reason"),
                "keywords_available": kc.get("keywords_available"),
                "revise_classes": kc.get("revise_classes"),
                "timing_total_s": (kc.get("timing") or {}).get("total_s"),
                "kc": kc,
            })
    db.close()
    return pd.DataFrame(rows)


try:
    DF = fetch_kgs_dataframe()
    print(f"Загружено строк: {len(DF)}")
    print("Режимы в БД:")
    print(DF.groupby(["mode", "model_name"]).size().to_string())
except Exception as exc:
    logger.error("Не удалось подключиться к БД: %s", exc)
    DF = pd.DataFrame()


# Только Qwen2.5 — у пользователя именно для неё есть данные всех режимов
def filter_qwen25(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    mask = df["model_name"].astype(str).str.contains("Qwen2.5", case=False, na=False)
    return df[mask].copy()


DF_Q25 = filter_qwen25(DF)
print(f"\nQwen2.5: {len(DF_Q25)} строк")
if not DF_Q25.empty:
    print(DF_Q25.groupby("mode").size().to_string())


# %% [markdown]
# ## B1. Распределение финального класса по режимам
#
# Stacked-bar: для каждого режима — какая доля документов закончилась в
# каждом классе c1..c7. c1 (balanced, target R*) — это успех.

# %% B1. Final class distribution per mode
def plot_class_dist_by_mode(df: pd.DataFrame):
    if df.empty or "mode" not in df.columns:
        print("[B1] нет данных — пропускаем")
        return
    pivot = (
        df.dropna(subset=["mode", "final_class_code"])
          .groupby(["mode", "final_class_code"])
          .size()
          .unstack(fill_value=0)
    )
    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0)
    # Сортируем колонки по c-номеру для стабильного цвета
    def class_no(code: str) -> int:
        try:
            return int(str(code).split("_")[0].lstrip("c"))
        except Exception:
            return 99
    cols = sorted(pivot_norm.columns, key=class_no)
    pivot_norm = pivot_norm[cols]
    colors = [CLASS_COLORS.get(class_no(c), "#999") for c in cols]

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot_norm.plot(kind="bar", stacked=True, color=colors, ax=ax,
                    edgecolor="white", lw=0.4)
    ax.set_ylabel("доля документов")
    ax.set_xlabel("режим")
    ax.set_title("Распределение финального класса по режимам (Qwen2.5)")
    ax.legend(title="final_class_code", bbox_to_anchor=(1.02, 1), loc="upper left",
              fontsize=9)
    ax.set_ylim(0, 1)
    plt.xticks(rotation=0)
    fig.tight_layout()
    _save(fig, "B1_class_dist_by_mode")
    plt.show()


plot_class_dist_by_mode(DF_Q25)


# %% [markdown]
# ## B2. Q_inf и T_stop по режимам — boxplot
#
# Распределение качества (Q_inf) и числа итераций (T_stop) для каждого
# режима — позволяет сразу увидеть, где режим даёт более качественный
# вывод и сколько ему для этого нужно итераций.

# %% B2. Q_inf and T_stop boxplots
def plot_qinf_tstop(df: pd.DataFrame):
    if df.empty or "mode" not in df.columns:
        print("[B2] нет данных — пропускаем")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.boxplot(data=df, x="mode", y="q_inf", ax=axes[0], color="#5b9bd5")
    sns.stripplot(data=df, x="mode", y="q_inf", ax=axes[0],
                  color="black", alpha=0.25, size=2.5, jitter=True)
    axes[0].set_title("Q_inf по режимам")
    axes[0].set_ylabel("Q_inf")
    axes[0].set_ylim(0, 1.02)

    sns.boxplot(data=df, x="mode", y="total_iterations", ax=axes[1], color="#f4a261")
    sns.stripplot(data=df, x="mode", y="total_iterations", ax=axes[1],
                  color="black", alpha=0.25, size=2.5, jitter=True)
    axes[1].set_title("T_stop (число итераций) по режимам")
    axes[1].set_ylabel("итераций")

    fig.tight_layout()
    _save(fig, "B2_qinf_tstop_by_mode")
    plt.show()


plot_qinf_tstop(DF_Q25)


# %% [markdown]
# ## B3. Drilldown: одна публикация, траектория по итерациям
#
# Берём публикацию с самым «богатым» E4-rev-прогоном (наибольшее число
# итераций) и показываем эволюцию `(z_lex, z_sem, z_comp)` и сырых метрик
# `(lex, sem, comp_ratio)`. На точках — маркеры `edit_mode` (regenerate
# или конкретный `EDIT_*`). Это и есть «каждая итерация залогирована».

# %% B3. Per-publication drilldown
def pick_drilldown_pub(df: pd.DataFrame, prefer_mode: str = "E4-rev") -> Optional[int]:
    """Выбирает pub_id с длиной траектории ≥ 2, желательно из режима prefer_mode."""
    if df.empty or "mode" not in df.columns:
        return None
    cand = df[df["mode"] == prefer_mode].copy()
    if cand.empty or cand["total_iterations"].fillna(0).max() < 2:
        cand = df.copy()
    cand = cand.dropna(subset=["total_iterations"])
    if cand.empty:
        return None
    row = cand.sort_values("total_iterations", ascending=False).iloc[0]
    return int(row["pub_id"])


def plot_publication_trajectory(df: pd.DataFrame, pub_id: int):
    sub = df[df["pub_id"] == pub_id].copy()
    if sub.empty:
        print(f"[B3] нет записей для pub_id={pub_id}")
        return
    # Для каждого режима, который есть у этой публикации, рисуем 1 ряд графиков
    modes_here = sub["mode"].dropna().unique().tolist()
    fig, axes = plt.subplots(len(modes_here), 2, figsize=(13, 3.4 * len(modes_here)),
                             squeeze=False)
    for i, mode in enumerate(modes_here):
        rec = sub[sub["mode"] == mode].iloc[0]
        traj = ((rec["kc"] or {}).get("trajectory") or {}).get("trajectory") or []
        if not traj:
            axes[i, 0].set_title(f"{mode}: нет траектории в БД (E2/E3 либо старая запись)")
            axes[i, 0].axis("off"); axes[i, 1].axis("off")
            continue
        tdf = pd.DataFrame(traj)
        ax_z, ax_m = axes[i, 0], axes[i, 1]

        # Левая: z по осям
        ax_z.plot(tdf["iteration"], tdf["z_lex"],  "o-", label="z_lex",
                  color="#1f77b4")
        ax_z.plot(tdf["iteration"], tdf["z_sem"],  "s-", label="z_sem",
                  color="#2ca02c")
        ax_z.plot(tdf["iteration"], tdf["z_comp"], "^-", label="z_comp",
                  color="#d62728")
        ax_z.axhline(0, color="k", lw=0.5)
        ax_z.set_title(f"{mode}: pub_id={pub_id} — z по итерациям")
        ax_z.set_xlabel("итерация"); ax_z.set_ylabel("z")
        ax_z.legend(fontsize=9)

        # Правая: сырые метрики + edit_mode маркеры
        if "lex_score" in tdf:
            ax_m.plot(tdf["iteration"], tdf["lex_score"], "o-", label="lex_score",
                      color="#1f77b4")
            ax_m.plot(tdf["iteration"], tdf["sem_score"], "s-", label="sem_score (BERT F1)",
                      color="#2ca02c")
            ax_m.plot(tdf["iteration"], tdf["comp_ratio"], "^-", label="comp_ratio",
                      color="#d62728")
        # edit_mode-аннотации
        if "edit_mode" in tdf:
            for _, r in tdf.iterrows():
                em = r.get("edit_mode")
                if em:
                    short = em.replace("EDIT_", "")
                    ax_m.annotate(short, (r["iteration"], 0.0),
                                  textcoords="offset points",
                                  xytext=(0, 22), ha="center",
                                  fontsize=8, color="#8c564b",
                                  arrowprops=dict(arrowstyle="-", color="#8c564b",
                                                  lw=0.6, alpha=0.6))
        # подписи class_code на каждой точке
        if "class_code" in tdf:
            for _, r in tdf.iterrows():
                ax_m.annotate(str(r["class_code"]).replace("_", "\n"),
                              (r["iteration"], r.get("lex_score", 0)),
                              textcoords="offset points", xytext=(0, -16),
                              ha="center", fontsize=7, color="#555")
        ax_m.axhline(0, color="k", lw=0.5)
        ax_m.set_title(f"{mode}: pub_id={pub_id} — метрики и edit_mode по итерациям")
        ax_m.set_xlabel("итерация"); ax_m.set_ylabel("значение")
        ax_m.legend(fontsize=9, loc="upper right")

    fig.tight_layout()
    _save(fig, f"B3_drilldown_pub{pub_id}")
    plt.show()


PUB_ID = pick_drilldown_pub(DF_Q25, prefer_mode="E4-rev")
if PUB_ID is not None:
    print(f"Drilldown по pub_id = {PUB_ID}")
    plot_publication_trajectory(DF_Q25, PUB_ID)
else:
    print("[B3] не нашли публикацию с траекторией для drilldown")


# %% [markdown]
# ## B4. E4-rev: разбивка edit_mode по классам
#
# Для каждого класса c2..c6 — сколько итераций были regenerate-первыми и
# сколько именно через revise. Это и есть способ увидеть, по какому пути
# реально шла адаптация: revise или regenerate.

# %% B4. edit_mode breakdown
def collect_iter_records(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    if df.empty or "mode" not in df.columns:
        return pd.DataFrame()
    rows = []
    sub = df[df["mode"] == mode]
    for _, rec in sub.iterrows():
        traj = ((rec["kc"] or {}).get("trajectory") or {}).get("trajectory") or []
        for it in traj:
            rows.append({
                "pub_id": rec["pub_id"],
                "iter": it.get("iteration"),
                "class_code": it.get("class_code"),
                "diagnostic_class": it.get("diagnostic_class"),
                "edit_mode": it.get("edit_mode"),
                "lex_score": it.get("lex_score"),
                "sem_score": it.get("sem_score"),
                "comp_ratio": it.get("comp_ratio"),
            })
    return pd.DataFrame(rows)


def plot_edit_mode_breakdown(df: pd.DataFrame):
    rev = collect_iter_records(df, "E4-rev")
    if rev.empty:
        print("[B4] нет E4-rev в БД — пропускаем")
        return
    # Отбираем только классы c2..c6 (revise-кандидаты)
    rev = rev[rev["diagnostic_class"].isin([2, 3, 4, 5, 6])].copy()
    rev["mode_kind"] = rev["edit_mode"].apply(
        lambda x: "regenerate" if (x is None or pd.isna(x)) else "revise"
    )
    counts = rev.groupby(["diagnostic_class", "mode_kind"]).size().unstack(fill_value=0)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    counts.plot(kind="bar", stacked=True, ax=ax,
                color=["#9aa0a6", STYLE["color_kernel"]],
                edgecolor="white", lw=0.4)
    ax.set_xlabel("диагностический класс")
    ax.set_ylabel("число итераций")
    ax.set_title("E4-rev: regenerate vs revise по классам c2..c6")
    ax.set_xticklabels([f"c{c}: {CLASS_NAMES.get(c, '')}" for c in counts.index],
                       rotation=20, ha="right")
    ax.legend(title="режим итерации", fontsize=9)
    fig.tight_layout()
    _save(fig, "B4_edit_mode_breakdown")
    plt.show()


plot_edit_mode_breakdown(DF_Q25)


# %% [markdown]
# ## B5. Авторский vs машинный реферат — scatter (lex × sem)
#
# Для каждой публикации, у которой есть авторский реферат и машинный (по
# каждому режиму), считаем `(rougeL_P, BERTScore_F1)` против документа и
# рисуем scatter. Машинные точки сравниваются с авторскими — это даёт
# наглядную «карту» где машинные рефераты держатся ближе/дальше к
# авторскому стилю и семантике.

# %% B5. Author vs machine scatter
def plot_author_vs_machine(df: pd.DataFrame):
    if df.empty or "mode" not in df.columns:
        print("[B5] нет данных — пропускаем")
        return
    # Извлекаем raw lex/sem уже сохранённые в trajectory.best_summary —
    # либо из kc.trajectory.best_z (z), либо из последней записи trajectory.
    rows = []
    for _, rec in df.iterrows():
        kc = rec["kc"] or {}
        traj_payload = kc.get("trajectory") or {}
        traj = traj_payload.get("trajectory") or []
        if not traj:
            continue
        best_iter = traj_payload.get("best_iteration", 0)
        best = traj[best_iter] if best_iter < len(traj) else traj[-1]
        rows.append({
            "pub_id": rec["pub_id"],
            "mode": rec["mode"],
            "lex_score": best.get("lex_score"),
            "sem_score": best.get("sem_score"),
        })
    plot_df = pd.DataFrame(rows).dropna(subset=["lex_score", "sem_score"])
    if plot_df.empty:
        print("[B5] машинные lex_score/sem_score отсутствуют в trajectory")
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    palette = sns.color_palette("tab10", n_colors=plot_df["mode"].nunique())
    sns.scatterplot(
        data=plot_df, x="lex_score", y="sem_score", hue="mode",
        palette=palette, alpha=0.7, s=42, ax=ax,
    )
    ax.set_xlabel("ROUGE-L / ROUGE-1 (lex_score)")
    ax.set_ylabel("BERTScore F1 (sem_score)")
    ax.set_title("Лучший машинный реферат vs документ — по режимам (Qwen2.5)")
    ax.legend(title="mode", fontsize=9)
    fig.tight_layout()
    _save(fig, "B5_author_vs_machine")
    plt.show()


plot_author_vs_machine(DF_Q25)


# %% [markdown]
# ## B6. E4 vs E4-rev на одной публикации — side-by-side
#
# Если для одного и того же `pub_id` в БД есть и E4, и E4-rev, рисуем
# их траектории Q_inf рядом — это самый прямой способ увидеть, где именно
# revise помог, а где — нет.

# %% B6. E4 vs E4-rev pairwise
def plot_e4_vs_e4rev(df: pd.DataFrame):
    if df.empty or "mode" not in df.columns:
        print("[B6] нет данных — пропускаем")
        return
    e4 = df[df["mode"] == "E4"][["pub_id", "kc"]]
    rev = df[df["mode"] == "E4-rev"][["pub_id", "kc"]]
    common = pd.merge(e4, rev, on="pub_id", suffixes=("_e4", "_rev"))
    if common.empty:
        print("[B6] нет публикаций с обоими режимами — пропускаем")
        return

    # Берём до 4 «интересных» — где траектории разной длины или Q_inf разные
    common["len_e4"] = common["kc_e4"].apply(
        lambda kc: len((kc.get("trajectory") or {}).get("trajectory") or []))
    common["len_rev"] = common["kc_rev"].apply(
        lambda kc: len((kc.get("trajectory") or {}).get("trajectory") or []))
    common["score"] = (common["len_e4"] - common["len_rev"]).abs() + common["len_e4"]
    picks = common.sort_values("score", ascending=False).head(4)

    n = len(picks)
    fig, axes = plt.subplots(n, 1, figsize=(11, 3.2 * n), squeeze=False)
    for i, (_, row) in enumerate(picks.iterrows()):
        ax = axes[i, 0]
        for label, kc, color, marker in [
            ("E4",     row["kc_e4"],  "#1f77b4", "o"),
            ("E4-rev", row["kc_rev"], "#2ca02c", "s"),
        ]:
            traj = (kc.get("trajectory") or {}).get("trajectory") or []
            if not traj:
                continue
            tdf = pd.DataFrame(traj)
            ax.plot(tdf["iteration"], tdf["q_inf"], marker=marker, lw=1.6,
                    color=color, label=label)
            # Отметим revise-итерации крестиками
            if "edit_mode" in tdf:
                rev_pts = tdf[tdf["edit_mode"].notna()]
                ax.scatter(rev_pts["iteration"], rev_pts["q_inf"],
                           s=120, facecolors="none", edgecolors="#8c564b", lw=1.5,
                           label=f"{label}: revise")
        ax.set_title(f"pub_id = {int(row['pub_id'])}: Q_inf по итерациям, E4 vs E4-rev")
        ax.set_xlabel("итерация"); ax.set_ylabel("Q_inf")
        ax.set_ylim(0, 1.02)
        # Уберём дубликаты в legend
        h, l = ax.get_legend_handles_labels()
        seen = {}
        for hi, li in zip(h, l):
            seen.setdefault(li, hi)
        ax.legend(seen.values(), seen.keys(), fontsize=9)
    fig.tight_layout()
    _save(fig, "B6_e4_vs_e4rev_pairs")
    plt.show()


plot_e4_vs_e4rev(DF_Q25)


# %% [markdown]
# ---
# Готово. Все рисунки сохранены в `KGS/notebooks/figures/`.
#
# **Что менять в первую очередь, если хочется поэкспериментировать:**
# - ячейка `Style settings` — палитры, шрифт, dpi, размер.
# - ячейка `Load calibration` — путь к другой калибровке (`calib_*.json`).
# - в `pick_drilldown_pub` — `prefer_mode="E4"` или `"E4-rev"`, чтобы менять
#   фокусную публикацию.
# - функцию `make_interactive_probe` (А7) запускать в Jupyter — появятся
#   слайдеры; можно подменить `CALIB` на свежую через `load_calib_with_fallback(...)`.
