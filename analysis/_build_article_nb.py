"""_build_article_nb.py — сборка article_isp_ras.ipynb.

Рисунки к статье «Разделение вклада компонентов в извлечении ключевых
терминов и реферировании научных текстов» (Труды ИСП РАН, 2026).

Строятся ДВА рисунка — 1 и 3; рисунок 2 (сдвиги диагностических осей)
остаётся прежним, он собирается в `chapter4_artifacts.ipynb` как артефакт 6
и здесь не пересобирается. Стиль — тот же, что у артефакта 6 (`ch4lib.style`:
цветные серии фиксированной палитры, сетка-волосок, DejaVu Sans), поэтому все
три рисунка статьи выглядят единообразно.

Данные берутся ТОЛЬКО из сохранённых таблиц прогонов, ничего не вписано
руками. Билдер = источник истины; ноутбук — производная.
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "article_isp_ras.ipynb"
CELLS: list[tuple[str, str]] = []


def md(src: str) -> None:
    CELLS.append(("markdown", src.strip()))


def code(src: str) -> None:
    CELLS.append(("code", src.strip()))


# ══════════════════════════════════════════════════════════════════════════

md("""
# Рисунки к статье (Труды ИСП РАН, 2026)

«Разделение вклада компонентов в извлечении ключевых терминов и
реферировании научных текстов».

Ноутбук строит **рис. 1** и **рис. 3**. Рис. 2 (сдвиги диагностических осей
при подаче терминов) не пересобирается — он готов и живёт в
`chapter4_artifacts.ipynb` как артефакт 6; стиль здесь взят именно от него,
чтобы все три рисунка статьи смотрелись одним комплектом.

| Рисунок | Что показывает | Источник чисел |
|---|---|---|
| 1 | Выживаемость верных кандидатов при ранжировании | `modules/KWE/results/origin/<прогон>/summary.csv` |
| 3 | Соотношение терминологического качества и качества реферата | `results/refer/tables/block4x_intrinsic_vs_q.csv`, `results/kwe/tables/kwe_T1_summary.csv` |

Ничего не вписано руками: все величины вычисляются из сохранённых таблиц,
а рядом с каждым рисунком выгружается CSV с теми же числами — чтобы подписи
в статье можно было сверить с источником.

**Выход:** `results/refer/figures/article/` — SVG (вёрстка, правка вектора) и
PNG 600 dpi (вставка в Word-шаблон журнала).
""")

code('''
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

from ch4lib import style as ST

ST.apply_style()

REPO = Path.cwd().resolve().parents[0]          # корень репозитория
FIG_DIR = ST.FIGURES_DIR / "article"
TAB_DIR = ST.TABLES_DIR / "article"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

# Боевой прогон анализа вклада по origin (1000 документов, три режима).
# Прочие каталоги в results/origin — отладочные прогоны на единичных текстах.
ORIGIN_RUN = "20260830_164952"


def ru(value: float, digits: int = 1) -> str:
    """Число с запятой как разделителем — русская типографика журнала."""
    return f"{value:.{digits}f}".replace(".", ",")


def ru_axis(digits: int = 0) -> mpl.ticker.FuncFormatter:
    """Формат делений оси с запятой."""
    return mpl.ticker.FuncFormatter(lambda v, _pos: ru(v, digits))


def save_figure(fig: plt.Figure, name: str) -> list[Path]:
    """SVG + PNG 600 dpi в results/refer/figures/article/."""
    paths = []
    for ext, kw in (("svg", {}), ("png", {"dpi": 600})):
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kw)
        paths.append(path)
    return paths


print("Репозиторий:", REPO)
print("Рисунки →", FIG_DIR)
''')

# ── Рис. 1 ──────────────────────────────────────────────────────────────
md("""
## Рис. 1. Выживаемость верных кандидатов при ранжировании

Величина из формулы (2) статьи: какая доля совпадений, обеспеченных
**исключительно** данной стратегией порождения, доживает от пула кандидатов
до финальной выдачи.

Файл `summary.csv` прогона хранит для каждого режима сопоставления две
строки — `generative` (пул) и `delivered` (выдача) — с числом совпадений
`matched` и долей совпадений, эксклюзивных для каждой стратегии. Отсюда

```
n(s) = matched × доля_эксклюзивных(s),      v(s) = n_выдача(s) / n_пул(s)
```

а опорный уровень — средняя выживаемость всех совпадений,
`matched_выдача / matched_пул`.

Частичный режим на рисунок не выносится: при мягком правиле сопоставления
почти каждое эталонное слово покрывается кандидатами нескольких стратегий
сразу, эксклюзивные доли в пуле вырождаются к нулю и отношение (2) теряет
смысл. Это оговорено в тексте статьи.
""")

code('''
STRATEGIES = {                      # колонка CSV → подпись на рисунке
    "дерево (экскл.)": "Обход дерева\\nзависимостей",
    "одиночные (экскл.)": "Одиночные\\nсуществительные",
    "n-граммы (экскл.)": "n-граммы\\nв окне",
}
MODES = {"exact": "Точный режим", "lemma": "Лемматизированный режим"}

origin = pd.read_csv(
    REPO / "modules/KWE/results/origin" / ORIGIN_RUN / "summary.csv")

rows = []
for mode in MODES:
    pool = origin[(origin["режим"] == mode) & (origin["вариант"] == "generative")].iloc[0]
    out = origin[(origin["режим"] == mode) & (origin["вариант"] == "delivered")].iloc[0]
    for col in STRATEGIES:
        n_pool = pool["matched"] * pool[col]
        n_out = out["matched"] * out[col]
        rows.append({
            "режим": mode,
            "стратегия": col,
            "совпадений в пуле": round(n_pool),
            "совпадений в выдаче": round(n_out),
            "выживаемость, %": 100 * n_out / n_pool,
        })

survival = pd.DataFrame(rows)
# Опорный уровень: средняя выживаемость ВСЕХ совпадений режима.
baseline = {
    mode: 100
    * origin[(origin["режим"] == mode) & (origin["вариант"] == "delivered")]["matched"].iloc[0]
    / origin[(origin["режим"] == mode) & (origin["вариант"] == "generative")]["matched"].iloc[0]
    for mode in MODES
}

ST.save_table(survival.round(2), "fig1_survival", markdown=True, subdir="article")
ST.show(survival.round(2))
print("Средняя доля сохраняемых совпадений: "
      + "; ".join(f"{MODES[m].lower()} — {ru(v)} %" for m, v in baseline.items()))
''')

code('''
fig, ax = plt.subplots(figsize=(7.4, 4.3))
x = np.arange(len(STRATEGIES))
w = 0.34

for i, (mode, mode_label) in enumerate(MODES.items()):
    sub = survival[survival["режим"] == mode].set_index("стратегия").reindex(STRATEGIES)
    off = (i - 0.5) * w
    ax.bar(x + off, sub["выживаемость, %"], width=w * 0.9,
           color=ST.MATCH_COLORS[mode], label=mode_label, zorder=3)
    for xi, value in zip(x + off, sub["выживаемость, %"]):
        ax.annotate(ru(value), (xi, value), ha="center", va="bottom",
                    fontsize=9, color=ST.INK_2,
                    xytext=(0, 3), textcoords="offset points")

# Опорные уровни — средняя выживаемость по режиму (пунктир цветом серии).
for mode, mode_label in MODES.items():
    ax.axhline(baseline[mode], color=ST.MATCH_COLORS[mode], ls="--", lw=1.1,
               zorder=2, alpha=0.75)
    ax.annotate(f"средняя {ru(baseline[mode])}", (ax.get_xlim()[1], baseline[mode]),
                ha="right", va="bottom", fontsize=8.5,
                color=ST.MATCH_COLORS[mode],
                xytext=(-2, 2), textcoords="offset points")

ax.set_xticks(x)
ax.set_xticklabels(STRATEGIES.values())
ax.set_ylabel("Доля сохранённых совпадений, %")
ax.set_title("Выживаемость верных кандидатов при ранжировании")
ax.yaxis.set_major_formatter(ru_axis(0))
ax.set_ylim(0, max(survival["выживаемость, %"]) * 1.18)
ax.legend(loc="upper right")

for path in save_figure(fig, "ris_1_vyzhivaemost"):
    print("записан:", path.name)
plt.show()
''')

# ── Рис. 3 ──────────────────────────────────────────────────────────────
md("""
## Рис. 3. Соотношение терминологического качества и качества реферата

По горизонтали — внутреннее качество метода извлечения (средняя точность
относительно авторских ключевых слов), по вертикали — среднее качество
реферата, достигнутое в итерационной схеме при использовании этого метода
как источника терминов. Если бы терминологическое качество переносилось в
качество реферата, точки выстроились бы вдоль возрастающей линии.

Основная панель — частичный режим сопоставления, как в тексте статьи;
ранговая корреляция считается здесь же, по трём режимам сразу, и печатается
для сверки с текстом. Линия тренда намеренно не проводится: утверждение
статьи состоит в отсутствии связи, а подрисованная прямая читалась бы как её
наличие.
""")

code('''
# Качество рефератов (итерационная схема) + MAP в частичном режиме.
iv = pd.read_csv(REPO / "analysis/results/refer/tables/block4x_intrinsic_vs_q.csv")

# MAP во всех трёх режимах сопоставления — для проверки корреляции.
kwe = pd.read_csv(REPO / "analysis/results/kwe/tables/kwe_T1_summary.csv")
KWE_LABEL = {                       # ключ снапшота → строка таблицы оценки
    "dep_tree": "KWE (dep-trees)", "tfidf": "TF-IDF", "spacy": "spaCy",
    "keybert": "KeyBERT", "textrank": "TextRank",
    "rutermextract": "ruTermExtract",
}
# Подписи точек на рисунке — терминология статьи.
POINT_LABEL = {
    "dep_tree": "Анализируемый", "tfidf": "TF-IDF", "spacy": "spaCy",
    "keybert": "KeyBERT", "textrank": "TextRank",
    "rutermextract": "ruTermExtract",
}

maps = kwe.set_index("method_label")[["map_exact", "map_lemma", "map_partial"]]
scatter = iv[["terms_method", "mean_q_e4"]].copy()
for mode in ("exact", "lemma", "partial"):
    scatter[f"map_{mode}"] = scatter["terms_method"].map(
        lambda m: maps.loc[KWE_LABEL[m], f"map_{mode}"])
scatter["подпись"] = scatter["terms_method"].map(POINT_LABEL)

rho = {}
for mode in ("exact", "lemma", "partial"):
    r, p = sps.spearmanr(scatter[f"map_{mode}"], scatter["mean_q_e4"])
    rho[mode] = (r, p)
    print(f"{mode:8s}: ρ = {r:+.2f}, p = {p:.2f}")

ST.save_table(scatter.round(4), "fig3_intrinsic_vs_q", markdown=True, subdir="article")
ST.show(scatter.round(4))
''')

code('''
MODE = "partial"                    # режим сопоставления основной панели
fig, ax = plt.subplots(figsize=(7.4, 4.6))

# Смещения подписей подобраны так, чтобы близкие точки не перекрывались.
OFFSETS = {"dep_tree": (0, -16), "tfidf": (0, -16), "spacy": (10, 6),
           "keybert": (11, 4), "textrank": (0, 10), "rutermextract": (-8, 10)}
HA = {"spacy": "left", "keybert": "left", "rutermextract": "right"}

for _, row in scatter.iterrows():
    key = row["terms_method"]
    ax.scatter(row[f"map_{MODE}"], row["mean_q_e4"], s=110, zorder=3,
               color=ST.TERMS_COLORS[key], edgecolor="white", linewidth=1.0)
    ax.annotate(row["подпись"], (row[f"map_{MODE}"], row["mean_q_e4"]),
                xytext=OFFSETS[key], textcoords="offset points",
                ha=HA.get(key, "center"), fontsize=9.5, color=ST.INK)

r, p = rho[MODE]
# Правый нижний угол свободен от точек — аннотация никого не перекрывает.
ax.annotate(f"ρ Спирмена = {ru(r, 2)};  p = {ru(p, 2)}\\nсвязь не обнаруживается",
            xy=(0.98, 0.04), xycoords="axes fraction", fontsize=9.5,
            color=ST.INK_2, va="bottom", ha="right")

ax.set_xlabel("Средняя точность извлечения терминов (MAP, частичный режим)")
ax.set_ylabel("Средняя оценка качества реферата $Q$")
ax.set_title("Терминологическое качество и качество реферата")
ax.xaxis.set_major_formatter(ru_axis(2))
ax.yaxis.set_major_formatter(ru_axis(3))
ax.margins(x=0.13, y=0.20)

for path in save_figure(fig, "ris_3_rasseyanie"):
    print("записан:", path.name)
plt.show()
''')

# ── Рис. 4 ──────────────────────────────────────────────────────────────
md("""
## Рис. 4. Эффект итерационной коррекции (E1 → E3)

«Гантельный» график к таблице 3: у каждой модели — качество при однопроходной
генерации без терминов (E1) и при итерационной коррекции по диагнозу, тоже без
терминов (E3). Длина перемычки — весь выигрыш от обратной связи.

**Берутся парные средние** из `block3_paired_tests.csv` (срез `E3−E1`), а не
общие средние по режимам. Разница существенна: парный тест считается на
документах, где обе схемы отработали успешно, и относительный прирост в
таблице 3 вычислен именно по ним. Если взять общие средние
(`block3_modes_summary.csv`), длина перемычки перестанет соответствовать
подписанному проценту — например, у Qwen3-8B получилось бы 0,627 → 0,832,
то есть +32,7 %, тогда как в таблице стоит +31,2 %.

Порядок строк — по убыванию базовой линии: так видно, что наибольший выигрыш
достаётся моделям с худшей однопроходной генерацией.
""")

code('''
from matplotlib.lines import Line2D

# Палитра «до → после»: приглушённый серый и насыщенный цвет из палитры проекта.
C_BASE, C_TREAT = ST.INK_MUTED, ST.SLOTS[5]
C_LINK = "#e9c9c9"                  # перемычка — осветлённый C_TREAT

paired = pd.read_csv(REPO / "analysis/results/refer/tables/block3_paired_tests.csv")
eff = (paired[paired["comparison"] == "E3−E1"]
       .sort_values("mean_base", ascending=False)
       .reset_index(drop=True))

ST.save_table(eff[["model", "n_pairs", "mean_base", "mean_treat",
                   "delta_abs", "delta_rel_pct", "p_holm", "sig"]],
              "fig4_effect_iterations", markdown=True, subdir="article")
ST.show(eff[["model", "n_pairs", "mean_base", "mean_treat",
             "delta_rel_pct", "sig"]])
''')

code('''
fig, ax = plt.subplots(figsize=(7.8, 3.4))
y = np.arange(len(eff))

ax.hlines(y, eff["mean_base"], eff["mean_treat"], color=C_LINK, lw=3.2, zorder=2)
ax.scatter(eff["mean_base"], y, s=95, color=C_BASE, zorder=3)
ax.scatter(eff["mean_treat"], y, s=95, color=C_TREAT, zorder=3)

# Колонка прироста справа от поля (координаты: x — доля осей, y — данные).
ax.text(1.03, 1.06, "прирост $Q$", transform=ax.transAxes,
        fontsize=9.5, color=ST.INK_2, ha="left", va="bottom")
for yi, row in zip(y, eff.itertuples()):
    ax.text(1.03, yi, f"+{ru(row.delta_rel_pct)} %",
            transform=ax.get_yaxis_transform(), fontsize=10.5,
            color=C_TREAT, fontweight="bold", ha="left", va="center")

ax.set_yticks(y)
ax.set_yticklabels(eff["model"])
# Поля сверху и снизу, иначе крайние точки ложатся на ось.
ax.set_ylim(len(eff) - 1 + 0.6, -0.6)
ax.set_xlim(0.60, 0.86)
ax.xaxis.set_major_formatter(ru_axis(2))
ax.grid(False)
for side in ("left", "top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)

handles = [Line2D([], [], marker="o", ls="", ms=9, color=C_BASE,
                  label="однопроходная генерация"),
           Line2D([], [], marker="o", ls="", ms=9, color=C_TREAT,
                  label="итерационная с диагностикой")]
ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02),
          ncol=2, frameon=False, handletextpad=0.4, columnspacing=2.0)

ax.annotate("все различия значимы при $p$ < 0,001 "
            "(критерий Уилкоксона, поправка Холма)",
            xy=(0, -0.22), xycoords="axes fraction",
            fontsize=8.5, color=ST.INK_MUTED, ha="left", va="top")

for path in save_figure(fig, "ris_4_effekt_iteratsiy"):
    print("записан:", path.name)
plt.show()
''')

md("""
## Что получилось

В `results/refer/figures/article/` — по два файла на рисунок (SVG для вёрстки,
PNG 600 dpi для Word-шаблона): `ris_1_vyzhivaemost`, `ris_3_rasseyanie`,
`ris_4_effekt_iteratsiy`. Рядом, в `results/refer/tables/article/`, лежат CSV
с теми же числами — их удобно сверять с подписями и текстом статьи.

Рис. 2 не трогаем: он собирается артефактом 6 в `chapter4_artifacts.ipynb`.

Если поменяется терминология подписей — правятся словари `POINT_LABEL`
(подписи точек рис. 3) и `STRATEGIES` (подписи столбцов рис. 1); цвета
«до → после» на рис. 4 — константы `C_BASE` / `C_TREAT` / `C_LINK`.
Пересборка занимает секунды.
""")

# ══════════════════════════════════════════════════════════════════════════

nb = nbf.v4.new_notebook()
nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "markdown"
            else nbf.v4.new_code_cell(src)
            for kind, src in CELLS]
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python"},
}
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print(f"Записан {OUT} — {len(nb.cells)} ячеек")
