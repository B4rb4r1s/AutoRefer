"""_build_kwe_nb.py — сборка kwe_evaluation.ipynb (аналитика методов извлечения).

Источник данных: modules/KWE/results/evaluation/!final/{exact,lemma,partial}/
summary.csv (финальная оценка, корпус 17k, N=9 991). Артефакты —
results/kwe/{figures,tables}. Билдер = источник истины ноутбука.
"""

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "kwe_evaluation.ipynb"

CELLS: list[tuple[str, str]] = []


def md(src: str) -> None:
    CELLS.append(("markdown", src.strip()))


def code(src: str) -> None:
    CELLS.append(("code", src.strip()))


# ══════════════════════════════════════════════════════════════════════════

md("""
# Оценка методов извлечения ключевых слов (KWE)

Внутренняя оценка методов извлечения КС против **авторских ключевых слов**
(корпус 17k, финальная выборка **N=9 991**; источник —
`modules/KWE/results/evaluation/!final/`). Три режима сопоставления
выделенных КС с авторскими:

* **exact** — точное совпадение поверхностных форм;
* **lemma** — совпадение в начальных формах (леммах);
* **partial** — совпадение подстрок в словосочетаниях.

Метрики: P/R/F1@k (k=5,10,20), MAP, Coverage (доля авторских КС, найденных
хотя бы одним термином метода).

**Методы (10).** Предложенный метод представлен **двумя версиями** (решение
автора — полноправные участники): **KWE-v2 (dep-trees)** — текущий модуль KWE
(обход дерева зависимостей, термины в согласованном им. падеже) и **KWE-v1
(легаси)** — прежняя реализация (`modules/KWE-evaluation`). Базовые:
TF-IDF, BM25, YAKE, RAKE (статистические), TextRank (графовый),
ruTermExtract, spaCy (лингвистические), KeyBERT (нейросетевой).

Покрытие документов: у всех методов 9 991/9 991, у KWE-v1 — 9 895/9 991.
""")

code("""
# Настройка и загрузка
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

from ch4lib import data as D, style as ST

ST.apply_style()
SUB_F = "../kwe/figures"   # относительно ST.FIGURES_DIR → results/kwe/figures
SUB_T = "../kwe/tables"

kw = D.load_kwe_final()
MODES = ["exact", "lemma", "partial"]
print(f"строк: {len(kw)} (методов {kw['method'].nunique()} × режимов 3)")
kw.head(3)
""")

md("""
## T-K1. Сводная таблица: метод × режим сопоставления
""")

code("""
# T-K1: MAP / F1@10 / P@5 / Coverage по режимам
t_k1 = kw.pivot_table(index=["method_label", "family"], columns="match_mode",
                      values=["map", "f1_at_10", "p_at_5", "coverage"])
t_k1.columns = [f"{m}_{mode}" for m, mode in t_k1.columns]
order_cols = [f"{m}_{mode}" for m in ("map", "f1_at_10", "p_at_5", "coverage")
              for mode in MODES]
t_k1 = (t_k1[order_cols].reset_index()
        .sort_values("map_lemma", ascending=False).reset_index(drop=True))
ST.save_table(t_k1, "kwe_T1_summary", markdown=True, latex=True, subdir=SUB_T)
ST.show(t_k1.round(4))
""")

md("""
## T-K2. Ранги методов по MAP в каждом режиме
""")

code("""
# T-K2: ранг (1 — лучший) по MAP; показывает переупорядочение между режимами
ranks = (kw.pivot(index="method_label", columns="match_mode", values="map")
         .rank(ascending=False).astype(int)[MODES])
ranks.columns = [f"ранг_{m}" for m in MODES]
maps = kw.pivot(index="method_label", columns="match_mode", values="map")[MODES]
maps.columns = [f"MAP_{m}" for m in MODES]
t_k2 = (ranks.join(maps).sort_values("ранг_lemma")
        .rename_axis("метод").reset_index())
ST.save_table(t_k2, "kwe_T2_ranks", markdown=True, latex=True, subdir=SUB_T)
ST.show(t_k2.round(4))
keynums = {"ranks": t_k2.to_dict(orient="records")}
""")

md("""
## F-K1. Основной рейтинг: MAP по методам и режимам сопоставления
""")

code("""
# F-K1: горизонтальный dot plot; сортировка по MAP_lemma; версии KWE выделены
order_m = (kw[kw["match_mode"] == "lemma"].sort_values("map")
           ["method_label"].tolist())
fig, ax = plt.subplots(figsize=(7.8, 5.2))
for mode in MODES:
    sub = kw[kw["match_mode"] == mode].set_index("method_label")
    ax.plot([sub.loc[m, "map"] for m in order_m], np.arange(len(order_m)),
            ST.MATCH_MARKERS[mode], color=ST.MATCH_COLORS[mode], ms=7,
            label=D.MATCH_MODE_LABELS[mode])
ax.set_yticks(np.arange(len(order_m)))
ax.set_yticklabels(order_m)
for lbl in ax.get_yticklabels():
    if lbl.get_text().startswith("KWE-"):
        lbl.set_fontweight("bold")
ax.set_xlabel("MAP против авторских КС (N=9 991)")
ax.set_title("Качество методов извлечения по режимам сопоставления")
ax.legend(title="сопоставление", loc="lower right", fontsize=8.5)
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
ST.savefig(fig, "kwe_F1_map_by_mode", subdir=SUB_F)
plt.show()
""")

md("""
## F-K2. Точность–полнота: P@10 × R@10 по режимам
""")

code("""
# F-K2: scatter P@10 vs R@10, панели — режимы, цвет/маркер — семейство
def smart_label(ax, x, y, text, x_mid):
    right = x > x_mid   # точка в правой половине → подпись слева от неё
    ax.annotate(text, (x, y), textcoords="offset points",
                xytext=(-6, 4) if right else (6, 4),
                ha="right" if right else "left",
                fontsize=7.5, color=ST.INK_2)

fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), sharey=False)
for ax, mode in zip(axes, MODES):
    sub = kw[kw["match_mode"] == mode]
    x_mid = sub["r_at_10"].median()
    for _, r in sub.iterrows():
        ax.plot(r["r_at_10"], r["p_at_10"],
                ST.KWE_FAMILY_MARKERS[r["family"]],
                color=ST.KWE_FAMILY_COLORS[r["family"]], ms=7.5, zorder=3)
        if r["method"] in ("dep_tree", "KWE", "textrank", "rutermextract"):
            smart_label(ax, r["r_at_10"], r["p_at_10"], r["method_label"], x_mid)
    ax.margins(x=0.12, y=0.1)
    ax.set_title(D.MATCH_MODE_LABELS[mode])
    ax.set_xlabel("R@10 (полнота)")
axes[0].set_ylabel("P@10 (точность)")
handles = [plt.Line2D([], [], marker=mk, color=ST.KWE_FAMILY_COLORS[f],
                      ls="", ms=7, label=f)
           for f, mk in ST.KWE_FAMILY_MARKERS.items()]
axes[2].legend(handles=handles, loc="lower right", fontsize=7.5)
fig.suptitle("Точность и полнота на топ-10 терминов (подписаны лидеры)",
             y=1.02)
ST.savefig(fig, "kwe_F2_precision_recall", subdir=SUB_F)
plt.show()
""")

md("""
## F-K3. Влияние длины списка: F1@k при k = 5, 10, 20
""")

code("""
# F-K3: F1@k по k; линии — методы (топ-6 по F1@10 lemma цветом, прочие серым)
top6 = (kw[kw["match_mode"] == "lemma"].nlargest(6, "f1_at_10")
        ["method"].tolist())
fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.0), sharex=True)
ks = [5, 10, 20]
for ax, mode in zip(axes, MODES):
    sub = kw[kw["match_mode"] == mode].set_index("method")
    for m in kw["method"].unique():
        vals = [sub.loc[m, f"f1_at_{k}"] for k in ks]
        if m in top6:
            fam = D.KWE_METHOD_FAMILIES[m]
            ax.plot(ks, vals, marker=ST.KWE_FAMILY_MARKERS[fam], ms=5.5,
                    color=ST.KWE_FAMILY_COLORS[fam], lw=1.8,
                    label=D.KWE_METHOD_LABELS[m] if mode == "lemma" else None,
                    zorder=3)
        else:
            ax.plot(ks, vals, color=ST.GRID, lw=1.2, zorder=1)
    ax.set_title(D.MATCH_MODE_LABELS[mode])
    ax.set_xticks(ks)
    ax.set_xlabel("k (длина списка терминов)")
axes[0].set_ylabel("F1@k")
fig.legend(loc="lower center", ncols=3, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Баланс точность/полнота при разной длине списка "
             "(серые — прочие методы)", y=1.02)
fig.subplots_adjust(bottom=0.22)
ST.savefig(fig, "kwe_F3_f1_at_k", subdir=SUB_F)
plt.show()
""")

md("""
## F-K4. Дилемма «точность ранжирования ↔ покрытие»
""")

code("""
# F-K4: MAP vs Coverage (панели — режимы); подписаны лидеры
fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2))
for ax, mode in zip(axes, MODES):
    sub = kw[kw["match_mode"] == mode]
    x_mid = sub["coverage"].median()
    for _, r in sub.iterrows():
        ax.plot(r["coverage"], r["map"],
                ST.KWE_FAMILY_MARKERS[r["family"]],
                color=ST.KWE_FAMILY_COLORS[r["family"]], ms=7.5, zorder=3)
        if r["method"] in ("dep_tree", "KWE", "textrank", "rutermextract",
                           "yake"):
            smart_label(ax, r["coverage"], r["map"], r["method_label"], x_mid)
    ax.margins(x=0.12, y=0.1)
    ax.set_title(D.MATCH_MODE_LABELS[mode])
    ax.set_xlabel("Coverage (доля найденных авторских КС)")
axes[0].set_ylabel("MAP")
handles = [plt.Line2D([], [], marker=mk, color=ST.KWE_FAMILY_COLORS[f],
                      ls="", ms=7, label=f)
           for f, mk in ST.KWE_FAMILY_MARKERS.items()]
axes[0].legend(handles=handles, loc="upper left", fontsize=7.5)
fig.suptitle("Точность ранжирования (MAP) против широты покрытия", y=1.02)
ST.savefig(fig, "kwe_F4_map_vs_coverage", subdir=SUB_F)
plt.show()
""")

md("""
## F-K5. Переупорядочение методов между режимами сопоставления
""")

code("""
# F-K5: slope chart рангов exact → lemma → partial
rk = (kw.pivot(index="method_label", columns="match_mode", values="map")
      .rank(ascending=False).astype(int)[MODES])
fig, ax = plt.subplots(figsize=(7.6, 5.4))
xs = np.arange(3)
for m, row in rk.iterrows():
    method = kw.loc[kw["method_label"] == m, "method"].iloc[0]
    fam = D.KWE_METHOD_FAMILIES[method]
    emph = fam == "предложенный"
    c = ST.KWE_FAMILY_COLORS[fam]
    ax.plot(xs, row.values, marker=ST.KWE_FAMILY_MARKERS[fam],
            color=c, lw=2.2 if emph else 1.2, ms=6.5 if emph else 5,
            alpha=1.0 if emph else 0.55, zorder=3 if emph else 2)
    ax.annotate(m, (-0.06, row["exact"]), ha="right", va="center",
                fontsize=8, color=ST.INK if emph else ST.INK_2,
                fontweight="bold" if emph else "normal")
    ax.annotate(f"{row['partial']}", (2.06, row["partial"]), ha="left",
                va="center", fontsize=8, color=ST.INK_2)
ax.set_xticks(xs)
ax.set_xticklabels([D.MATCH_MODE_LABELS[m] for m in MODES])
ax.set_ylabel("Ранг по MAP (1 — лучший)")
ax.invert_yaxis()
ax.set_yticks(range(1, 11))
ax.set_xlim(-1.6, 2.5)
ax.set_title("Ранги методов при смене режима сопоставления")
ax.grid(axis="y")
ax.grid(axis="x", visible=False)
ST.savefig(fig, "kwe_F5_rank_slope", subdir=SUB_F)
plt.show()
""")

md("""
## Согласованность режимов и версии KWE
""")

code("""
# Spearman между режимами + сравнение KWE-v1 vs KWE-v2
pv = kw.pivot(index="method", columns="match_mode", values="map")
print("Согласованность ранжирований (Spearman ρ):")
for a, b in (("exact", "lemma"), ("lemma", "partial"), ("exact", "partial")):
    rho = sps.spearmanr(pv[a], pv[b])
    print(f"  {a:8} ↔ {b:8}: ρ={rho.statistic:.3f} (p={rho.pvalue:.4f})")
    keynums[f"rho_{a}_{b}"] = round(float(rho.statistic), 3)

v = pv.loc[["dep_tree", "KWE"]].T
v.columns = ["KWE-v2 (dep-trees)", "KWE-v1 (легаси)"]
v["Δ(v2−v1)"] = v["KWE-v2 (dep-trees)"] - v["KWE-v1 (легаси)"]
print()
print("Версии предложенного метода (MAP):")
ST.show(v.round(4), index=True)
ST.save_table(v.round(4).rename_axis("режим").reset_index(),
              "kwe_T3_versions", markdown=True, subdir=SUB_T)
keynums["versions"] = v.round(4).to_dict(orient="index")
""")

md("""
**Что показывают данные (оценка методов извлечения).**

**Предложенный метод — лучший во всех трёх режимах сопоставления** (какая-то
из двух его версий занимает 1-е место всюду): KWE-v2 (dep-trees) — 1-й в
exact (MAP 0.0654, +32% к ближайшему базовому ruTermExtract 0.0495), KWE-v1 —
1-й в lemma (0.1283) и partial (0.2801). Единственный базовый метод,
догоняющий предложенный, — TextRank на partial (0.2542, 2-е место).

**Версии предложенного метода дополняют друг друга.** KWE-v2 выигрывает
точное совпадение поверхностных форм (+73% к v1: 0.0654 против 0.0378) —
прямой эффект нормализации терминов к согласованному именительному падежу;
KWE-v1 берёт lemma (+34%) и partial (+20%) — сказываются различия
конфигурации (в т.ч. больший список терминов на документ). После
лемматизации преимущество нормализации форм исчезает по построению — поэтому
v2 уступает v1 в lemma, оставаясь 2-м среди всех методов.

**Дилемма «точность ↔ покрытие» (F-K4):** TextRank — максимальное покрытие
авторских КС (Coverage 0.80 на partial) при более слабом ранжировании;
предложенный метод — наоборот, точнее в топе списка (лучшие P@5/MAP) при
покрытии 0.64–0.66. Для итерационного контура, куда идёт короткий топ-k
списка, важнее точность топа — выбор предложенного метода обоснован.

**Ранжирования согласованы между режимами** (Spearman ρ: exact↔lemma 0.95,
lemma↔partial 0.75, exact↔partial 0.72) — выбор режима сопоставления меняет
масштаб, но не качественную картину; переупорядочения касаются в основном
пары версий KWE и TextRank (F-K5). Нейросетевой KeyBERT и RAKE на
русскоязычных научных текстах систематически проваливаются (MAP ≤ 0.07 даже
на partial) — извлечение по эмбеддингам/стоп-словам без морфологии и
синтаксиса не работает на этом корпусе.
""")

code("""
import json as _json
out = ST.TABLES_DIR / SUB_T / "_kwe_key_numbers.json"
out.write_text(_json.dumps(keynums, ensure_ascii=False, indent=2, default=str),
               encoding="utf-8")
print("Сохранено:", out.resolve())
""")


# ══════════════════════════════════════════════════════════════════════════

def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python (.auref)", "language": "python", "name": "auref"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, src in CELLS:
        cell = (nbf.v4.new_markdown_cell(src) if kind == "markdown"
                else nbf.v4.new_code_cell(src))
        nb.cells.append(cell)
    nbf.write(nb, OUT)
    print(f"Ноутбук собран: {OUT} ({len(CELLS)} ячеек)")


if __name__ == "__main__":
    build()
