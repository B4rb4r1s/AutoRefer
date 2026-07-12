"""_build_nb.py — однократная сборка каркаса chapter4_analysis.ipynb.

Собирает ноутбук из исходников ячеек (nbformat). После сборки ноутбук —
самостоятельный артефакт; повторный запуск билдера ПЕРЕЗАПИШЕТ правки.
"""

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "chapter4_analysis.ipynb"

CELLS: list[tuple[str, str]] = []


def md(src: str) -> None:
    CELLS.append(("markdown", src.strip()))


def code(src: str) -> None:
    CELLS.append(("code", src.strip()))


# ══════════════════════════════════════════════════════════════════════════
# Шапка
# ══════════════════════════════════════════════════════════════════════════

md("""
# Глава 4 — анализ результатов сеточного исследования

Аналитика по брифу «Задание для Claude Code (аналитика)»: проверка тезисов
Главы 4 на данных `portal_runs`/`abstracts`. Анализ ведётся **поверх
экспорт-снапшота** `results/snapshot/` (создан `analysis/export_snapshot.py`,
только SELECT из локальной копии БД) — каждая цифра прослеживается до ячейки.

**Канон анализа (утверждён):**
- 5 моделей сетки; прочие модели БД — в разделе аномалий (§3);
- канонический профиль **`calib-480-v15-rRl`** (α=15, ruRoberta-large);
  три профиля α=10/15/20 — только в блоке 6 (Фаза B);
- режимы E1–E4 (E5/ревизия в исследовании не участвует);
- `dep_tree` = **предложенный метод KWE** («dep-trees» в брифе);
- в режимах с КС (E2/E4) блока 3 источник терминов фиксирован: `dep_tree`;
- парные сравнения — по пересечению документов, Wilcoxon signed-rank +
  поправка Холма + rank-biserial r; приросты абсолютные И относительные;
- повторные прогоны одной конфигурации на документе → берётся последний
  (`run_id` max), объём отброшенного — в §3.

**Оговорка о моделях (§1.3 брифа):** модели неоднородны по размеру и
квантованию (YandexGPT — 8B GGUF; GigaChat3 — 10B MoE ~1.8B актив., GGUF;
Qwen3 — 4B/8B fp16; Qwen2.5 — 7B). Сравнение моделей между собой —
индикативное; выводы главы формулируются про **эффекты режимов/компонентов**,
а не про превосходство конкретной модели.
""")

code("""
# Настройка: библиотека анализа, стиль, снапшот
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

import ch4lib
from ch4lib import data as D, stats as S, style as ST

ST.apply_style()
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)

manifest = D.load_manifest()
items = D.load_items()
traj = D.load_trajectories()
pubs = D.load_publications()

keynums = {}   # ключевые числа для findings.md (сбрасываются в конце)

print("Снапшот:", manifest["created_at"], "| git:",
      (manifest.get("git_commit") or "—")[:12])
print("Счётчики:", json.dumps(manifest["counts"], ensure_ascii=False))
""")

# ══════════════════════════════════════════════════════════════════════════
# §3 Целостность и аномалии
# ══════════════════════════════════════════════════════════════════════════

md("""
## §3. Целостность данных и аномалии

Раздел идёт **до** аналитических блоков: он обосновывает фильтры канона
(что и почему исключено) и защищает выводы главы от артефактов данных.
""")

code("""
# §3.1 Обзор прогонов и ошибки генерации
print("portal_runs по kind × status:")
print(pd.DataFrame(manifest["portal_runs_overview"]).to_string(index=False))

def error_kind(e: str) -> str:
    e = e or ""
    if "не дала приемлемого ответа" in e:
        return "KGS: неприемлемый ответ (3 попытки)"
    if "не удалась" in e or "ReadTimeout" in e or "Connect" in e:
        return "KGS: таймаут/сбой генерации"
    if "KWE" in e:
        return "KWE недоступен"
    return "прочее"

err = items[items["status"] == "error"].copy()
err["error_kind"] = err["error"].map(error_kind)
err["model_short"] = err["model_label"].fillna("(неканонические)")

t_err_kind = (err.groupby("error_kind").size().rename("n")
                 .sort_values(ascending=False).reset_index())
print("\\nПричины ошибок (experiment_item, status=error):")
print(t_err_kind.to_string(index=False))

# Частота ошибок по моделям и режимам (done+error как знаменатель)
de = items[items["status"].isin(["done", "error"]) & items["is_canon_model"]]
t_err_rate = (de.groupby(["model_label", "mode"])
                .agg(n=("run_id", "size"),
                     errors=("status", lambda s: (s == "error").sum()))
                .assign(error_rate=lambda d: (d["errors"] / d["n"]).round(4))
                .reset_index())
ST.save_table(t_err_kind, "anomalies_error_kinds")
ST.save_table(t_err_rate, "anomalies_error_rates")
keynums["errors_total"] = int(len(err))
keynums["error_top_kind"] = t_err_kind.iloc[0].to_dict()
piv = t_err_rate.pivot(index="model_label", columns="mode", values="error_rate")
print("\\nДоля ошибок по модель × режим:")
print(piv.round(3).to_string())
""")

code("""
# §3.2 Неканонические конфигурации и дедупликация повторов
noncanon = items[~items["is_canon_model"]]
t_noncanon = (noncanon.groupby(["model", "status"]).size().rename("n")
              .reset_index().sort_values("n", ascending=False))
print("Неканонические модели (исключены из основного анализа):")
print(t_noncanon.head(15).to_string(index=False))
ST.save_table(t_noncanon, "anomalies_noncanonical_models")

bad_profiles = items[~items["profile_id"].isin(D.PROFILE_ALPHA) &
                     items["profile_id"].notna()]
print(f"\\nПрогонов с профилем вне тройки α: {len(bad_profiles)}")

# Дедупликация: канонические модели, все 3 профиля, только done
canon_all = items[items["is_canon_model"] &
                  (items["status"] == "done") &
                  items["profile_id"].isin(D.PROFILE_ALPHA)].copy()
canon_all, n_dropped = D.dedup_latest(canon_all)
keynums["dedup_dropped"] = int(n_dropped)
print(f"\\nДедупликация повторных прогонов: отброшено {n_dropped} строк "
      f"(политика: последний run_id); осталось {len(canon_all)}")

# Канонический срез для блоков 3–5
canon = canon_all[canon_all["profile_id"] == D.CANONICAL_PROFILE].copy()
print(f"Канонический срез (v15-rRl, 5 моделей, done, дедуп): {len(canon)}")
""")

code("""
# §3.3 Санити-проверки значений и согласованность траекторий
checks = {}
checks["q вне (0,1]"] = int(((canon_all["q"] <= 0) | (canon_all["q"] > 1)).sum())
checks["class вне c1..c7"] = int((~canon_all["class"].isin(D.CLASS_ORDER)).sum())
checks["z с NaN"] = int(canon_all[["z_lex", "z_sem", "z_comp"]]
                        .isna().any(axis=1).sum())
checks["пустые рефераты (chars=0)"] = int((canon_all["summary_chars"]
                                           .fillna(0) == 0).sum())

# Согласованность: result.q == max(траектория.q); iterations == len(траектории)
fb_runs = canon_all[canon_all["use_feedback"]]
tj = traj[traj["run_id"].isin(fb_runs["run_id"])]
agg = tj.groupby("run_id").agg(traj_len=("iteration", "size"),
                               traj_qmax=("q", "max"))
m = fb_runs.merge(agg, left_on="run_id", right_index=True, how="left")
checks["fb-прогоны без траектории"] = int(m["traj_len"].isna().sum())
mm = m.dropna(subset=["traj_len"])
checks["iterations != len(traj)"] = int((mm["iterations"] != mm["traj_len"]).sum())
checks["q != max(traj.q)"] = int((~np.isclose(mm["q"], mm["traj_qmax"],
                                              atol=1e-9)).sum())
print("Санити-проверки (канонические модели, 3 профиля, done, дедуп):")
for k, v in checks.items():
    print(f"  {k}: {v}")
keynums["sanity_checks"] = checks

# Полнота сетки: документов на ячейку (канонический профиль)
cond = canon.assign(condition=lambda d: np.where(
    d["mode"].isin(["E1", "E3"]), d["mode"],
    d["mode"] + "·" + d["terms_method"].fillna("?")))
grid = (cond.pivot_table(index="model_label", columns="condition",
                         values="publication_id", aggfunc="nunique")
        .reindex(D.MODEL_ORDER))
ST.save_table(grid.reset_index(), "anomalies_grid_completeness_v15")
print("\\nПолнота сетки (уникальных документов, профиль v15-rRl):")
print(grid.fillna(0).astype(int).to_string())
""")

md("""
**Что показывают данные (аномалии/целостность).**
Сетка практически полная: YandexGPT, GigaChat и Qwen2.5 имеют 100 документов
на ячейку (единичный пропуск — 99); у Qwen3-4B/8B — 72–97 из-за сбоев
генерации. Все 1174 ошибки — сбои генерации KGS (98% — «неприемлемый ответ за
3 попытки»), **сконцентрированы в Qwen3-4B/8B** (5–18% прогонов, максимум в
E4), у остальных трёх моделей ≈0% — систематическая нестабильность Qwen3-fp16
в этом контуре, требует оговорки при сравнении моделей. Санити-проверки —
0 нарушений: Q∈(0,1], классы валидны, z без NaN, пустых рефератов нет,
траектории согласованы (result.q = max Q траектории; iterations = длина).
Повторные прогоны (4170 строк, ранние тестовые исследования) отброшены по
политике «последний run_id»; неканонические модели (qwen2.5:14b, qwen3.5:*,
saiga_*, '[object Object]' и др.) исключены из основного анализа; в
справочнике `models` — сотни строк-дубликатов с `version=None` (загрязнение
реестра, на анализ не влияет).
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 3
# ══════════════════════════════════════════════════════════════════════════

md("""
## Блок 3. Эффект ключевых слов и обратной связи: E1–E4 (§4.4, положение №1)

Срез: канонический профиль, 5 моделей; для режимов с КС (E2, E4) источник
терминов фиксирован — `dep_tree` (предложенный KWE). Сравнение режимов по
средней Q и доле рефератов в целевой зоне (класс c1).

**Критическая проверка (бриф, обязательная):** действительно ли
однопроходная интеграция КС (**E2**) может быть **не лучше** базовой линии
(**E1**), а прирост от КС проявляется только в итерационном контуре (**E4**)?
""")

code("""
# Т3A: сводка модель × режим (Q, 95% bootstrap-CI, доля c1)
b3 = canon[(canon["mode"].isin(["E1", "E3"])) |
           (canon["mode"].isin(["E2", "E4"]) &
            (canon["terms_method"] == "dep_tree"))].copy()

rows = []
for (mdl, mode), g in b3.groupby(["model_label", "mode"]):
    lo, hi = S.bootstrap_ci_mean(g["q"])
    rows.append({"model": mdl, "mode": mode, "n": len(g),
                 "mean_q": round(g["q"].mean(), 4),
                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                 "median_q": round(g["q"].median(), 4),
                 "share_c1": round((g["class"] == "c1").mean(), 4),
                 "mean_iters": round(g["iterations"].mean(), 2)})
t3a = (pd.DataFrame(rows)
       .assign(model=lambda d: pd.Categorical(d["model"], D.MODEL_ORDER),
               mode=lambda d: pd.Categorical(d["mode"], D.MODE_ORDER))
       .sort_values(["model", "mode"]).reset_index(drop=True))

macro = (t3a.groupby("mode", observed=True)
         .agg(mean_q=("mean_q", "mean"), share_c1=("share_c1", "mean"),
              n=("n", "sum")).round(4).reset_index()
         .assign(model="— в среднем (macro) —"))
t3a_full = pd.concat([t3a, macro], ignore_index=True)
ST.save_table(t3a_full, "block3_modes_summary", markdown=True, latex=True)
print(t3a.to_string(index=False))
print()
print(macro.to_string(index=False))
keynums["b3_macro"] = macro.set_index("mode")["mean_q"].to_dict()
""")

code("""
# Т3B: парные тесты (Wilcoxon по пересечению документов) + поправка Холма
COMPARISONS = [("E2", "E1"), ("E3", "E1"), ("E4", "E1"),
               ("E4", "E2"), ("E4", "E3")]
test_rows = []
for treat, base in COMPARISONS:
    fam = []
    for mdl in D.MODEL_ORDER:
        g = b3[b3["model_label"] == mdl]
        pv = S.paired_frame(g, "mode", base, treat)
        if len(pv) < 10:
            continue
        r = S.wilcoxon_paired(pv[base].values, pv[treat].values)
        r.update({"comparison": f"{treat}−{base}", "model": mdl})
        fam.append(r)
    adj = S.holm([r["p"] for r in fam])
    for r, pa in zip(fam, adj):
        r["p_holm"] = pa
        r["sig"] = S.stars(pa)
    test_rows += fam

t3b = pd.DataFrame(test_rows)[[
    "comparison", "model", "n_pairs", "mean_base", "mean_treat",
    "delta_abs", "delta_rel_pct", "p", "p_holm", "r_rb", "sig"]]
ST.save_table(t3b, "block3_paired_tests", markdown=True, latex=True)
print(t3b.to_string(index=False))

crit = t3b[t3b["comparison"] == "E2−E1"]
keynums["b3_E2_vs_E1"] = crit.to_dict(orient="records")
keynums["b3_E4_vs_E1"] = t3b[t3b["comparison"] == "E4−E1"].to_dict(orient="records")
keynums["b3_E3_vs_E1"] = t3b[t3b["comparison"] == "E3−E1"].to_dict(orient="records")
print("\\nКритическая проверка E2 vs E1: положительных значимых сдвигов:",
      int(((crit["delta_abs"] > 0) & (crit["p_holm"] < 0.05)).sum()),
      "из", len(crit))
""")

code("""
# Рис. F3A: средняя Q по режимам (точки с 95% CI, линии соединяют модель)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
xpos = {m: i for i, m in enumerate(D.MODE_ORDER)}
offsets = np.linspace(-0.22, 0.22, len(D.MODEL_ORDER))
for off, mdl in zip(offsets, D.MODEL_ORDER):
    sub = t3a[t3a["model"] == mdl]
    x = [xpos[m] + off for m in sub["mode"]]
    ax.plot(x, sub["mean_q"], color=ST.MODEL_COLORS[mdl], alpha=0.35,
            lw=1.2, zorder=1)
    ax.errorbar(x, sub["mean_q"],
                yerr=[sub["mean_q"] - sub["ci_lo"], sub["ci_hi"] - sub["mean_q"]],
                fmt=ST.MODEL_MARKERS[mdl], color=ST.MODEL_COLORS[mdl],
                ms=6.5, lw=0, elinewidth=1.4, capsize=2.5, zorder=3,
                label=mdl)
ax.set_xticks(range(4))
ax.set_xticklabels(["E1\\nбез КС, без ОС", "E2\\nКС, без ОС",
                    "E3\\nбез КС, ОС", "E4\\nКС + ОС"])
ax.set_ylabel("Средняя Q (профиль α=15, ruRoberta)")
ax.set_title("Метрика Q по режимам E1–E4 (95% bootstrap-CI; КС: dep-trees/KWE)")
ax.legend(loc="upper left", ncols=2)
ST.savefig(fig, "block3_F3A_q_by_mode")
plt.show()
""")

code("""
# Рис. F3B: доля целевой зоны (c1) по режимам
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for off, mdl in zip(offsets, D.MODEL_ORDER):
    sub = t3a[t3a["model"] == mdl]
    x = [xpos[m] + off for m in sub["mode"]]
    ax.plot(x, sub["share_c1"] * 100, color=ST.MODEL_COLORS[mdl],
            alpha=0.35, lw=1.2, zorder=1)
    ax.plot(x, sub["share_c1"] * 100, ST.MODEL_MARKERS[mdl],
            color=ST.MODEL_COLORS[mdl], ms=6.5, zorder=3, label=mdl)
ax.set_xticks(range(4))
ax.set_xticklabels(["E1\\nбез КС, без ОС", "E2\\nКС, без ОС",
                    "E3\\nбез КС, ОС", "E4\\nКС + ОС"])
ax.set_ylabel("Доля рефератов в целевой зоне (c1), %")
ax.set_title("Достижение целевой зоны по режимам E1–E4")
ax.legend(loc="upper left", ncols=2)
ST.savefig(fig, "block3_F3B_c1_by_mode")
plt.show()
""")

md("""
**Что показывают данные (блок 3).**
**Критическая проверка подтверждена:** однопроходная интеграция КС (E2) не
лучше базовой линии (E1) ни для одной из 5 моделей (0/5 значимых различий
после Холма); у трёх моделей E2 численно *хуже* E1 (до −13.6% отн. у
Qwen3-4B; в среднем по моделям 0.644 против 0.676). Обратная связь, напротив,
даёт большой значимый прирост у **всех** моделей: E3−E1 = +8.8…+26.0% отн.
(все p_holm < 10⁻⁵, r_rb 0.52–0.77), E4−E1 = +9.7…+27.6% (все ***).
Итерационный контур «спасает» интеграцию КС: E4−E2 = +7.8…+43.9% (все ***).
Однако **E4 ≈ E3** (0/5 значимо; 4/5 моделей численно −0.5…−3.0%): поверх
обратной связи ключевые слова прироста Q не добавляют — источник прироста
именно контур коррекции, а не термины. Формулировка положения №1 должна
опираться на пару E1→E4 и E2→E4, но не утверждать превосходство E4 над E3.
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 4
# ══════════════════════════════════════════════════════════════════════════

md("""
## Блок 4. Нужен ли предложенный KWE в контуре: ablation по источнику терминов (§4.4.5)

Срез: режим **E4** (КС+ОС), канонический профиль, 6 источников терминов.
Вопрос: даёт ли `dep_tree` (предложенный KWE) преимущество над базовыми
экстракторами в итерационном контуре — или KWE-модуль избыточен?
""")

code("""
# Т4A: E4 — Q и доля c1 по источнику терминов × модель
b4 = canon[(canon["mode"] == "E4") &
           canon["terms_method"].isin(D.TERMS_ORDER)].copy()

rows = []
for (mdl, tm), g in b4.groupby(["model_label", "terms_method"]):
    lo, hi = S.bootstrap_ci_mean(g["q"])
    rows.append({"model": mdl, "terms_method": tm, "n": len(g),
                 "mean_q": round(g["q"].mean(), 4),
                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                 "share_c1": round((g["class"] == "c1").mean(), 4)})
t4a = (pd.DataFrame(rows)
       .assign(model=lambda d: pd.Categorical(d["model"], D.MODEL_ORDER),
               terms_method=lambda d: pd.Categorical(d["terms_method"],
                                                     D.TERMS_ORDER))
       .sort_values(["model", "terms_method"]).reset_index(drop=True))
macro4 = (t4a.groupby("terms_method", observed=True)
          .agg(mean_q=("mean_q", "mean"), share_c1=("share_c1", "mean"),
               n=("n", "sum")).round(4).reset_index())
ST.save_table(t4a, "block4_terms_summary", markdown=True, latex=True)
ST.save_table(macro4, "block4_terms_macro", markdown=True)
print(macro4.sort_values("mean_q", ascending=False).to_string(index=False))
keynums["b4_macro"] = macro4.set_index("terms_method")["mean_q"].to_dict()
""")

code("""
# Т4B: dep_tree против каждого источника (парный Wilcoxon, Холм внутри модели)
test_rows = []
for mdl in D.MODEL_ORDER:
    g = b4[b4["model_label"] == mdl]
    fam = []
    for tm in [t for t in D.TERMS_ORDER if t != "dep_tree"]:
        pv = S.paired_frame(g, "terms_method", tm, "dep_tree")
        if len(pv) < 10:
            continue
        r = S.wilcoxon_paired(pv[tm].values, pv["dep_tree"].values)
        r.update({"model": mdl, "vs": tm})
        fam.append(r)
    adj = S.holm([r["p"] for r in fam])
    for r, pa in zip(fam, adj):
        r["p_holm"] = pa
        r["sig"] = S.stars(pa)
    test_rows += fam

t4b = pd.DataFrame(test_rows)[[
    "model", "vs", "n_pairs", "mean_base", "mean_treat", "delta_abs",
    "delta_rel_pct", "p", "p_holm", "r_rb", "sig"]]
t4b = t4b.rename(columns={"mean_base": "mean_q_vs",
                          "mean_treat": "mean_q_dep_tree"})
ST.save_table(t4b, "block4_paired_tests", markdown=True, latex=True)
print(t4b.to_string(index=False))
pos = int(((t4b["delta_abs"] > 0) & (t4b["p_holm"] < 0.05)).sum())
print(f"\\ndep_tree значимо лучше в {pos} из {len(t4b)} сравнений "
      f"(указан Δ = dep_tree − базовый)")
keynums["b4_dep_tree_wins"] = {"significant_wins": pos, "total": len(t4b)}
""")

code("""
# Рис. F4A: Q по источникам терминов (E4), dep_tree выделен
order4 = macro4.sort_values("mean_q", ascending=True)["terms_method"].tolist()
fig, ax = plt.subplots(figsize=(8.2, 4.4))
for yi, tm in enumerate(order4):
    sub = t4a[t4a["terms_method"] == tm]
    for mdl in D.MODEL_ORDER:
        row = sub[sub["model"] == mdl]
        if row.empty:
            continue
        ax.plot(row["mean_q"].iloc[0], yi, ST.MODEL_MARKERS[mdl],
                color=ST.MODEL_COLORS[mdl], ms=6.5, zorder=3,
                label=mdl if yi == 0 else None)
    mq = macro4.loc[macro4["terms_method"] == tm, "mean_q"].iloc[0]
    ax.plot([mq, mq], [yi - 0.28, yi + 0.28], color=ST.INK, lw=2.2, zorder=4)
ax.set_yticks(range(len(order4)))
ax.set_yticklabels([D.TERMS_LABELS[t] for t in order4])
for lbl in ax.get_yticklabels():
    if "KWE" in lbl.get_text():
        lbl.set_fontweight("bold")
ax.set_xlabel("Средняя Q в режиме E4 (профиль α=15)")
ax.set_title("Ablation источника терминов в контуре обратной связи\\n"
             "(маркеры — модели; чёрная черта — среднее по моделям)")
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
ST.savefig(fig, "block4_F4A_terms_ablation")
plt.show()
""")

md("""
**Что показывают данные (блок 4).**
**Честный отрицательный результат:** в итерационном контуре (E4) предложенный
KWE (`dep-trees`) значимо не превосходит ни один базовый источник терминов ни
на одной модели — 0 из 25 сравнений после поправки Холма; значимых проигрышей
тоже нет (0/25; ближайшие к значимости — GigaChat vs rutermextract, сырое
p=0.023→Holm 0.117). Межметодный разброс средних Q минимален: 0.782 (KeyBERT)
… 0.810 (TextRank), т.е. ≤3.5% отн.; dep-trees — 0.794. Вывод для §4.4.5:
**качество по Q в контуре ОС нечувствительно к источнику терминов** —
итерационная коррекция компенсирует различия экстракторов (что согласуется с
E4≈E3 блока 3). Преимущество KWE именно по Q в E4 данными не подтверждается;
обоснование модуля KWE следует строить на внутренних метриках извлечения
(полнота/точность терминов), а не на приросте Q контура.
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 5
# ══════════════════════════════════════════════════════════════════════════

md("""
## Блок 5. Поведение итерационного процесса (§4.4.4)

Траектории прогонов с обратной связью (канонический профиль): **E3** (без КС)
и **E4·dep_tree** (канонический контур). Вопросы брифа: плато после 3–4
итераций (обоснование T_max=5); доля немонотонных траекторий и «финал ≠
последняя итерация» (ценность best-so-far); причины останова; прирост Q*−Q₀.
""")

code("""
# Признаки траекторий per-run
b5_runs = canon[(canon["use_feedback"]) &
                ((canon["mode"] == "E3") |
                 ((canon["mode"] == "E4") &
                  (canon["terms_method"] == "dep_tree")))].copy()
tj5 = traj[traj["run_id"].isin(b5_runs["run_id"])].sort_values(
    ["run_id", "iteration"])

def run_features(g: pd.DataFrame) -> pd.Series:
    q = g["q"].values
    return pd.Series({
        "length": len(q),
        "q0": q[0],
        "q_best": q.max(),
        "best_iter": int(q.argmax()),
        "last_iter": len(q) - 1,
        "nonmonotone": bool((np.diff(q) < 0).any()) if len(q) > 1 else False,
        "best_ne_last": int(q.argmax()) != len(q) - 1,
        "gain": q.max() - q[0],
    })


feats = (tj5.groupby("run_id").apply(run_features, include_groups=False)
         .reset_index())
feats = feats.merge(b5_runs[["run_id", "model_label", "mode",
                             "stop_reason"]], on="run_id")

summ_rows = []
for mode, g in feats.groupby("mode"):
    multi = g[g["length"] > 1]
    summ_rows.append({
        "mode": mode, "n_runs": len(g),
        "mean_length": round(g["length"].mean(), 2),
        "share_len1": round((g["length"] == 1).mean(), 4),
        "share_len5": round((g["length"] == 5).mean(), 4),
        "share_nonmonotone_all": round(g["nonmonotone"].mean(), 4),
        "share_nonmonotone_len>1": round(multi["nonmonotone"].mean(), 4),
        "share_best_ne_last": round(g["best_ne_last"].mean(), 4),
        "share_best_ne_last_len>1": round(multi["best_ne_last"].mean(), 4),
        "mean_gain": round(g["gain"].mean(), 4),
        "median_gain": round(g["gain"].median(), 4),
        "mean_gain_len>1": round(multi["gain"].mean(), 4),
        "median_gain_len>1": round(multi["gain"].median(), 4),
        "mean_q0": round(g["q0"].mean(), 4),
        "mean_q_best": round(g["q_best"].mean(), 4),
    })
t5 = pd.DataFrame(summ_rows)
ST.save_table(t5, "block5_trajectory_summary", markdown=True, latex=True)
print(t5.to_string(index=False))
keynums["b5_summary"] = t5.to_dict(orient="records")

stops = (feats.groupby(["mode", "stop_reason"]).size().rename("n")
         .reset_index())
stops["share"] = stops.groupby("mode")["n"].transform(lambda s: s / s.sum())
ST.save_table(stops, "block5_stop_reasons")
print()
print(stops.round(3).to_string(index=False))
keynums["b5_stops"] = stops.to_dict(orient="records")
""")

code("""
# Рис. F5A: динамика Q по итерациям — сырое среднее живых и best-so-far
T_MAX = 5
def curves(g_traj, runs_index):
    raw_mean, alive, bs_mean, bs_q1, bs_q3 = [], [], [], [], []
    # best-so-far с forward-fill до T_max (после останова лучший не меняется)
    bs = (g_traj.pivot(index="run_id", columns="iteration", values="q")
          .reindex(runs_index).cummax(axis=1)
          .reindex(columns=range(T_MAX)).ffill(axis=1))
    raw = g_traj.pivot(index="run_id", columns="iteration", values="q") \\
        .reindex(runs_index).reindex(columns=range(T_MAX))
    for t in range(T_MAX):
        raw_mean.append(raw[t].mean())
        alive.append(int(raw[t].notna().sum()))
        bs_mean.append(bs[t].mean())
        bs_q1.append(bs[t].quantile(0.25))
        bs_q3.append(bs[t].quantile(0.75))
    return raw_mean, alive, bs_mean, bs_q1, bs_q3

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharex=True)
xs = np.arange(T_MAX)
for mode in ["E3", "E4"]:
    ids = feats.loc[feats["mode"] == mode, "run_id"]
    gtr = tj5[tj5["run_id"].isin(ids)]
    raw_mean, alive, bs_mean, bs_q1, bs_q3 = curves(gtr, ids)
    c = ST.MODE_COLORS[mode]
    axes[0].plot(xs, raw_mean, marker=ST.MODE_MARKERS[mode], color=c,
                 label=f"{mode} (сырое среднее живых)")
    axes[1].plot(xs, bs_mean, marker=ST.MODE_MARKERS[mode], color=c,
                 label=f"{mode} (best-so-far)")
    axes[1].fill_between(xs, bs_q1, bs_q3, color=c, alpha=0.13, lw=0)
    if mode == "E4":
        for t, n in enumerate(alive):
            label = f"n(E4)={n}" if t == 0 else f"n={n}"
            axes[0].annotate(label, (t, raw_mean[t]),
                             textcoords="offset points", xytext=(0, -14),
                             ha="center", fontsize=8, color=ST.INK_MUTED)
axes[0].set_title("Средняя Q активных прогонов на итерации t")
axes[1].set_title("Средний best-so-far Q* к итерации t (IQR)")
for ax in axes:
    ax.set_xlabel("Итерация t")
    ax.set_xticks(xs)
axes[0].legend(loc="upper right", fontsize=8.5)
axes[1].legend(loc="lower right", fontsize=8.5)
axes[0].set_ylabel("Q (профиль α=15)")
fig.suptitle("Динамика итерационного процесса (E3 и E4·dep-trees)", y=1.02)
ST.savefig(fig, "block5_F5A_q_dynamics")
plt.show()
""")

code("""
# Рис. F5B: длины траекторий и причины останова
STOP_LABELS = {
    "reached_target": "достигнута цель (c1)",
    "q_early_stop": "ранний останов по Q",
    "t_max_reached": "исчерпан T_max",
    "stagnation": "стагнация",
    "stuck_theta": "θ не изменилась",
}
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
fig.subplots_adjust(wspace=0.52)

width = 0.38
lens = range(1, 6)
for i, mode in enumerate(["E3", "E4"]):
    g = feats[feats["mode"] == mode]
    shares = [100 * (g["length"] == L).mean() for L in lens]
    axes[0].bar(np.array(lens) + (i - 0.5) * width, shares, width=width * 0.94,
                color=ST.MODE_COLORS[mode], label=mode)
axes[0].set_xlabel("Длина траектории, итераций")
axes[0].set_ylabel("Доля прогонов, %")
axes[0].set_title("Распределение длины траектории")
axes[0].set_xticks(list(lens))
axes[0].legend(loc="upper right")

sr_order = list(STOP_LABELS)
ys = np.arange(len(sr_order))
for i, mode in enumerate(["E3", "E4"]):
    g = stops[stops["mode"] == mode].set_index("stop_reason")["share"]
    vals = [100 * g.get(sr, 0.0) for sr in sr_order]
    axes[1].barh(ys + (i - 0.5) * width, vals, height=width * 0.94,
                 color=ST.MODE_COLORS[mode], label=mode)
axes[1].set_yticks(ys)
axes[1].set_yticklabels([STOP_LABELS[s] for s in sr_order], fontsize=9)
axes[1].invert_yaxis()
axes[1].set_xlabel("Доля прогонов, %")
axes[1].set_title("Причины останова")
axes[1].legend()
axes[1].grid(axis="x")
axes[1].grid(axis="y", visible=False)
ST.savefig(fig, "block5_F5B_lengths_stops")
plt.show()
""")

md("""
**Что показывают данные (блок 5).**
Почти половина траекторий (47.6% E3, 46.1% E4) завершается на первой итерации
— реферат сразу попадает в целевую зону; средняя длина 2.05–2.16 итерации,
полные 5 итераций — лишь 6.5–8.2%. Снижение «сырой» средней Q активных
прогонов по итерациям — эффект выбытия успешных (лучшие уходят на t=0–1,
к t=4 остаются трудные документы), а не деградация процесса. Причины останова: цель c1 — 78–83%,
«θ не изменилась» — 9–10%, исчерпание T_max — 6–7%, стагнация — 2–4%
(ранний останов по порогу Q в конфигурации исследования отключён).
**Немонотонность существенна:** среди траекторий длиной >1 Q снижается хотя
бы на одном шаге в 47.6% (E3) и 53.6% (E4) случаев — стратегия best-so-far
необходима; лучший реферат не совпадает с последней итерацией у 27.6% (E3) и
36.9% (E4) многоитерационных прогонов. Средний прирост Q*−Q₀ = +0.118…+0.122
по всем прогонам, а среди многоитерационных — +0.226 (медиана 0.17–0.19);
кривая best-so-far выходит на плато к 3-й итерации — **T_max=5 покрывает
процесс с запасом**.
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 1 (Фаза B)
# ══════════════════════════════════════════════════════════════════════════

md("""
## Блок 1. Сравнение методов реферирования по качеству, E1 (§4.5, положение №2)

Базлайны из `abstracts` (4 дообученных трансформера + 2 экстрактивных):
сырые метрики s_lex/s_sem/s_comp пересчитаны **той же конвенцией TSM** под
энкодером ruRoberta-large (`analysis/server/recompute_baselines.py`; CPU —
значения не зависят от устройства), Q и классы вычисляются здесь ядром TSM
(`ch4lib.qtools` → `modules/TSM/src/q_kernel`) под каноническим профилем.
LLM — режим E1 канонического среза (Q/z из прогонов). Одна метрика, один
энкодер, один профиль — таблицы сопоставимы (бриф §1.2).
""")

code("""
# Т1A: все методы в E1 под каноническим профилем
from ch4lib import qtools as Q

prof15 = Q.load_alpha_profile(15)
base = Q.diagnose_raw(prof15, D.load_baseline_raw())
print("Базлайны:", base.groupby("method_label")["abstract_id"].count().to_dict())

llm_e1 = canon[canon["mode"] == "E1"].copy()
llm_e1["method_label"] = llm_e1["model_label"]
llm_e1["family"] = "LLM"

cols = ["method_label", "family", "publication_id", "q", "class",
        "z_lex", "z_sem", "z_comp"]
e1_all = pd.concat([llm_e1[cols], base[cols]], ignore_index=True)

rows = []
for (lbl, fam), g in e1_all.groupby(["method_label", "family"]):
    lo, hi = S.bootstrap_ci_mean(g["q"])
    rows.append({"method": lbl, "family": fam, "n": len(g),
                 "mean_q": round(g["q"].mean(), 4),
                 "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                 "median_q": round(g["q"].median(), 4),
                 "share_c1": round((g["class"] == "c1").mean(), 4),
                 "mean_z_lex": round(g["z_lex"].mean(), 3),
                 "mean_z_sem": round(g["z_sem"].mean(), 3),
                 "mean_z_comp": round(g["z_comp"].mean(), 3)})
t1a = (pd.DataFrame(rows).sort_values("mean_q", ascending=False)
       .reset_index(drop=True))
ST.save_table(t1a, "block1_e1_methods_summary", markdown=True, latex=True)
print(t1a.to_string(index=False))
keynums["b1_top"] = t1a.head(3)[["method", "mean_q"]].to_dict(orient="records")
keynums["b1_bottom"] = t1a.tail(3)[["method", "mean_q"]].to_dict(orient="records")
""")

code("""
# Парные сравнения: средний Q пяти LLM (per-doc) против каждого базлайна
llm_doc = (llm_e1.groupby("publication_id")["q"].mean()
           .rename("llm_mean"))
fam_rows = []
for lbl, g in base.groupby("method_label"):
    b = g.set_index("publication_id")["q"]
    common = llm_doc.index.intersection(b.index)
    r = S.wilcoxon_paired(b.loc[common].values, llm_doc.loc[common].values)
    r.update({"baseline": lbl,
              "family": g["family"].iloc[0]})
    fam_rows.append(r)
adj = S.holm([r["p"] for r in fam_rows])
for r, pa in zip(fam_rows, adj):
    r["p_holm"] = pa
    r["sig"] = S.stars(pa)
t1b = pd.DataFrame(fam_rows)[[
    "baseline", "family", "n_pairs", "mean_base", "mean_treat", "delta_abs",
    "delta_rel_pct", "p", "p_holm", "r_rb", "sig"]]
t1b = t1b.rename(columns={"mean_base": "mean_q_baseline",
                          "mean_treat": "mean_q_llm",
                          "delta_abs": "delta_llm_minus_baseline"})
ST.save_table(t1b, "block1_paired_llm_vs_baselines", markdown=True, latex=True)
print(t1b.to_string(index=False))
keynums["b1_llm_vs_baselines"] = t1b.to_dict(orient="records")
""")

code("""
# Рис. F1A: средняя Q методов в E1 (сортировка по Q, цвет — семейство)
t1s = t1a.sort_values("mean_q", ascending=True).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(t1s) + 1.4))
ys = np.arange(len(t1s))
for yi, r in t1s.iterrows():
    c = ST.FAMILY_COLORS[r["family"]]
    ax.plot([r["ci_lo"], r["ci_hi"]], [yi, yi], color=c, lw=1.6, zorder=2)
    ax.plot(r["mean_q"], yi, ST.FAMILY_MARKERS[r["family"]], color=c,
            ms=7, zorder=3)
    ax.annotate(f"{r['mean_q']:.3f}", (r["mean_q"], yi),
                textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=8, color=ST.INK_2)
ax.set_yticks(ys)
ax.set_yticklabels(t1s["method"])
handles = [plt.Line2D([], [], marker=ST.FAMILY_MARKERS[f], color=c, ls="",
                      ms=7, label=f) for f, c in ST.FAMILY_COLORS.items()]
ax.legend(handles=handles, loc="lower right", fontsize=8.5)
ax.set_xlabel("Средняя Q в режиме E1 (профиль α=15, ruRoberta; 95% CI)")
ax.set_title("Сравнение методов реферирования по метрике Q (базовая линия E1)")
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
ST.savefig(fig, "block1_F1A_methods_q")
plt.show()
""")

md("""
**Что показывают данные (блок 1).**
В базовой линии E1 все пять LLM занимают верх рейтинга (средняя Q
0.630–0.760); лучший не-LLM метод — ruT5-Gazeta (0.566) — ниже худшей LLM
(Qwen3-8B, 0.630). Разрыв среднего Q пяти LLM на общих документах:
+11.4% отн. к ruT5-Gazeta (**), +26.1% к mT5-XLSum (***), +175.6% к LexRank
и +232.3% к TextRank (***; r_rb=1.0 — LLM лучше на каждом документе),
+272.7% к mBART-Gazeta (***). Доля целевой зоны: LLM 34–61%, ruT5 20%,
mT5 4.6%, экстрактивные и mBART — 0%. Отдельная находка: **mBART-Gazeta
деградирует вне новостного домена** (Q=0.164, z̄_sem=−5.8 — вырожденные
короткие рефераты), тогда как ruT5, обученный на том же корпусе Газеты,
переносится заметно лучше — доменный сдвиг требует явной оговорки. Метрики
базлайнов пересчитаны той же конвенцией (ruRoberta) — сопоставимость
обеспечена; T5-sum (utrobinmv, имя в БД с суффиксом `_2048`) добавляется
тем же скриптом и подхватится автоматически при появлении CSV.
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 2 (Фаза B)
# ══════════════════════════════════════════════════════════════════════════

md("""
## Блок 2. Диагностичность метрики: различает ли она типы методов (§4.3.6, положение №3)

Тот же E1-датасет, что в блоке 1 (LLM + трансформеры + экстрактивные, один
профиль/энкодер). Диаграммы рассеяния в пространстве z с границами зон ν
канонического профиля; распределение диагностических классов по семействам.
Проверка: дают ли разные ТИПЫ методов разные характерные классы (метрика
диагностична), а не сводится к одному числу.
""")

code("""
# Рис. F2A: z-пространство с границами зон (две проекции)
nu15 = Q.nu_dict(prof15)
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)

def zone_lines(ax, xnu, ynu):
    for v in (-xnu["lo"], xnu["hi"]):
        ax.axvline(v, color=ST.INK_MUTED, lw=1.0, ls="--", zorder=1)
    for v in (-ynu["lo"], ynu["hi"]):
        ax.axhline(v, color=ST.INK_MUTED, lw=1.0, ls="--", zorder=1)

def axis_lims(vals, bound_lo, bound_hi, cap=25.0):
    lo = min(float(np.quantile(vals, 0.005)), -bound_lo) - 0.8
    hi = max(float(np.quantile(vals, 0.995)), bound_hi) + 0.8
    return max(lo, -cap), min(hi, cap)

for fam in ["LLM", "трансформер", "экстрактивный"]:
    g = e1_all[e1_all["family"] == fam]
    for ax, (xc, yc) in zip(axes, (("z_lex", "z_sem"), ("z_comp", "z_sem"))):
        ax.scatter(g[xc], g[yc], s=11, alpha=0.35, lw=0,
                   color=ST.FAMILY_COLORS[fam],
                   marker=ST.FAMILY_MARKERS[fam], label=fam)

zone_lines(axes[0], nu15["lex"], nu15["sem"])
axes[0].set_xlabel("z_lex (лексическое перекрытие)")
axes[0].set_ylabel("z_sem (семантическая близость)")
zone_lines(axes[1], nu15["comp"], nu15["sem"])
axes[1].set_xlabel("z_comp (коэффициент сжатия)")

ylims = axis_lims(e1_all["z_sem"], nu15["sem"]["lo"], nu15["sem"]["hi"])
axes[0].set_xlim(*axis_lims(e1_all["z_lex"], nu15["lex"]["lo"],
                            nu15["lex"]["hi"]))
axes[1].set_xlim(*axis_lims(e1_all["z_comp"], nu15["comp"]["lo"],
                            nu15["comp"]["hi"]))
for ax in axes:
    ax.set_ylim(*ylims)
n_out = int(((e1_all["z_sem"] < ylims[0]) | (e1_all["z_sem"] > ylims[1])).sum())
if n_out:
    axes[0].annotate(f"вне поля по z_sem: {n_out} точек (0.5% хвост)",
                     xy=(0.98, 0.02), xycoords="axes fraction", ha="right",
                     fontsize=8, color=ST.INK_MUTED)
leg = axes[0].legend(loc="upper left", fontsize=8.5, markerscale=1.8)
for lh in leg.legend_handles:
    lh.set_alpha(1.0)
fig.suptitle("Диагностическое пространство z (E1; пунктир — границы зон ν, α=15)",
             y=0.98)
ST.savefig(fig, "block2_F2A_z_scatter")
plt.show()
""")

code("""
# Т2B + рис. F2C: распределение классов c1–c7 по семействам
t2b = (e1_all.groupby(["family", "class"]).size().rename("n").reset_index())
t2b["share"] = t2b.groupby("family")["n"].transform(lambda s: s / s.sum())
ST.save_table(t2b, "block2_class_by_family", markdown=True)
pv = (t2b.pivot(index="family", columns="class", values="share")
      .reindex(["LLM", "трансформер", "экстрактивный"])
      .reindex(columns=D.CLASS_ORDER).fillna(0))
print((pv * 100).round(1).to_string())
keynums["b2_class_by_family"] = pv.round(4).to_dict(orient="index")

fig, ax = plt.subplots(figsize=(7.6, 3.6))
left = np.zeros(len(pv))
for cls in D.CLASS_ORDER:
    vals = pv[cls].values * 100
    ax.barh(np.arange(len(pv)), vals, left=left, height=0.62,
            color=ST.CLASS_COLORS[cls], label=D.CLASS_LABELS[cls],
            edgecolor="white", lw=1.2)
    for yi, (v, l) in enumerate(zip(vals, left)):
        if v >= 6:
            ax.text(l + v / 2, yi, f"{v:.0f}%", va="center", ha="center",
                    fontsize=8, color="white", fontweight="bold")
    left += vals
ax.set_yticks(np.arange(len(pv)))
ax.set_yticklabels(pv.index)
ax.invert_yaxis()
ax.set_xlabel("Доля рефератов, %")
ax.set_title("Диагностические классы по семействам методов (E1, α=15)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2,
          fontsize=8)
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
ST.savefig(fig, "block2_F2C_classes_by_family")
plt.show()
""")

md("""
**Что показывают данные (блок 2).**
Метрика **диагностична**: три семейства дают три разных характерных профиля
классов. LLM — 47% c1 при 26% c5 (недостаточное сжатие — «пишут длинно»);
дообученные трансформеры — 75% c6 (избыточное сжатие: короткие рефераты
новостного формата) и 12% c3 (семантическая неполнота); экстрактивные —
86% c5 и 12% c2 при **нуле** c1. Ожидание «экстрактивные тяготеют к c2»
уточняется данными: копирование отчётливо видно в z-пространстве
(вертикальная полоса z_lex=+3.18 — потолок ROUGE-P=1 у выдержек из
оригинала), но приоритетная классификация κ(z) проверяет сжатие раньше
копирования, поэтому большинство экстрактивных рефератов получает c5, а c2
достаётся 12%. Кластеры семейств в z-пространстве разделяются визуально
(полоса экстрактивных; вырожденный кластер mBART при z_sem≈−6) — метрика
различает ТИПЫ методов по характеру отклонений, а не сводится к одному
числу.
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 6 (Фаза B)
# ══════════════════════════════════════════════════════════════════════════

md("""
## Блок 6. Устойчивость калибровки и чувствительность метрики к α (§4.3)

Тройка ruRoberta-профилей: α=10 (файл `calib_480_2026-07-05`), α=15
(`calib-480-v15-rRl`, канонический), α=20 (`calib-480-v20-rRl`) — метод
`kfold_avg`, корпус 412. **По построению Q не зависит от α** (α задаёт лишь
q-перцентильные пороги → границы ν для классификации; в Q входят только
μ/σ и ядра h_x/β, у тройки они общие) — чувствительность к α корректно
формулировать как сдвиг **классов** и доли целевой зоны.

Дополнительно — верификация: какими параметрами реально считались армы
сетки (сверка сохранённых z/Q/классов с пересчётом из сырых метрик БД).
""")

code("""
# Параметры тройки профилей + верификация армов
profs = {a: Q.load_alpha_profile(a) for a in (10, 15, 20)}
rows = []
for a, p in profs.items():
    rows.append({
        "alpha": a, "file": Q.ALPHA_PROFILE_FILES[a],
        "thr_lex": round(p.thresholds.lex, 4),
        "thr_sem": round(p.thresholds.sem, 4),
        "thr_comp": round(p.thresholds.comp, 4),
        "nu_lex": round(p.nu["lex"].hi, 3),
        "nu_sem_lo": round(p.nu["sem"].lo, 3),
        "nu_sem_hi": round(p.nu["sem"].hi, 3),
        "nu_comp_lo": round(p.nu["comp"].lo, 3),
        "nu_comp_hi": round(p.nu["comp"].hi, 3),
    })
t6a = pd.DataFrame(rows)
ST.save_table(t6a, "block6_profiles_by_alpha", markdown=True, latex=True)
print(t6a.to_string(index=False))
p15 = profs[15]
print(f"\\nОбщие μ: lex={p15.mu.lex:.4f} sem={p15.mu.sem:.4f} "
      f"comp={p15.mu.comp:.4f};  σ: {p15.sigma.lex:.4f}/"
      f"{p15.sigma.sem:.4f}/{p15.sigma.comp:.4f}")
print(f"meta: corpus={p15.meta.corpus_size}, method={p15.meta.method}, "
      f"выбросов={p15.meta.outliers.get('count')}, "
      f"нормальность p: {p15.meta.normality_p}")
print("bootstrap_ci:", p15.meta.bootstrap_ci or "не сохранён в профиле")

# Верификация армов: пересчёт z/класса/Q из сырых метрик БД
raw_m = D.load_raw_metrics()
ver_rows = []
for arm, alpha in D.PROFILE_ALPHA.items():
    g = canon_all[(canon_all["profile_id"] == arm)
                  & canon_all["abstract_id"].notna()]
    g = g.assign(abstract_id=g["abstract_id"].astype("int64"))
    g = g.merge(raw_m, on="abstract_id", how="inner")
    dz = Q.z_from_raw(profs[alpha], g["s_lex"], g["s_sem"], g["s_comp"])
    dz.index = g.index
    dev = (dz["z_sem"] - g["z_sem"]).abs()
    cls = Q.classify_z(profs[alpha], dz)
    q_re = Q.quality_z(profs[alpha], dz)
    bad = g[dev > 1e-6]
    ver_rows.append({
        "arm_profile_id": arm, "alpha": alpha, "n": len(g),
        "max_abs_dz_sem": f"{float(dev.max()):.2e}",
        "n_deviant": int(len(bad)),
        "deviant_dates": (f"{bad['created_at'].min():%m-%d}…"
                          f"{bad['created_at'].max():%m-%d}"
                          if len(bad) else "—"),
        "class_match": round((cls.values == g["class"].values).mean(), 4),
        "max_abs_dq": f"{float(np.abs(q_re.values - g['q'].values).max()):.2e}",
    })
t6v = pd.DataFrame(ver_rows)
ST.save_table(t6v, "block6_arm_verification", markdown=True)
print()
print(t6v.to_string(index=False))
keynums["b6_verification"] = t6v.to_dict(orient="records")
""")

code("""
# Чувствительность классов к α: фиксированный срез (v15-арм), переклассификация
zc = b3[["model_label", "mode", "q", "z_lex", "z_sem", "z_comp"]].copy()
sens_rows = []
for a in (10, 15, 20):
    cls = Q.classify_z(profs[a], zc)
    zc[f"class_a{a}"] = cls.values
    for mode, g in zc.groupby("mode"):
        sens_rows.append({"alpha": a, "mode": mode, "n": len(g),
                          "share_c1": round((g[f"class_a{a}"] == "c1").mean(), 4)})
t6s = pd.DataFrame(sens_rows)
ST.save_table(t6s, "block6_alpha_sensitivity_c1", markdown=True, latex=True)
print(t6s.pivot(index="mode", columns="alpha", values="share_c1").to_string())
keynums["b6_alpha_c1"] = t6s.to_dict(orient="records")

dist = {a: zc[f"class_a{a}"].value_counts(normalize=True)
        .reindex(D.CLASS_ORDER).fillna(0) for a in (10, 15, 20)}
t6d = pd.DataFrame(dist).rename_axis("class").reset_index()
t6d.columns = ["class", "a10", "a15", "a20"]
ST.save_table(t6d.round(4), "block6_alpha_class_distribution")

# Упорядочение режимов по Q — α-инвариантно (Q не пересчитывается):
order_by_mode = zc.groupby("mode")["q"].mean().sort_values(ascending=False)
print("\\nПорядок режимов по средней Q (одинаков для любого α):",
      list(order_by_mode.index))

fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
fig.subplots_adjust(wspace=0.35)
for mode in D.MODE_ORDER:
    sub = t6s[t6s["mode"] == mode]
    axes[0].plot(sub["alpha"], sub["share_c1"] * 100,
                 marker=ST.MODE_MARKERS[mode], color=ST.MODE_COLORS[mode],
                 label=mode)
axes[0].set_xticks([10, 15, 20])
axes[0].set_xlabel("α (перцентиль отсечения)")
axes[0].set_ylabel("Доля целевой зоны (c1), %")
axes[0].set_title("Доля c1 при переклассификации под α")
axes[0].legend(fontsize=8.5)

bottoms = np.zeros(3)
xs6 = np.arange(3)
for cls in D.CLASS_ORDER:
    vals = t6d.set_index("class").loc[cls, ["a10", "a15", "a20"]].values * 100
    axes[1].bar(xs6, vals, bottom=bottoms, width=0.58,
                color=ST.CLASS_COLORS[cls], label=D.CLASS_LABELS[cls],
                edgecolor="white", lw=1.0)
    bottoms += vals
axes[1].set_xticks(xs6)
axes[1].set_xticklabels(["α=10", "α=15", "α=20"])
axes[1].set_ylabel("Доля рефератов, %")
axes[1].set_title("Распределение классов (E1–E4, v15-арм)")
axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5)
ST.savefig(fig, "block6_F6A_alpha_sensitivity")
plt.show()
""")

md("""
**Что показывают данные (блок 6).**
Тройка ruRoberta-профилей построена методом `kfold_avg` (корпус 412,
исключено 67 выбросов) и имеет **общие μ/σ** — профили различаются только
порогами и границами ν (α=10 — самые широкие, α=20 — самые узкие);
нормальность осей: sem p=0.95 (нормальна), lex p=0.01, comp p≈10⁻¹⁸
(не нормальны — использование перцентильных порогов, а не параметрических,
обосновано); bootstrap-CI в профилях не сохранён. **Верификация армов:**
v15/v20 — точное совпадение с пересчётом из сырых метрик (Δz=0, классы
100%, ΔQ=0); в арме α=10 — 379 из 7103 прогонов (5.3%), датированных
04–05.07 (переходное окно установки ruRoberta-профилей на сервере),
считались другим профилем; совпадение классов 99.4%; канонический анализ
(v15-арм) не затронут, при работе с v10-армом это подмножество следует
исключать по датам. **Чувствительность к α:** доля целевой зоны монотонно
сужается с ростом α (E1: 56→47→39%; E3: 86→80→66%; E4: 81→74→62%), но
упорядочение режимов (E3 ≳ E4 > E1 > E2) сохраняется при всех α; сама Q
α-инвариантна по построению (подтверждено пересчётом: ΔQ=0 под любым
профилем тройки) — основные выводы главы робастны к выбору α.
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 4 — дополнение: внутренняя оценка KWE
# ══════════════════════════════════════════════════════════════════════════

md("""
## Блок 4 — дополнение: внутренняя оценка методов извлечения (KWE)

Ablation по Q (блок 4) показал нечувствительность контура к источнику
терминов → обоснование KWE переносится на **внутренние метрики извлечения**.
Здесь: (а) новая оценка (2026-07-11) — методы из БД (`publication_keywords`,
корпус 17k, N=16 866) против авторских КС, три режима сопоставления
(exact / lemma / partial); (б) сверка со старой оценкой (2026-04, выборка
5000 док, partial) — воспроизводимость; (в) сопоставление внутреннего
качества терминов с внешним поведением в контуре (Q из блока 4).
""")

code("""
# Новая внутренняя оценка: таблица метод × режим сопоставления
kwe_new = D.load_kwe_eval_new()
t_kwe = (kwe_new.pivot_table(index="method", columns="match_mode",
                             values="map")
         .sort_values("partial", ascending=False).round(4))
t_kwe.columns = [f"MAP_{c}" for c in t_kwe.columns]
extra = (kwe_new[kwe_new["match_mode"] == "partial"]
         .set_index("method")[["p_at_5", "f1_at_10", "coverage"]].round(4))
t_kwe = t_kwe.join(extra).reset_index()
ST.save_table(t_kwe, "block4x_kwe_intrinsic_new", markdown=True, latex=True)
print(t_kwe.to_string(index=False))
keynums["kwe_new_top"] = t_kwe.head(3).to_dict(orient="records")

# Сверка со старой оценкой (партиальное сопоставление)
kwe_old = D.load_kwe_eval_old()
merged = (kwe_old[["method", "MAP"]].rename(columns={"MAP": "map_old_5000"})
          .merge(kwe_new[kwe_new["match_mode"] == "partial"]
                 [["method", "map"]].rename(columns={"map": "map_new_16866"}),
                 on="method", how="inner"))
rho_on = sps.spearmanr(merged["map_old_5000"], merged["map_new_16866"])
merged = merged.sort_values("map_new_16866", ascending=False).round(4)
ST.save_table(merged, "block4x_kwe_old_vs_new", markdown=True)
print()
print(merged.to_string(index=False))
print(f"Spearman ρ(старая, новая) = {rho_on.statistic:.3f} "
      f"(p={rho_on.pvalue:.2g}, n={len(merged)})")
keynums["kwe_old_new_spearman"] = round(float(rho_on.statistic), 3)
""")

code("""
# Внутреннее качество терминов vs внешний Q контура (блок 4)
q_e4 = (pd.Series(keynums["b4_macro"]).rename("mean_q_e4")
        .rename_axis("terms_method").reset_index())
kwe_map = (kwe_new[kwe_new["match_mode"] == "partial"][["method", "map"]]
           .assign(terms_method=lambda d: d["method"].map(D.KWE_TO_TERMS))
           .dropna(subset=["terms_method"]))
ix = kwe_map.merge(q_e4, on="terms_method")
rho_ie = sps.spearmanr(ix["map"], ix["mean_q_e4"])
ST.save_table(ix.round(4), "block4x_intrinsic_vs_q")
print(ix.round(4).to_string(index=False))
print(f"\\nSpearman ρ(MAP_partial, Q̄_E4) = {rho_ie.statistic:.3f} "
      f"(p={rho_ie.pvalue:.2g}, n={len(ix)})")
keynums["kwe_intrinsic_vs_q"] = {
    "rho": round(float(rho_ie.statistic), 3),
    "p": round(float(rho_ie.pvalue), 3), "n": int(len(ix))}
""")

code("""
# Рис. B4X: внутренняя оценка (MAP по режимам) и связь с Q контура
fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2),
                         gridspec_kw={"width_ratios": [1.35, 1]})
fig.subplots_adjust(wspace=0.3)

order_m = (kwe_new[kwe_new["match_mode"] == "partial"]
           .sort_values("map")["method"].tolist())
for mode in ("exact", "lemma", "partial"):
    sub = kwe_new[kwe_new["match_mode"] == mode].set_index("method")
    vals = [sub.loc[m, "map"] if m in sub.index else np.nan for m in order_m]
    axes[0].plot(vals, np.arange(len(order_m)), ST.MATCH_MARKERS[mode],
                 color=ST.MATCH_COLORS[mode], ms=6.5, label=mode)
axes[0].set_yticks(np.arange(len(order_m)))
axes[0].set_yticklabels(["KWE (dep-trees)" if m == "KWE" else m
                         for m in order_m])
for lbl in axes[0].get_yticklabels():
    if "KWE" in lbl.get_text():
        lbl.set_fontweight("bold")
axes[0].set_xlabel("MAP против авторских КС (корпус 17k, N=16 866)")
axes[0].set_title("Внутренняя оценка методов извлечения")
axes[0].legend(title="сопоставление", fontsize=8.5, loc="lower right")
axes[0].grid(axis="x")
axes[0].grid(axis="y", visible=False)

axes[1].scatter(ix["map"], ix["mean_q_e4"], s=46, color=ST.SLOTS[0], zorder=3)
for _, r in ix.iterrows():
    name = "KWE" if r["terms_method"] == "dep_tree" else r["terms_method"]
    axes[1].annotate(name, (r["map"], r["mean_q_e4"]),
                     textcoords="offset points", xytext=(5, 4), fontsize=8.5,
                     color=ST.INK_2)
axes[1].set_xlabel("MAP (partial, внутренняя оценка)")
axes[1].set_ylabel("Средняя Q в E4 (блок 4)")
axes[1].set_title(f"Внутреннее качество ≠ Q контура\\n"
                  f"(Spearman ρ={rho_ie.statistic:.2f}, p={rho_ie.pvalue:.2f})")
ST.savefig(fig, "block4x_kwe_intrinsic")
plt.show()
""")

md("""
**Что показывают данные (блок 4 — дополнение).**
По **внутренним метрикам извлечения** (полный корпус 17k, N=16 866, против
авторских КС) предложенный KWE — лучший при лемматизированном (MAP 0.118
против 0.065 у ближайшего конкурента, ×1.8) и частичном сопоставлении
(0.277 против 0.263 у TextRank); при точном совпадении поверхностных форм
лидирует rutermextract (0.047 против 0.033) — он нормализует термины к
канонической форме, характерной для авторских КС. Новая оценка
**воспроизводит** апрельскую (5000 док): Spearman ρ=0.976 по MAP.
При этом корреляция внутреннего качества терминов с Q контура (блок 4)
**отсутствует** (ρ=0.26, p=0.62, n=6): контур обратной связи нивелирует
различия источников — согласуется с отрицательным ablation. Итог для
главы: KWE обосновывается терминологическим качеством (внутренние метрики,
где он устойчиво лидирует), а не приростом Q итерационного контура;
KWE-термины при этом «не мешают» контуру (E4·dep-trees ≈ лучшим).
""")

code("""
# Ключевые числа Фазы A → JSON (источник для results/findings.md)
out = ST.TABLES_DIR / "_phase_a_key_numbers.json"
out.write_text(json.dumps(keynums, ensure_ascii=False, indent=2, default=str),
               encoding="utf-8")
print("Сохранено:", out)
print("Рисунки:", sorted(p.name for p in ST.FIGURES_DIR.glob("*.png")))
print("Таблицы:", sorted(p.name for p in ST.TABLES_DIR.glob("*.csv")))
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
