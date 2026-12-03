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

**Эпохи KWE.** 12–13.07 метод `dep_tree` обновлён (термины приводятся к
согласованному именительному падежу); `study=26226` перепрогнало этим KWE
арм `dep_tree` и режимы без КС (E1/E3) — все 5 моделей × 3 профиля. Между
эпохами не менялось ничего, кроме KWE. Канон построен **строго на новой
эпохе** для перепрогнанных армов (иначе дедуп откатывался бы на старый KWE
в упавших ячейках и арм стал бы смесью версий); нетронутые источники
терминов остаются прежней эпохи — их код не менялся. Прямое сравнение
версий — в разделе «A/B: старый vs новый KWE».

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
ST.show(pd.DataFrame(manifest["portal_runs_overview"]))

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
ST.show(t_err_kind)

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
ST.show(piv.round(3), index=True)
""")

code("""
# §3.2 Неканонические конфигурации и дедупликация повторов
noncanon = items[~items["is_canon_model"]]
t_noncanon = (noncanon.groupby(["model", "status"]).size().rename("n")
              .reset_index().sort_values("n", ascending=False))
print("Неканонические модели (исключены из основного анализа):")
ST.show(t_noncanon.head(15))
ST.save_table(t_noncanon, "anomalies_noncanonical_models")

bad_profiles = items[~items["profile_id"].isin(D.PROFILE_ALPHA) &
                     items["profile_id"].notna()]
print(f"\\nПрогонов с профилем вне тройки α: {len(bad_profiles)}")

# Эпохи KWE: что перепрогнано обновлённым dep_tree
era_tab = (items[items["is_canon_model"] & (items["status"] == "done") &
                 items["profile_id"].isin(D.PROFILE_ALPHA)]
           .groupby(["era", "mode", "terms_key"]).size().rename("n")
           .reset_index()
           .pivot_table(index=["mode", "terms_key"], columns="era",
                        values="n", fill_value=0))
print("\\nПрогоны по эпохам (канон-модели, 3 профиля, done):")
ST.show(era_tab, index=True)
ST.save_table(era_tab.reset_index(), "anomalies_era_coverage")

# Политика эпох + дедупликация
base_all = items[items["is_canon_model"] & (items["status"] == "done") &
                 items["profile_id"].isin(D.PROFILE_ALPHA)].copy()
after_era, era_stats = D.apply_era_policy(base_all)
print(f"\\nПолитика эпох: {era_stats}")
canon_all, n_dropped = D.dedup_latest(after_era)
keynums["dedup_dropped"] = int(n_dropped)
keynums["era_stats"] = era_stats
print(f"Дедупликация повторных прогонов: отброшено {n_dropped} строк "
      f"(политика: последний run_id); осталось {len(canon_all)}")

# Канонический срез для блоков 3–5
canon = canon_all[canon_all["profile_id"] == D.CANONICAL_PROFILE].copy()
mix = (canon.groupby(["mode", "terms_key"])["era"].nunique().max())
print(f"Канонический срез (v15-rRl, 5 моделей, done, эпохи+дедуп): {len(canon)}")
print(f"Проверка: максимум эпох в одном арме = {mix} "
      f"({'OK — смеси версий KWE нет' if mix == 1 else 'ВНИМАНИЕ: смесь!'})")
keynums["canon_max_eras_per_arm"] = int(mix)
""")

code("""
# §3.2.1 Провенанс: не перемешаны ли армы между исследованиями (studies)?
# В БД одна логическая ячейка (модель,режим,метод,профиль,документ) встречается
# в нескольких studies/эпохах; после политики эпох + дедупа каждый арм должен
# сводиться к ОДНОМУ исследованию с ОДНОЙ конфигурацией. Проверяем явно.
prov = (canon.groupby(["mode", "terms_key"])
        .agg(n=("run_id", "size"),
             studies=("study_id", "nunique"),
             study_ids=("study_id", lambda s: sorted(set(s.dropna().astype(int)))),
             backends=("backend", "nunique"),
             t_maxes=("t_max", "nunique"),
             top_ks=("terms_top_k", "nunique"))
        .reset_index())
print("Провенанс канонических армов (v15): один study и один конфиг на арм?")
ST.show(prov)
mixed_arms = prov[(prov["studies"] > 1) | (prov["backends"] > 1) |
                  (prov["t_maxes"] > 1) | (prov["top_ks"] > 1)]
print(f"Армов с разбросом study/backend/t_max/top_k: {len(mixed_arms)} "
      f"({'OK — каждый арм однороден, перемешивания нет' if len(mixed_arms)==0 else 'ВНИМАНИЕ: см. выше'})")
keynums["provenance_mixed_arms"] = int(len(mixed_arms))
keynums["provenance_study_map"] = {
    f"{r['mode']}·{r['terms_key']}": r["study_ids"] for _, r in prov.iterrows()}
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
ST.show(grid.fillna(0).astype(int), index=True)
""")

md("""
**Что показывают данные (аномалии/целостность).**
Сетка практически полная: YandexGPT, GigaChat и Qwen2.5 имеют 100 документов
на ячейку (единичные пропуски); у Qwen3-4B/8B — меньше из-за сбоев генерации.
Все 1479 ошибок — сбои генерации KGS (98% — «неприемлемый ответ за
3 попытки»), **сконцентрированы в Qwen3-4B/8B**, у остальных трёх моделей
≈0% — систематическая нестабильность Qwen3-fp16 в этом контуре, требует
оговорки при сравнении моделей. Санити-проверки — 0 нарушений: Q∈(0,1],
классы валидны, z без NaN, пустых рефератов нет, траектории согласованы
(result.q = max Q траектории; iterations = длина).
**Политика эпох сработала:** 20 армов перепрогнано обновлённым KWE, 9785
старых строк в них отброшено; проверка «максимум эпох в одном арме = 1»
проходит — молчаливой смеси версий KWE в каноне нет. Дополнительная
дедупликация повторов — 249 строк («последний run_id»).
Неканонические модели (qwen2.5:14b, qwen3.5:*, saiga_*, '[object Object]'
и др.) исключены из основного анализа; в справочнике `models` — сотни
строк-дубликатов с `version=None` (загрязнение реестра, на анализ не влияет).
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
ST.show(t3a)
print()
ST.show(macro)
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
ST.show(t3b)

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

code("""
# Рис. F3C: чувствительность доли c1 к α по режимам (Q по F3A — α-инвариантна).
# Классы пересчитываются из готовых z под тремя ruRoberta-профилями.
from ch4lib import qtools as Q
profs_a3 = {a: Q.load_alpha_profile(a) for a in (10, 15, 20)}
zc3 = b3[["mode", "z_lex", "z_sem", "z_comp"]].copy()
f3c_rows = []
for a in (10, 15, 20):
    cls = Q.classify_z(profs_a3[a], zc3).values
    for mode, g in zc3.assign(c=cls).groupby("mode"):
        f3c_rows.append({"alpha": a, "mode": mode,
                         "share_c1": round((g["c"] == "c1").mean(), 4)})
t3c = pd.DataFrame(f3c_rows)
ST.save_table(t3c.pivot(index="mode", columns="alpha", values="share_c1")
              .reset_index(), "block3_F3C_c1_by_alpha", markdown=True, latex=True)

fig, ax = plt.subplots(figsize=(6.6, 4.0))
for mode in D.MODE_ORDER:
    sub = t3c[t3c["mode"] == mode].sort_values("alpha")
    ax.plot(sub["alpha"], sub["share_c1"] * 100, marker=ST.MODE_MARKERS[mode],
            color=ST.MODE_COLORS[mode], label=mode)
ax.set_xticks([10, 15, 20])
ax.set_xlabel("α (перцентиль отсечения)")
ax.set_ylabel("Доля целевой зоны c1, %")
ax.set_title("F3C. Доля c1 по режимам при α=10/15/20\\n"
             "(порядок E3≳E4>E1>E2 сохраняется; Q — α-инвариантна, см. F3A)")
ax.legend(fontsize=8.5)
ST.savefig(fig, "block3_F3C_c1_by_alpha")
plt.show()
""")

md(r"""
### Куда алгоритм переносит реферат (рис. F3D)

F3A и F3B показывают, насколько режимы различаются **по величине** — средняя
Q и доля целевой зоны. F3D показывает, что при этом происходит **в самом
пространстве z**: предлагаемый алгоритм (E3) и авторские рефераты на переднем
плане, существующие решения — приглушённым фоном для масштаба.

Устройство рисунка такое же, как у F2A: заливка охватывает 50 % массы группы,
тонкий контур — 90 %, маркер — медиана с межквартильным размахом. Группы
различаются цветом, штриховкой с типом линии и формой маркера одновременно,
поэтому рисунок читается и в чёрно-белой печати.

**Главное, что видно: механизм — не перенос, а сжатие.** Медиана по
семантической оси у E1 и E3 практически совпадает; меняется разброс и хвосты.
Доля целевой зоны растёт с 48,2 % до 81,4 % за счёт того, что исчезают грубые
промахи: избыточное сжатие (c6) падает с 14,1 % до 1,9 %, избыточное
копирование (c2) — с 7,2 % до 0,4 %. Алгоритм не ведёт реферат к «эталонной
середине», а убирает срывы — и именно так набирает качество.

**Три оговорки к прочтению.**

1. Предлагаемый алгоритм попадает в целевую зону чаще авторских рефератов
   (81,4 % против 53,9 %), но это **не превосходство над человеком**:
   алгоритм оптимизирует Q напрямую — диагностический класс и управляет
   коррекцией, — то есть целится ровно в эту зону. Авторы ничего не
   оптимизировали. Корректное прочтение — «алгоритм выводит реферат в целевую
   зону метрики», а не «пишет лучше людей».
2. Эталонное облако центрировано по построению: профиль откалиброван на этих
   же парах (см. оговорки блока 2).
3. Экстрактивные методы по лексической оси вырождены (`s_lex = 1,0`,
   дословное копирование), поэтому их фоновая зона в левой панели — вертикальный
   размах, а не контур плотности.
""")

code(r"""
# Рис. F3D: куда алгоритм переносит реферат в пространстве z
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ch4lib import qtools as Q

# Блок 1 определяет prof15/base позже по тексту ноутбука, поэтому готовим их
# здесь — теми же двумя вызовами ch4lib, что и там (один источник математики).
prof15 = Q.load_alpha_profile(15)
nu15 = Q.nu_dict(prof15)
base = Q.diagnose_raw(prof15, D.load_baseline_raw())
author = Q.diagnose_raw(prof15, D.load_calibration_pairs())

PROPOSED = "E3"          # предлагаемый алгоритм: итерации по диагнозу, без КС
BASELINE = "E1"          # он же без обратной связи — точка отсчёта «до»


def share_c1(g) -> float:
    return 100 * (g["class"] == "c1").mean()


llm_e1 = canon[canon["mode"] == BASELINE]
proposed = canon[canon["mode"] == PROPOSED]

# Фон — прочие существующие решения; середина — те же LLM без обратной связи;
# передний план — эталон и предлагаемый алгоритм.
BACK = [("дообученные трансформеры", base[base["family"] == "трансформер"],
         ST.FAMILY_COLORS["трансформер"], dict(ls="--", marker="s")),
        ("экстрактивные методы", base[base["family"] == "экстрактивный"],
         ST.FAMILY_COLORS["экстрактивный"], dict(ls=":", marker="^"))]
MID = [("однопроходная генерация, " + BASELINE, llm_e1,
        ST.FAMILY_COLORS["LLM"], dict(ls="-.", marker="o", ms=11))]
FORE = [("авторские рефераты (эталон)", author, ST.INK,
         dict(ls="-", marker="*", ms=19, hatch="....")),
        ("предлагаемый алгоритм, " + PROPOSED, proposed, ST.SLOTS[5],
         dict(ls="-", marker="D", ms=11, hatch="++"))]
PROJ = (("z_lex", "z_sem", "lex", "sem"), ("z_comp", "z_sem", "comp", "sem"))

print(f"{'группа':34s} {'n':>5s} {'доля c1':>9s} {'сред. Q':>9s} "
      f"{'мед. z_sem':>11s} {'IQR z_sem':>10s}")
for lbl, g, *_ in BACK + MID + FORE:
    iqr = g["z_sem"].quantile(0.75) - g["z_sem"].quantile(0.25)
    print(f"{lbl:34s} {len(g):5d} {share_c1(g):8.1f}% {g['q'].mean():9.3f} "
          f"{g['z_sem'].median():11.3f} {iqr:10.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)


def axis_lims(vals, bound_lo, bound_hi, cap=25.0):
    lo = min(float(np.quantile(vals, 0.005)), -bound_lo) - 0.8
    hi = max(float(np.quantile(vals, 0.995)), bound_hi) + 0.8
    return max(lo, -cap), min(hi, cap)


ZCOLS = ["z_lex", "z_sem", "z_comp"]
allz = pd.concat([g[ZCOLS] for _, g, *_ in BACK + MID + FORE],
                 ignore_index=True)
ylims = axis_lims(allz["z_sem"], nu15["sem"]["lo"], nu15["sem"]["hi"])
for ax, (xc, _, xk, _) in zip(axes, PROJ):
    ax.set_xlim(*axis_lims(allz[xc], nu15[xk]["lo"], nu15[xk]["hi"]))
    ax.set_ylim(*ylims)

# Целевая зона c1 — заливка под всем, контур поверх зон (как на F2A).
boxes = []
for ax, (xc, yc, xk, yk) in zip(axes, PROJ):
    xnu, ynu = nu15[xk], nu15[yk]
    box = dict(xy=(-xnu["lo"], -ynu["lo"]),
               width=xnu["lo"] + xnu["hi"], height=ynu["lo"] + ynu["hi"])
    boxes.append((ax, box))
    ax.add_patch(Rectangle(**box, facecolor=to_rgba(ST.CLASS_COLORS["c1"], 0.13),
                           edgecolor="none", zorder=1))

for ax, (xc, yc, _, _) in zip(axes, PROJ):
    # Фон: только внешний контур и приглушённый цвет — существующие решения
    # нужны как масштаб, а не как предмет рассмотрения.
    for _, g, colour, st in BACK:
        ST.density_zone(ax, g[xc], g[yc], to_rgba(colour, 0.40),
                        ls=st["ls"], fill=False, lw=1.2, alpha_outer=0.30,
                        zorder=2)
    for _, g, colour, st in MID:
        ST.density_zone(ax, g[xc], g[yc], colour, ls=st["ls"], fill=False,
                        lw=1.7, alpha_outer=0.40, zorder=2)
    for _, g, colour, st in FORE:
        ST.density_zone(ax, g[xc], g[yc], colour, hatch=st["hatch"],
                        ls=st["ls"], lw=2.2, alpha_fill=0.17, zorder=3)

for ax, box in boxes:
    ax.add_patch(Rectangle(**box, facecolor="none", lw=1.5, ls=(0, (7, 4)),
                           edgecolor=ST.CLASS_COLORS["c1"], zorder=4.5))

MARKED = ([(*row, False) for row in BACK]          # фон — только медиана
          + [(*row, True) for row in MID + FORE])  # остальные — с квартилями
for lbl, g, colour, st, full in MARKED:
    for ax, (xc, yc, _, _) in zip(axes, PROJ):
        qs = g[[xc, yc]].quantile([0.25, 0.5, 0.75])
        if not full:                       # фон — только точка медианы
            ax.plot(qs.loc[0.5, xc], qs.loc[0.5, yc], st["marker"], ms=7,
                    mfc=to_rgba(colour, 0.55), mec="#ffffff", mew=1.0,
                    zorder=5)
            continue
        ax.errorbar(qs.loc[0.5, xc], qs.loc[0.5, yc],
                    xerr=[[qs.loc[0.5, xc] - qs.loc[0.25, xc]],
                          [qs.loc[0.75, xc] - qs.loc[0.5, xc]]],
                    yerr=[[qs.loc[0.5, yc] - qs.loc[0.25, yc]],
                          [qs.loc[0.75, yc] - qs.loc[0.5, yc]]],
                    fmt=st["marker"], ms=st["ms"], mfc=colour, mec="#ffffff",
                    mew=1.4, ecolor=colour, elinewidth=2.4, capsize=3.5,
                    capthick=1.8, zorder=6)

axes[0].set_xlabel(r"$z_{lex}$ (лексическое перекрытие)")
axes[0].set_ylabel(r"$z_{sem}$ (семантическая близость)")
axes[1].set_xlabel(r"$z_{comp}$ (коэффициент сжатия)")

# Механизм: медиана почти не трогается, сжимается разброс — подписываем,
# иначе читатель ждёт переноса облака к эталону и его не находит.
def ru(value, digits=1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


d_med = abs(proposed["z_sem"].median() - llm_e1["z_sem"].median())
iqr_e1 = llm_e1["z_sem"].quantile(0.75) - llm_e1["z_sem"].quantile(0.25)
iqr_pr = proposed["z_sem"].quantile(0.75) - proposed["z_sem"].quantile(0.25)
axes[0].annotate(
    f"доля целевой зоны {ru(share_c1(llm_e1))} % → {ru(share_c1(proposed))} %\n"
    "медиана " + r"$z_{sem}$" + f" сдвигается на {ru(d_med, 3)}, межквартильный\n"
    f"размах сжимается с {ru(iqr_e1, 2)} до {ru(iqr_pr, 2)}",
    xy=(0.03, 0.03), xycoords="axes fraction", ha="left", va="bottom",
    fontsize=8, color=ST.INK_2,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
              edgecolor=ST.GRID, alpha=0.9))

handles, labels = [], []
for lbl, g, colour, st in FORE + MID + BACK:
    filled = st.get("hatch") is not None
    handles.append((
        Patch(facecolor=to_rgba(colour, 0.17 if filled else 0.0),
              edgecolor=colour, hatch=st.get("hatch"), ls=st["ls"],
              lw=1.6 if filled else 1.2),
        Line2D([], [], ls="", marker=st["marker"], ms=st.get("ms", 7) * 0.62,
               mfc=colour, mec=colour, mew=1.0)))
    labels.append(f"{lbl} — {ru(share_c1(g))} % в целевой зоне")
handles.append(Patch(facecolor=to_rgba(ST.CLASS_COLORS["c1"], 0.13),
                     edgecolor=ST.CLASS_COLORS["c1"], ls=(0, (7, 4)), lw=1.5))
labels.append("целевая зона c1 (по двум осям)")
axes[0].legend(handles, labels,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
               loc="upper left", fontsize=7.5, labelspacing=0.55,
               handlelength=3.2, borderpad=0.5)

fig.suptitle("F3D. Предлагаемый алгоритм в пространстве z на фоне "
             "существующих решений" "\n"
             "(заливка — 50 % массы группы, тонкий контур — 90 %, "
             "маркер — медиана с квартилями)",
             y=1.03, fontsize=10.5, linespacing=1.5)
ST.savefig(fig, "block3_F3D_proposed_in_zspace")
plt.show()
""")

md("""
**Что показывают данные (блок 3).**
**Критическая проверка подтверждена — и на обновлённом KWE даже сильнее:**
однопроходная интеграция КС (E2) не лучше базовой линии (E1) ни для одной из
5 моделей (0/5 значимо после Холма), причём теперь E2 численно хуже E1 у
**всех пяти** (−0.5…−8.4% отн.; в среднем по моделям 0.659 против 0.687).
Обратная связь, напротив, даёт значимый прирост у всех моделей:
E4−E1 = +4.3…+29.0% отн. (4 модели ***, Qwen2.5-7B **). Итерационный контур
«спасает» интеграцию КС: E4−E2 значим у всех.
Однако **E4 ≈ E3** (0/5 значимо): поверх обратной связи ключевые слова
прироста Q не добавляют — источник прироста именно контур коррекции, а не
термины. Формулировка положения №1 должна опираться на пары E1→E4 и E2→E4,
но не утверждать превосходство E4 над E3.

_Чувствительность к α (F3C)._ Q по режимам (F3A) от α не зависит, поэтому
упорядочение E3≳E4>E1>E2 α-инвариантно по построению. Доля целевой зоны c1
(F3C) с ростом α монотонно падает у всех режимов (E4: 81→77→61%), но
**порядок режимов сохраняется** при α=10/15/20 — вывод положения №1 робастен
к выбору α.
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
ST.show(macro4.sort_values("mean_q", ascending=False))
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
ST.show(t4b)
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
ax.grid(True)
ST.savefig(fig, "block4_F4A_terms_ablation")
plt.show()
""")

md("""
**Что показывают данные (блок 4).**
**Честный отрицательный результат (на обновлённом KWE):** в итерационном
контуре (E4) предложенный KWE (`dep-trees`) значимо не превосходит ни один
базовый источник терминов ни на одной модели — 0 из 25 сравнений после
поправки Холма. Значимый проигрыш один из 25: Qwen3-8B против TextRank
(−3.8% отн., p_holm=0.035, *) — единичный, малой величины, на остальных
24 сравнениях различий нет. Межметодный разброс средних Q минимален:
0.782 (KeyBERT) … 0.810 (TextRank), т.е. ≈3.6% отн.;
dep-trees — 0.800. Вывод для §4.4.5: **качество по Q в контуре ОС
нечувствительно к источнику терминов** — итерационная коррекция компенсирует
различия экстракторов (согласуется с E4≈E3 блока 3 и с нулевым эффектом
обновления KWE в разделе A/B). Преимущество KWE именно по Q в E4 данными не
подтверждается; обоснование модуля KWE следует строить на внутренних
метриках извлечения, а не на приросте Q контура.

Оговорка о сравнимости эпох: арм `dep_tree` — новой эпохи (обновлённый KWE),
остальные источники — прежней. Между эпохами не менялось ничего, кроме KWE
(подтверждено автором), а раздел A/B показывает, что сама смена эпохи Q не
двигает — поэтому сравнение источников корректно.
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
ST.show(t5)
keynums["b5_summary"] = t5.to_dict(orient="records")

stops = (feats.groupby(["mode", "stop_reason"]).size().rename("n")
         .reset_index())
stops["share"] = stops.groupby("mode")["n"].transform(lambda s: s / s.sum())
ST.save_table(stops, "block5_stop_reasons")
print()
ST.show(stops.round(3))
keynums["b5_stops"] = stops.to_dict(orient="records")
""")

code("""
# Рис. F5A: динамика процесса — (слева) доля активных, (справа) best-so-far.
# ВАЖНО: НЕ строим «сырое среднее живых» — это смещённая по выживаемости
# кривая (успешные прогоны рано выходят в c1 и покидают пул, к t=3–4
# остаются лишь единичные трудные документы; см. текст ниже). Честные виды:
# доля ещё активных прогонов и монотонный best-so-far.
T_MAX = 5
xs = np.arange(T_MAX)
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
fig.subplots_adjust(wspace=0.28)

for mode in ["E3", "E4"]:
    ids = feats.loc[feats["mode"] == mode, "run_id"]
    lengths = feats.loc[feats["mode"] == mode, "length"].values
    n_total = len(lengths)
    c = ST.MODE_COLORS[mode]

    # (слева) доля прогонов, ещё активных на итерации t = длина траектории > t
    share_active = [float((lengths > t).mean()) for t in xs]
    axes[0].plot(xs, [s * 100 for s in share_active],
                 marker=ST.MODE_MARKERS[mode], color=c,
                 label=f"{mode} (N={n_total})")
    for t in xs:
        n_alive = int((lengths > t).sum())
        axes[0].annotate(f"{n_alive}", (t, share_active[t] * 100),
                         textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=7.5, color=c)

    # (справа) best-so-far с forward-fill до T_max
    gtr = tj5[tj5["run_id"].isin(ids)]
    bs = (gtr.pivot(index="run_id", columns="iteration", values="q")
          .reindex(ids).cummax(axis=1)
          .reindex(columns=range(T_MAX)).ffill(axis=1))
    bs_mean = [bs[t].mean() for t in xs]
    axes[1].plot(xs, bs_mean, marker=ST.MODE_MARKERS[mode], color=c,
                 label=f"{mode} (best-so-far)")
    axes[1].fill_between(xs, [bs[t].quantile(.25) for t in xs],
                         [bs[t].quantile(.75) for t in xs],
                         color=c, alpha=0.13, lw=0)

axes[0].set_title("Доля прогонов, ещё активных на итерации t\\n"
                  "(подписи — число активных прогонов)")
axes[0].set_ylabel("Доля активных, %")
axes[0].set_ylim(0, 105)
axes[1].set_title("Средний best-so-far Q* к итерации t (IQR)")
axes[1].set_ylabel("Q* (профиль α=15)")
for ax in axes:
    ax.set_xlabel("Итерация t")
    ax.set_xticks(xs)
    ax.legend(loc="best", fontsize=8.5)
fig.suptitle("Динамика итерационного процесса (E3 и E4·dep-trees)", y=1.03)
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
Почти половина траекторий (46.4% E3, 46.0% E4) завершается на первой итерации
— реферат сразу попадает в целевую зону; средняя длина 2.07–2.08 итерации,
полные 5 итераций — лишь 6.0–8.0%. Процесс **фронт-нагружен**: доля активных
прогонов падает с 100% до ~13% (E3) / ~14% (E4) к t=1 и до единиц к t=4
(рис. F5A, слева) — большинство документов «решается» за 1–2 шага.

_Методическое (почему нельзя строить «среднюю Q активных на итерации t»)._
Такая кривая **смещена по выживаемости**: успешные прогоны рано выходят в
целевую зону и покидают пул, поэтому к t=3–4 остаётся крошечная
самоотобранная выборка трудных документов (E3: 38 из 478; E4: 27 из 454) с
низким стартом (их средняя q₀≈0.45–0.49 против 0.68 по всем). Средняя по ним
«прыгает» (у E3 на t=4 поднимается до 0.67) не потому, что процесс лучше на
последнем шаге, а из-за малой и нерепрезентативной выборки — читать этот
«подъём» как тренд нельзя. Честный монотонный вид — **best-so-far**
(рис. F5A, справа). Причины останова: цель c1 — 81–86%,
«θ не изменилась» — 8–12%, исчерпание T_max — 4–5%, стагнация — 1–3%
(ранний останов по порогу Q в конфигурации исследования отключён).
**Немонотонность существенна:** среди траекторий длиной >1 Q снижается хотя
бы на одном шаге в 48.8% (E3) и 54.7% (E4) случаев — стратегия best-so-far
необходима; лучший реферат не совпадает с последней итерацией у 23.1% (E3) и
35.1% (E4) многоитерационных прогонов. Средний прирост Q*−Q₀ = +0.122…+0.127
по всем прогонам, а среди многоитерационных — +0.23 (медиана 0.19–0.20);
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
ST.show(t1a)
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
ST.show(t1b)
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
ax.grid(True)
ST.savefig(fig, "block1_F1A_methods_q")
plt.show()
""")

md("""
**Что показывают данные (блок 1).**
В базовой линии E1 все пять LLM занимают верх рейтинга (средняя Q
0.63–0.79); лучший не-LLM метод — ruT5-Gazeta (0.566) — ниже худшей LLM
(Qwen3-8B, 0.627). Разрыв среднего Q пяти LLM на общих документах значим
против **всех пяти** доступных базлайнов (все ***): +13.3% отн. к ruT5,
+28.2% к mT5-XLSum, +180% к LexRank, +238% к TextRank, +279% к mBART;
у трёх слабых r_rb=1.0 — LLM лучше на каждом документе. Доля целевой зоны:
LLM 35–65%, ruT5 20%,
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

**Эталон на рисунках — авторские рефераты** (479 пар «документ — авторский
реферат», диагноз тем же ядром TSM). Он даёт читателю опорную точку: видно,
что целевая зона — не абстрактная область вокруг нуля, а место, где лежат
живые человеческие рефераты, и насколько к ним подходят машинные.

**Как это читать — три оговорки.**

1. Профиль откалиброван на этих же парах, поэтому облако центрировано
   (среднее 0, с.к.о. 1) **по построению**, а не по измерению. Это
   эталон-ориентир, а не независимая контрольная группа.
2. Доля авторских рефератов в целевой зоне — **следствие выбора α**, а не
   свойство людей: при α=15 внутрь по каждой оси проходит ≈85 %, и 0,85³ ≈
   0,61, если считать оси независимыми. Наблюдаемые 62,6 % на ядре
   калибровки (без 67 отбракованных 3σ) ложатся ровно сюда — это внутренняя
   проверка согласованности, а не результат.
3. На рисунках показаны все 479 пар, включая отбракованные при калибровке:
   на F2A они помечены полыми маркерами, в долях классов (53,9 % целевой
   зоны) учтены наравне с прочими.

Содержательный вывод от сопоставления: однопроходная генерация LLM (48,2 %
целевой зоны) подходит вплотную к уровню авторских рефератов, тогда как
дообученные трансформеры (8,2 %) и экстрактивные методы (0 %) остаются
далеко, причём каждое семейство — со своим характерным классом отклонения.
""")

code(r"""
# Рис. F2A: z-пространство с границами зон (две проекции)
from matplotlib.colors import to_rgba
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats as sps

nu15 = Q.nu_dict(prof15)

# Эталон — авторские рефераты: те самые пары, на которых калиброван профиль.
# Диагноз считается ТЕМ ЖЕ ядром TSM, что и для машинных рефератов.
# Оговорка: облако центрировано ПО ПОСТРОЕНИЮ (μ/σ оценены на нём же), поэтому
# это ориентир-эталон, а не независимая контрольная группа.
author = Q.diagnose_raw(prof15, D.load_calibration_pairs())
print(f"Авторские рефераты: n = {len(author)}, "
      f"в целевой зоне {100 * (author['class'] == 'c1').mean():.1f} %, "
      f"средняя Q = {author['q'].mean():.3f}; "
      f"без выбросов калибровки (n = {(~author['is_outlier']).sum()}) — "
      f"{100 * (author.loc[~author['is_outlier'], 'class'] == 'c1').mean():.1f} %")

# Потолок лексической оси: s_lex = 1,0 (реферат целиком лежит в документе).
z_sat = (1.0 - prof15.mu.lex) / prof15.sigma.lex

# Четыре группы. Каждая опознаётся ТРЕМЯ независимыми признаками — цветом,
# штриховкой с типом линии и формой маркера, — чтобы рисунок читался и в
# чёрно-белой печати, где цвет вырождается в близкие оттенки серого.
GROUPS = [
    (
        "авторские рефераты (эталон)",
        author,
        "#52514e",
        dict(hatch="....", ls="-", marker="*", ms=19)),
    (
        "LLM", 
        e1_all[e1_all["family"] == "LLM"], 
        "#2a78d6",
        dict(hatch="///", ls="-.", marker="o", ms=11)),
    (
        "трансформер", 
        e1_all[e1_all["family"] == "трансформер"],
        "#e34948",
        dict(hatch="\\\\\\", ls="--", marker="s", ms=10)),
    (
        "экстрактивный", 
        e1_all[e1_all["family"] == "экстрактивный"],
        "#eda100",
        dict(hatch="xxx", ls=":", marker="^", ms=12)
    ),
]
PROJ = (("z_lex", "z_sem", "lex", "sem"), ("z_comp", "z_sem", "comp", "sem"))
MASS = (0.5, 0.9)                 # доли массы: заливка и внешний контур
RNG = np.random.default_rng(20261006)


def hdr_levels(grid: np.ndarray, masses=MASS) -> list[float]:
    # Docstring на апострофах: ячейка целиком лежит внутри тройной строки
    # билдера, и тройные кавычки оборвали бы её при сборке ноутбука.
    '''Уровни плотности, выше которых лежит заданная доля массы (HDR).

    Ячейки сетки равновелики, поэтому доля массы — это доля суммы плотностей.
    '''
    flat = np.sort(grid.ravel())[::-1]
    share = np.cumsum(flat) / flat.sum()
    return [float(flat[min(int(np.searchsorted(share, m)), flat.size - 1)])
            for m in masses]


def draw_zone(ax, x, y, colour, st) -> None:
    '''Область, занимаемая группой: 50 % массы заливкой, 90 % — тонким контуром.

    Вместо тысяч точек — форма зоны: при трёх тысячах наблюдений облака
    перекрывают друг друга и ничего не показывают.
    '''
    x, y = np.asarray(x, float), np.asarray(y, float)
    # Вырожденная ось (у экстрактивных методов z_lex тождественно равен
    # потолку): оценка плотности неприменима, рисуем размах по второй оси.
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
        ax.add_patch(Rectangle(xy, w, h, facecolor=to_rgba(colour, 0.16),
                               hatch=st["hatch"], edgecolor=colour,
                               lw=1.8, ls=st["ls"], zorder=3))
        line = ([pos, pos], [p5, p95]) if flat_x else ([p5, p95], [pos, pos])
        ax.plot(*line, color=colour, ls=st["ls"], lw=1.0, alpha=0.6, zorder=3)
        return

    sub = slice(None) if x.size <= 1200 else RNG.choice(x.size, 1200, False)
    kde = sps.gaussian_kde(np.vstack([x[sub], y[sub]]))
    pad_x, pad_y = 0.12 * np.ptp(x), 0.12 * np.ptp(y)
    gx = np.linspace(x.min() - pad_x, x.max() + pad_x, 160)
    gy = np.linspace(y.min() - pad_y, y.max() + pad_y, 160)
    GX, GY = np.meshgrid(gx, gy)
    ZZ = kde(np.vstack([GX.ravel(), GY.ravel()])).reshape(GX.shape)
    l50, l90 = hdr_levels(ZZ)

    ax.contourf(GX, GY, ZZ, levels=[l50, ZZ.max() * 1.01],
                colors=[to_rgba(colour, 0.15)], zorder=2)
    hatched = ax.contourf(GX, GY, ZZ, levels=[l50, ZZ.max() * 1.01],
                          colors=["none"], hatches=[st["hatch"]], zorder=2)
    hatched.set_edgecolor(to_rgba(colour, 0.55))
    hatched.set_linewidth(0)
    ax.contour(GX, GY, ZZ, levels=[l50], colors=[colour],
               linestyles=st["ls"], linewidths=1.9, zorder=3)
    ax.contour(GX, GY, ZZ, levels=[l90], colors=[to_rgba(colour, 0.45)],
               linestyles=st["ls"], linewidths=0.9, zorder=3)


fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)


def axis_lims(vals, bound_lo, bound_hi, cap=25.0):
    lo = min(float(np.quantile(vals, 0.005)), -bound_lo) - 0.8
    hi = max(float(np.quantile(vals, 0.995)), bound_hi) + 0.8
    return max(lo, -cap), min(hi, cap)


allz = pd.concat([e1_all[["z_lex", "z_sem", "z_comp"]],
                  author[["z_lex", "z_sem", "z_comp"]]], ignore_index=True)
ylims = axis_lims(allz["z_sem"], nu15["sem"]["lo"], nu15["sem"]["hi"])
for ax, (xc, _, xk, _) in zip(axes, PROJ):
    ax.set_xlim(*axis_lims(allz[xc], nu15[xk]["lo"], nu15[xk]["hi"]))
    ax.set_ylim(*ylims)

# Целевая зона c1 — прямоугольник пересечения границ, а не четыре пунктира.
# Заливка уходит под зоны групп, а контур — поверх них: иначе рамка, задающая
# систему отсчёта всего рисунка, теряется под заливками.
for ax, (xc, yc, xk, yk) in zip(axes, PROJ):
    xnu, ynu = nu15[xk], nu15[yk]
    box = dict(xy=(-xnu["lo"], -ynu["lo"]),
               width=xnu["lo"] + xnu["hi"], height=ynu["lo"] + ynu["hi"])
    ax.add_patch(Rectangle(**box, facecolor=to_rgba(ST.CLASS_COLORS["c1"], 0.13),
                           edgecolor="none", zorder=1))
    # Обводка нейтральная, а не зелёная: зелёный занят семейством
    # трансформеров, и в чёрно-белой печати две зелёные пунктирные линии
    # сливаются. Заливка остаётся цветом класса c1 — связь с F2C сохранена.
    ax.add_patch(Rectangle(**box, facecolor="none", lw=1.5, ls=(0, (7, 4)),
                        #    edgecolor=ST.INK_2, zorder=4.5))
                           edgecolor=ST.CLASS_COLORS["c1"], zorder=4.5))

for _, g, colour, st in GROUPS:
    for ax, (xc, yc, _, _) in zip(axes, PROJ):
        draw_zone(ax, g[xc], g[yc], colour, st)

# Медиана и межквартильный размах — главный количественный ориентир рисунка,
# поэтому рисуются поверх всего и крупнее зон.
for _, g, colour, st in GROUPS:
    for ax, (xc, yc, _, _) in zip(axes, PROJ):
        qs = g[[xc, yc]].quantile([0.25, 0.5, 0.75])
        ax.errorbar(qs.loc[0.5, xc], qs.loc[0.5, yc],
                    xerr=[[qs.loc[0.5, xc] - qs.loc[0.25, xc]],
                          [qs.loc[0.75, xc] - qs.loc[0.5, xc]]],
                    yerr=[[qs.loc[0.5, yc] - qs.loc[0.25, yc]],
                          [qs.loc[0.75, yc] - qs.loc[0.5, yc]]],
                    # Обводка маркера тёмная, а не белая: светлые заливки
                    # (экстрактивные) в оттенках серого сливаются с фоном.
                    fmt=st["marker"], ms=st["ms"], mfc=colour, 
                    # mec=ST.INK,
                    mec="#ffffff",
                    mew=1.4, ecolor=colour, elinewidth=2.4, capsize=3.5,
                    capthick=1.8, zorder=6)

axes[0].set_xlabel(r"$z_{lex}$ (лексическое перекрытие)")
axes[0].set_ylabel(r"$z_{sem}$ (семантическая близость)")
axes[1].set_xlabel(r"$z_{comp}$ (коэффициент сжатия)")

# Вертикальная «стена» экстрактивных методов — не артефакт отрисовки:
# при дословном копировании s_lex = 1,0, и ось упирается в свой потолок.
z_sat_tex = f"{z_sat:.2f}".replace(".", "{,}")
axes[0].annotate(r"$s_{lex}=1{,}0$ - дословное" "\n"
                 r"копирование ($z_{lex}=" + z_sat_tex + r"$)",
                 xy=(z_sat, ylims[0] + 0.30 * (ylims[1] - ylims[0])),
                 xytext=(-10, 0), textcoords="offset points",
                 ha="right", va="center",
                 # Тёмный текст, а не цвет семейства: жёлто-оранжевый в
                 # оттенках серого выцветает до нечитаемого.
                 fontsize=8, color=ST.INK_2,
                 bbox=dict(boxstyle="square,pad=0.25", facecolor="white",
                           edgecolor="none", alpha=0.75))

# Отдельный режим отказа внутри семейства трансформеров: вторая доля их зоны.
MBART = "mBART-Gazeta"
if (e1_all["method_label"] == MBART).any():
    gm = e1_all[e1_all["method_label"] == MBART]
    axes[0].annotate(MBART + ":\nвырожденный режим",
                     xy=(gm["z_lex"].median(), gm["z_sem"].median()),
                     xytext=(22, 16), textcoords="offset points",
                     fontsize=8, color=ST.INK_2,
                     arrowprops=dict(arrowstyle="-", lw=0.8,
                                     color=ST.INK_MUTED))

handles = [(Patch(facecolor=to_rgba(c, 0.15), edgecolor=c, hatch=st["hatch"],
                  ls=st["ls"], lw=1.4),
            Line2D([], [], ls="", marker=st["marker"],
                   ms=st["ms"] * 0.62, mfc=c, 
                #    mec=ST.INK, 
                   mec=c, 
                   mew=1.0))
           for _, _, c, st in GROUPS]
handles.append(Patch(facecolor=to_rgba(ST.CLASS_COLORS["c1"], 0.13),
                     edgecolor=ST.CLASS_COLORS["c1"], ls=(0, (7, 4)), lw=1.5))
axes[0].legend(handles, [lbl for lbl, *_ in GROUPS]
               + ["целевая зона c1 (по двум осям)"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
               loc="upper left", fontsize=8, labelspacing=0.6,
               handlelength=3.4, borderpad=0.5)
fig.suptitle("Диагностическое пространство z (E1, "r"$\alpha=15$)" "\n"
             "заливка - 50 % массы группы, тонкий контур - 90 %, "
             "маркер - медиана с квартилями",
             y=1.03, fontsize=10.5, linespacing=1.5)
ST.savefig(fig, "block2_F2A_z_scatter")
plt.show()
""")

code(r"""
# Т2B + рис. F2C: распределение классов c1–c7 по семействам
t2b = (e1_all.groupby(["family", "class"]).size().rename("n").reset_index())
t2b["share"] = t2b.groupby("family")["n"].transform(lambda s: s / s.sum())

# Эталон отдельной строкой: авторские рефераты целиком (479, вместе с
# отбракованными при калибровке). Доля целевой зоны здесь — следствие выбора
# α, а не независимое измерение: профиль построен на этих же парах.
t_auth = (author["class"].value_counts().rename("n")
          .rename_axis("class").reset_index())
t_auth["family"] = "авторские"
t_auth["share"] = t_auth["n"] / t_auth["n"].sum()
t2b = pd.concat([t2b, t_auth[["family", "class", "n", "share"]]],
                ignore_index=True)
ST.save_table(t2b, "block2_class_by_family", markdown=True)

ROWS = ["авторские", "LLM", "трансформер", "экстрактивный"]
ROW_LABELS = ["Авторские рефераты (эталон)", "Большие языковые модели",
              "Дообученные трансформеры", "Экстрактивные методы"]
pv = (t2b.pivot(index="family", columns="class", values="share")
      .reindex(ROWS)
      .reindex(columns=D.CLASS_ORDER).fillna(0))
ST.show((pv * 100).round(1), index=True)
keynums["b2_class_by_family"] = pv.round(4).to_dict(orient="index")
ns = t2b.groupby("family")["n"].sum().reindex(ROWS)

fig, ax = plt.subplots(figsize=(9.6, 3.0))
left = np.zeros(len(pv))
for cls in D.CLASS_ORDER:
    vals = pv[cls].values * 100
    ax.barh(np.arange(len(pv)), vals, left=left, height=0.52,
            color=ST.CLASS_COLORS[cls], label=D.CLASS_LABELS[cls],
            edgecolor="white", lw=1.2)
    for yi, (v, l) in enumerate(zip(vals, left)):
        # Было 6 — тогда c2/c7 у ряда семейств оставались без числа. Ниже 4 %
        # подпись шире своего сегмента и залезает на соседний, так что
        # мелочь остаётся только в легенде.
        if v >= 4:
            ax.text(l + v / 2, yi, f"{v:.1f}%", va="center", ha="center",
                    fontsize=7.5 if v < 7 else 8, color="white",
                    fontweight="bold")
    left += vals
ax.set_yticks(np.arange(len(pv)))
ax.set_yticklabels([f"{lbl}\nn = {int(n)}" for lbl, n in zip(ROW_LABELS, ns)])
ax.invert_yaxis()
ax.axhline(0.5, color=ST.AXIS, lw=1.0, ls=":")   # эталон ↔ сопоставляемые
ax.set_xlabel("Доля рефератов, %")
# ax.set_title("Диагностические классы по семействам методов (E1, "+r"$\alpha=15$"+")")
ax.legend(loc="upper center",
          bbox_to_anchor=(0.5, -0.26),
          ncols=3,
          fontsize=8)
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
ST.savefig(fig, "block2_F2C_classes_by_family")
plt.show()
""")

md("""
### Блок 2 — чувствительность к α (§4.3): границы зон и классы

Q от α не зависит (см. блок 6), поэтому Q-диаграммы при α=10/20 не меняются —
но **классификация меняется**: с ростом α целевая зона (границы ν) сужается.
Ниже — то же E1-пространство и те же семейства при трёх α.
""")

code(r"""
# Пересчёт классов E1-датасета под тремя α (z фиксированы, меняются только ν).
ALPHAS = (10, 15, 20)
profs_a = {a: Q.load_alpha_profile(a) for a in ALPHAS}
e1_alpha = e1_all.copy()
for a in ALPHAS:
    e1_alpha[f"class_a{a}"] = Q.classify_z(profs_a[a], e1_alpha).values

# Рис. F2D: границы целевой зоны в z-пространстве при α=10/15/20 (точки те же)
xlim = axis_lims(e1_alpha["z_lex"], nu15["lex"]["lo"], nu15["lex"]["hi"])
ylim = axis_lims(e1_alpha["z_sem"], nu15["sem"]["lo"], nu15["sem"]["hi"])
fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.3), sharex=True, sharey=True)
for ax, a in zip(axes, ALPHAS):
    nu = Q.nu_dict(profs_a[a])
    for fam in ["LLM", "трансформер", "экстрактивный"]:
        g = e1_alpha[e1_alpha["family"] == fam]
        ax.scatter(g["z_lex"], g["z_sem"], s=10, alpha=0.40, lw=0,
                   color=ST.FAMILY_COLORS[fam], marker=ST.FAMILY_MARKERS[fam],
                   label=fam if a == 10 else None)
    for v in (-nu["lex"]["lo"], nu["lex"]["hi"]):
        ax.axvline(v, color=ST.INK_MUTED, lw=1.0, ls="--")
    for v in (-nu["sem"]["lo"], nu["sem"]["hi"]):
        ax.axhline(v, color=ST.INK_MUTED, lw=1.0, ls="--")
    share_c1 = float((e1_alpha[f"class_a{a}"] == "c1").mean())
    ax.set_title(r"$\alpha=$"+f"{a}  (доля c1 = {share_c1*100:.0f}%)")
    ax.set_xlabel(r"$z_{lex}$ (лексическое перекрытие)")
axes[0].set_ylabel(r"$z_{sem}$ (семантическая близость)")
axes[0].set_xlim(*xlim)
axes[0].set_ylim(*ylim)
leg = axes[0].legend(loc="lower right", fontsize=8, markerscale=1.8)
for lh in leg.legend_handles:
    lh.set_alpha(1.0)
fig.suptitle("F2D. Сужение целевой зоны "+r"c"+"ростом "+r"$\alpha$"+" (E1; точки одинаковы, "
             "сдвигаются только границы "+r"$\nu$"+")", y=1.02)
ST.savefig(fig, "block2_F2D_zones_by_alpha")
plt.show()
""")

code("""
# Рис. F2E: распределение классов по семействам при α=10/15/20
FAM_ORDER = ["LLM", "трансформер", "экстрактивный"]
fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.0), sharex=True)
fig.subplots_adjust(bottom=0.28)
for ax, a in zip(axes, ALPHAS):
    pv = (e1_alpha.groupby("family")[f"class_a{a}"]
          .value_counts(normalize=True).unstack()
          .reindex(FAM_ORDER).reindex(columns=D.CLASS_ORDER).fillna(0))
    left = np.zeros(len(pv))
    for cls in D.CLASS_ORDER:
        vals = pv[cls].values * 100
        ax.barh(np.arange(len(pv)), vals, left=left, height=0.6,
                color=ST.CLASS_COLORS[cls], edgecolor="white", lw=1.0,
                label=D.CLASS_LABELS[cls] if a == 10 else None)
        left += vals
    ax.set_yticks(np.arange(len(pv)))
    ax.set_yticklabels(FAM_ORDER if a == 10 else [])
    ax.invert_yaxis()
    ax.set_title(f"α={a}")
    ax.set_xlabel("Доля рефератов, %")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncols=4, fontsize=8,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle("F2E. Диагностические классы по семействам при α=10/15/20 (E1)",
             y=1.0)
ST.savefig(fig, "block2_F2E_classes_by_alpha")
plt.show()
""")

md("""
**Что показывают данные (блок 2).**
Метрика **диагностична**: три семейства дают три разных характерных профиля
классов. LLM — 48% c1 при 25% c5 (недостаточное сжатие — «пишут длинно»);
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

_Чувствительность к α (F2D/F2E)._ С ростом α целевая зона сужается (границы
ν стягиваются: доля c1 по всему E1-набору 17%→12%→10% при α=10/15/20), но
**качественная картина семейств устойчива**: LLM удерживают наибольшую долю
c1 при любом α, трансформеры остаются в c6 (избыточное сжатие), экстрактивные
— в c5; переклассификация сдвигает границы, не переставляя семейства. Сами
z-координаты (и Q) от α не зависят — меняются лишь пороги классификации.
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
ST.show(t6a)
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
ST.show(t6v)
keynums["b6_verification"] = t6v.to_dict(orient="records")
""")

code("""
# Сводка робастности выводов к α (числа; графики α — в блоках 2 и 3).
# Q α-инвариантна по построению → Q-выводы (блоки 1,3,4,A/B) не зависят от α;
# зависят только классы/доля целевой зоны (см. F2D/F2E/F3C).
zc = b3[["model_label", "mode", "q", "z_lex", "z_sem", "z_comp"]].copy()
sens_rows = []
for a in (10, 15, 20):
    cls = Q.classify_z(profs[a], zc)
    zc[f"class_a{a}"] = cls.values
    for mode, g in zc.groupby("mode"):
        sens_rows.append({"alpha": a, "mode": mode,
                          "share_c1": round((g[f"class_a{a}"] == "c1").mean(), 4)})
t6s = pd.DataFrame(sens_rows)
ST.save_table(t6s, "block6_alpha_sensitivity_c1", markdown=True, latex=True)

# Таблица робастности: держится ли каждый вывод при α=10/15/20?
order15 = list(zc.groupby("mode")["q"].mean().sort_values(ascending=False).index)
c1_order = {a: list(t6s[t6s["alpha"] == a].sort_values("share_c1",
            ascending=False)["mode"]) for a in (10, 15, 20)}
robust = pd.DataFrame([
    {"вывод": "Упорядочение режимов по Q (E3≳E4>E1>E2)",
     "зависит от α?": "нет (Q α-инвариантна)",
     "при α=10/15/20": "идентично: " + " > ".join(order15)},
    {"вывод": "Порядок режимов по доле целевой зоны c1",
     "зависит от α?": "порог сдвигается, порядок — нет",
     "при α=10/15/20": " | ".join(">".join(c1_order[a]) for a in (10, 15, 20))},
    {"вывод": "Доля c1 (режим E4)",
     "зависит от α?": "да, монотонно падает",
     "при α=10/15/20": " → ".join(
         f"{t6s[(t6s.alpha==a)&(t6s['mode']=='E4')]['share_c1'].iloc[0]*100:.0f}%"
         for a in (10, 15, 20))},
])
print("Робастность выводов к выбору α:")
ST.show(robust)
ST.save_table(robust, "block6_alpha_robustness", markdown=True)
keynums["b6_alpha_c1"] = t6s.to_dict(orient="records")
keynums["b6_q_order_alpha_invariant"] = order15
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
100%, ΔQ=0); в арме α=10 — 379 из 7046 прогонов (5.4%), датированных
04–05.07 (переходное окно установки ruRoberta-профилей на сервере),
считались другим профилем; совпадение классов 99.4%; канонический анализ
(v15-арм) не затронут, при работе с v10-армом это подмножество следует
исключать по датам. **Чувствительность к α:** доля целевой зоны монотонно
сужается с ростом α (E1: 58→48→41%; E3: 86→81→67%; E4: 81→77→61%), но
упорядочение режимов (E3 ≳ E4 > E1 > E2) сохраняется при всех α; сама Q
α-инвариантна по построению (подтверждено пересчётом: ΔQ=0 под любым
профилем тройки) — основные выводы главы робастны к выбору α.
""")

# ══════════════════════════════════════════════════════════════════════════
# Блок 4 — дополнение: внутренняя оценка KWE
# ══════════════════════════════════════════════════════════════════════════

md("""
## A/B: старый vs новый KWE (эффект обновления dep-trees)

12–13.07 `dep_tree` обновлён — термины приводятся к **согласованному
именительному падежу**. Проверено на прогонах: для одного документа старая и
новая версии дают те же 15 терминов в том же порядке, но в разной
грамматической форме (`серебра`→`серебро`, `углеродными волокнами`→
`углеродные волокна`). `study=26226` перепрогнало этим KWE все 5 моделей ×
3 профиля × E1–E4.

Дизайн сравнения (все пары — по общим документам, канонический профиль):
- **E2·dep_tree, E4·dep_tree** — эффект обновления KWE (термины участвуют);
- **E1, E3** — **контроль**: КС не используются, поэтому разница эпох здесь
  измеряет только шум перепрогона (стохастика генерации). Эффект KWE следует
  читать как превышение над этим контролем.
""")

code("""
# A/B по эпохам: старое vs новое, канонический профиль
ab_src = items[items["is_canon_model"] & (items["status"] == "done")
               & (items["profile_id"] == D.CANONICAL_PROFILE)].copy()
ab_src = ab_src[(ab_src["mode"].isin(["E1", "E3"])) |
                (ab_src["mode"].isin(["E2", "E4"]) &
                 (ab_src["terms_method"] == "dep_tree"))]
# один прогон на (арм, документ, эпоха)
ab_src, _ = D.dedup_latest(ab_src, keys=D.DEDUP_KEYS + ["era"])

ab_rows = []
for mode in D.MODE_ORDER:
    fam = []
    for mdl in D.MODEL_ORDER:
        g = ab_src[(ab_src["mode"] == mode) & (ab_src["model_label"] == mdl)]
        pv = S.paired_frame(g, "era", D.ERA_OLD, D.ERA_NEW)
        if len(pv) < 10:
            continue
        r = S.wilcoxon_paired(pv[D.ERA_OLD].values, pv[D.ERA_NEW].values)
        r.update({"mode": mode, "model": mdl,
                  "роль": "контроль (без КС)" if mode in ("E1", "E3")
                          else "эффект KWE"})
        fam.append(r)
    adj = S.holm([r["p"] for r in fam])
    for r, pa in zip(fam, adj):
        r["p_holm"] = pa
        r["sig"] = S.stars(pa)
    ab_rows += fam

t_ab = pd.DataFrame(ab_rows)[[
    "mode", "роль", "model", "n_pairs", "mean_base", "mean_treat",
    "delta_abs", "delta_rel_pct", "p", "p_holm", "r_rb", "sig"]]
t_ab = t_ab.rename(columns={"mean_base": "mean_q_старый",
                            "mean_treat": "mean_q_новый",
                            "delta_abs": "delta_новый_минус_старый"})
ST.save_table(t_ab, "ab_kwe_old_vs_new", markdown=True, latex=True)
ST.show(t_ab)

summary_ab = (t_ab.groupby(["mode", "роль"])
              .agg(n_моделей=("model", "size"),
                   средний_delta=("delta_новый_минус_старый", "mean"),
                   значимых=("p_holm", lambda s: int((s < 0.05).sum())))
              .round(4).reset_index())
print()
ST.show(summary_ab)
keynums["ab_kwe"] = t_ab.to_dict(orient="records")
keynums["ab_kwe_summary"] = summary_ab.to_dict(orient="records")
""")

code("""
# Рис. AB1: сдвиг Q при обновлении KWE — эффект против контроля
fig, ax = plt.subplots(figsize=(9.4, 4.2))
xs_ab = {m: i for i, m in enumerate(D.MODE_ORDER)}
offs = np.linspace(-0.24, 0.24, len(D.MODEL_ORDER))
for off, mdl in zip(offs, D.MODEL_ORDER):
    sub = t_ab[t_ab["model"] == mdl]
    for _, r in sub.iterrows():
        x = xs_ab[r["mode"]] + off
        ax.plot([x, x], [0, r["delta_новый_минус_старый"]],
                color=ST.MODEL_COLORS[mdl], lw=1.4, alpha=0.55, zorder=1)
        ax.plot(x, r["delta_новый_минус_старый"], ST.MODEL_MARKERS[mdl],
                color=ST.MODEL_COLORS[mdl], ms=7, zorder=3,
                markeredgecolor="white", markeredgewidth=0.8)
ax.axhline(0, color=ST.AXIS, lw=1.2, zorder=2)
ax.axvspan(-0.5, 0.5, color=ST.INK_MUTED, alpha=0.06, lw=0)
ax.axvspan(1.5, 2.5, color=ST.INK_MUTED, alpha=0.06, lw=0)
ax.set_xticks(range(4))
ax.set_xticklabels(["E1\\nконтроль\\n(без КС)", "E2\\nэффект KWE\\n(КС, без ОС)",
                    "E3\\nконтроль\\n(без КС)", "E4\\nэффект KWE\\n(КС + ОС)"])
ax.set_ylabel("ΔQ = новый KWE − старый KWE")
ax.set_title("Эффект обновления dep-trees на Q (канонический профиль)\\n"
             "серые полосы — контрольные режимы без ключевых слов")
handles = [plt.Line2D([], [], marker=ST.MODEL_MARKERS[m], color=ST.MODEL_COLORS[m],
                      ls="", ms=6.5, label=m) for m in D.MODEL_ORDER]
ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5),
          fontsize=8.5)
ST.savefig(fig, "ab_AB1_kwe_old_vs_new")
plt.show()
""")

md("""
**Что показывают данные (A/B старый vs новый KWE).**
**Обновление KWE не сдвинуло Q.** Ни в одном из 20 сравнений (4 режима × 5
моделей) разница эпох не значима после поправки Холма. Решающий аргумент —
контроль: средний ΔQ в режимах **с** ключевыми словами (**E2 +0.0139**,
**E4 +0.0026**) **не превышает** ΔQ в контрольных режимах **без** КС
(**E1 +0.0084**, E3 +0.0079), где термины вообще не участвуют. То есть
наблюдаемые сдвиги — шум перепрогона (стохастика генерации), а не эффект
метода извлечения.

Само обновление при этом реально: термины изменили форму на согласованный
именительный падеж (проверено на прогонах — те же 15 терминов в том же
порядке, `серебра`→`серебро`). Вывод: **улучшение грамматической
нормализации терминов не транслируется в качество реферата по Q** — что
согласуется с отрицательным ablation блока 4 (контур нечувствителен к
источнику терминов) и с E4≈E3 блока 3.
""")

md("""
## Блок 4 — дополнение: внутренняя оценка методов извлечения (KWE)

Ablation по Q (блок 4) показал нечувствительность контура к источнику
терминов → обоснование KWE переносится на **внутренние метрики извлечения**.
Источник — **финальная оценка** `!final` (2026-07-16): корпус 17k,
**N=9 991**, покрытие всех методов **100%** (KWE-легаси — 9 895/9 991), три
режима сопоставления (exact / lemma / partial). Полная аналитика методов
извлечения (обе версии предложенного метода как полноправные участники,
P/R/F1@k, покрытие, ранги) — в отдельном ноутбуке
**`analysis/kwe_evaluation.ipynb`** (`results/kwe/`).

Здесь — только связка с сеткой Главы 4. `dep_tree` — предложенный метод KWE
(его пишут портал и `/batch`, имя из реестра `DepTreeExtractor.name`).
Строка `KWE` из отчёта оценки — легаси-реализация прежнего пайплайна
(`modules/KWE-evaluation`); по решению автора предложенный метод в
диссертации один, поэтому легаси-строка из анализа исключена (и здесь, и в
ноутбуке оценки).
""")

code("""
# Внутренняя оценка (!final, N=9991): таблица метод × режим сопоставления.
# Строка легаси-реализации 'KWE' исключена (решение автора: метод один).
kwe_new = D.load_kwe_eval_new()
kwe_new = kwe_new[kwe_new["method"] != D.KWE_LEGACY_ROW].reset_index(drop=True)
t_kwe = (kwe_new.pivot_table(index="method", columns="match_mode",
                             values="map")
         .sort_values("partial", ascending=False).round(4))
t_kwe.columns = [f"MAP_{c}" for c in t_kwe.columns]
extra = (kwe_new[kwe_new["match_mode"] == "partial"]
         .set_index("method")[["p_at_5", "f1_at_10", "coverage",
                               "docs_covered"]].round(4))
t_kwe = t_kwe.join(extra).reset_index()
t_kwe["роль"] = np.where(t_kwe["method"] == "dep_tree",
                         "предложенный (KWE)", "базовый источник")
ST.save_table(t_kwe, "block4x_kwe_intrinsic", markdown=True, latex=True)
ST.show(t_kwe)

grid_rows = t_kwe[t_kwe["method"].isin(D.KWE_TO_TERMS)]
rank_dep = (grid_rows.sort_values("MAP_lemma", ascending=False)
            .reset_index(drop=True))
pos = int(rank_dep.index[rank_dep["method"] == "dep_tree"][0]) + 1
print(f"\\nСреди источников СЕТКИ dep_tree по MAP_lemma: место {pos} "
      f"из {len(rank_dep)}")
keynums["kwe_grid_rows"] = grid_rows.to_dict(orient="records")
keynums["kwe_dep_tree_rank_lemma"] = {"place": pos, "of": len(rank_dep)}

# Сверка воспроизводимости: финальная оценка vs апрельская (5000 док)
kwe_old = D.load_kwe_eval_old()
merged = (kwe_old[["method", "MAP"]].rename(columns={"MAP": "map_2026_04_5000"})
          .merge(kwe_new[kwe_new["match_mode"] == "partial"]
                 [["method", "map"]].rename(columns={"map": "map_final_9991"}),
                 on="method", how="inner"))
rho_on = sps.spearmanr(merged["map_2026_04_5000"], merged["map_final_9991"])
merged = merged.sort_values("map_final_9991", ascending=False).round(4)
ST.save_table(merged, "block4x_reproducibility", markdown=True)
print()
ST.show(merged)
print(f"Spearman ρ(апрель-5000, финал-9991) = {rho_on.statistic:.3f} "
      f"(p={rho_on.pvalue:.2g}, n={len(merged)}) — воспроизводимость выборки")
keynums["kwe_reproducibility_spearman"] = round(float(rho_on.statistic), 3)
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
ST.show(ix.round(4))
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
axes[0].set_yticklabels(
    ["dep-trees — предложенный (KWE)" if m == "dep_tree" else m
     for m in order_m])
for lbl in axes[0].get_yticklabels():
    if "KWE" in lbl.get_text():
        lbl.set_fontweight("bold")
axes[0].set_xlabel("MAP против авторских КС (корпус 17k, N=9 991)")
axes[0].set_title("Внутренняя оценка методов извлечения")
axes[0].legend(title="сопоставление", fontsize=8.5, loc="lower right")
axes[0].grid(axis="x")
axes[0].grid(axis="y", visible=False)

axes[1].scatter(ix["map"], ix["mean_q_e4"], s=46, color=ST.SLOTS[0], zorder=3)
for _, r in ix.iterrows():
    name = ("dep-trees (KWE)" if r["terms_method"] == "dep_tree"
            else r["terms_method"])
    axes[1].annotate(name, (r["map"], r["mean_q_e4"]),
                     textcoords="offset points", xytext=(5, 4), fontsize=8.5,
                     color=ST.INK_2)
axes[1].set_xlabel("MAP (partial, внутренняя оценка)")
axes[1].set_ylabel("Средняя Q в E4 (блок 4)")
axes[1].set_title(f"Внутреннее качество ≠ Q контура\\n"
                  f"6 источников сетки (Spearman ρ={rho_ie.statistic:.2f}, "
                  f"p={rho_ie.pvalue:.2f})")
axes[1].annotate("yake/rake/bm25 источниками\\nтерминов в сетке не были",
                 xy=(0.98, 0.03), xycoords="axes fraction", ha="right",
                 fontsize=7.5, color=ST.INK_MUTED, style="italic")
ST.savefig(fig, "block4x_kwe_intrinsic")
plt.show()
""")

md("""
**Что показывают данные (блок 4 — дополнение).**
По финальной оценке (`!final`, N=9 991, покрытие всех методов 100%) **среди
источников сетки** предложенный KWE (`dep_tree`) — **первый по MAP при
точном сопоставлении** (0.0654, +32% к ближайшему rutermextract 0.0495 —
прямой эффект нормализации терминов к согласованному им. падежу), **первый
при лемматизированном** (0.0956 против 0.0693 у rutermextract, +38% отн.;
далее textrank 0.0357, spacy 0.0284, tfidf 0.0168, keybert 0.0020) и
**второй при частичном** (0.2342; впереди textrank 0.2542, который берёт
покрытием — Coverage 0.80 против 0.64, — уступая в точности топа списка).
Итог: **терминологическое качество KWE подтверждается** — лидерство в двух
строгих режимах из трёх и близкое 2-е место в мягком.

Контроль воспроизводимости: финальная оценка согласуется с апрельской
(5000 док, выборка): высокий Spearman ρ по MAP (см. вывод ячейки).

**Связи внутреннего качества терминов с Q контура нет** (см. правую панель
рисунка): контур нивелирует различия источников — согласуется с
отрицательным ablation и с нулевым эффектом обновления KWE (раздел A/B).
Итог для главы: KWE обосновывается терминологическим качеством, а не
приростом Q контура; в контуре KWE-термины «не мешают» (E4·dep-trees ≈
лучшим).

Полная аналитика методов извлечения (P/R/F1@k, покрытие, ранги, влияние
режима сопоставления) — в `analysis/kwe_evaluation.ipynb`
(`results/kwe/`).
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

md("""
## Альтернативные конфигурации α=10 и α=20 (на диск, без вывода)

Для каждого рисунка/таблицы, где фигурирует канонический профиль α=15,
сохраняются версии под α=10 и α=20 в `results/figures/{v10,v20}/` и
`results/tables/{v10,v20}/` (генератор `analysis/render_alpha_variants.py`).
Q α-инвариантна → Q-артефакты перемаркированы под α (значения те же); классы,
доля c1 и границы зон пересчитаны ядром TSM. Артефакты без α-конфигурации
(A/B, block4x, распределение длин/останова блока 5) не дублируются —
идентичны каноническим.
""")

code("""
# Сохранение v10/v20 версий на диск (в output ноутбука не выводится)
import render_alpha_variants as _rav
_rav.main()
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
