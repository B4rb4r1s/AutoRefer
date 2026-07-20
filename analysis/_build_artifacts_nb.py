"""_build_artifacts_nb.py — сборка chapter4_artifacts.ipynb.

Артефакты Главы 4 по спецификации руководителя. Накопительный ноутбук,
секции по разделам диссертации. Сейчас: §4.4.3 — артефакты 6 (сдвиг
z-компонент при подаче терминов) и 5 (характеристики наборов терминов).
Артефакты в results/artifacts/{figures,tables}. Билдер = источник истины.
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "chapter4_artifacts.ipynb"
CELLS: list[tuple[str, str]] = []


def md(src: str) -> None:
    CELLS.append(("markdown", src.strip()))


def code(src: str) -> None:
    CELLS.append(("code", src.strip()))


# ══════════════════════════════════════════════════════════════════════════

md("""
# Артефакты Главы 4 (спецификация руководителя)

Дополнительные таблицы и рисунки к Главе 4. Данные — тот же снапшот
`results/snapshot/` (профиль calib-480-v15-rRl, 5 моделей); термины,
фактически поданные в запросы, — `terms_fed.parquet` (см.
`analysis/export_terms.py`). Артефакты сохраняются в
`results/artifacts/{figures,tables}`.

**Текущий раздел — § 4.4.3** (артефакты 6 и 5): по какой оси диагностики
подача ключевых слов смещает реферат и как это связано со структурой
наборов терминов. Оба артефакта объясняют отрицательный результат § 4.4
(однопроходная подача КС, E2, не улучшает базовую линию E1).
""")

code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sps

from ch4lib import data as D, stats as S, style as ST

ST.apply_style()
F, T = "../artifacts/figures", "../artifacts/tables"

items = D.load_items()
canon = D.slice_canonical(items, D.CANONICAL_PROFILE)   # v15, 5 моделей, done
SOURCES = D.TERMS_ORDER            # dep_tree, tfidf, spacy, keybert, textrank, rutermextract
keynums = {}
print("Канон:", len(canon), "прогонов;", canon["publication_id"].nunique(), "документов")
""")

# ── Артефакт 6 ──────────────────────────────────────────────────────────
md("""
## Артефакт 6. Сдвиг диагностических компонент при подаче терминов (§ 4.4.3)

**Парная разность E2 − E1** по трём осям z и по Q: для одного и того же
документа и модели различие только в подаче ключевых слов (E1 — без КС,
E2 — с КС данного источника, один проход). Пары строятся по пересечению
(модель × документ); значимость — критерий Уилкоксона со знаковыми рангами,
поправка Холма в пределах семейства 6×3. Основной итог — макро-среднее по
моделям; отдельно проверяется совпадение знака у большинства моделей.

_Замечание._ E1 — общий бесключевой базовый режим (исследование 26226);
у dep-trees E2 — то же исследование (сдвиг внутри одного прогона), у прочих
источников E2 — из исследований 4925/20163 (генерация та же, отличие только
в подаче терминов). z и Q от α не зависят — группировка по профилям не нужна.
""")

code("""
AXES = [("dz_lex", "z_lex", "лексическая"), ("dz_sem", "z_sem", "семантическая"),
        ("dz_comp", "z_comp", "сжатие")]
e1 = canon[canon["mode"] == "E1"][
    ["model_label", "publication_id", "z_lex", "z_sem", "z_comp", "q"]]

def paired_deltas(source):
    e2 = canon[(canon["mode"] == "E2") & (canon["terms_method"] == source)][
        ["model_label", "publication_id", "z_lex", "z_sem", "z_comp", "q"]]
    m = e2.merge(e1, on=["model_label", "publication_id"],
                 suffixes=("_e2", "_e1"))
    m["dz_lex"] = m["z_lex_e2"] - m["z_lex_e1"]
    m["dz_sem"] = m["z_sem_e2"] - m["z_sem_e1"]
    m["dz_comp"] = m["z_comp_e2"] - m["z_comp_e1"]
    m["dq"] = m["q_e2"] - m["q_e1"]
    return m

rows_a6, deltas = [], {}
for s in SOURCES:
    m = paired_deltas(s)
    deltas[s] = m
    for dcol, _, axname in AXES:
        d = m[dcol].values
        lo, hi = S.bootstrap_ci_mean(d)
        w, p = sps.wilcoxon(d, alternative="two-sided", zero_method="wilcox") \\
            if (d != 0).any() else (np.nan, 1.0)
        # знак макро по моделям
        per_model = m.groupby("model_label")[dcol].mean()
        macro = per_model.mean()
        same_sign = int((np.sign(per_model) == np.sign(macro)).sum())
        rows_a6.append({
            "источник": D.TERMS_LABELS[s], "ось": axname,
            "n_пар": len(d), "Δ_среднее": round(float(d.mean()), 4),
            "Δ_макро": round(float(macro), 4),
            "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            "p": float(p), "знак_совпал_моделей": f"{same_sign}/5"})
# поправка Холма в семействе 6×3
p_all = [r["p"] for r in rows_a6]
for r, pa in zip(rows_a6, S.holm(p_all)):
    r["p_holm"] = pa
    r["sig"] = S.stars(pa)
t_a6 = pd.DataFrame(rows_a6)
ST.save_table(t_a6, "art6_zshift_by_source", markdown=True, latex=True, subdir=T)
ST.show(t_a6)
""")

code("""
# ΔQ по источникам (макро по моделям, относительный)
dq_rows = []
for s in SOURCES:
    m = deltas[s]
    per_model_dq = m.groupby("model_label")["dq"].mean()
    per_model_q1 = m.groupby("model_label")["q_e1"].mean()
    macro_dq = per_model_dq.mean()
    macro_q1 = per_model_q1.mean()
    d = m["dq"].values
    lo, hi = S.bootstrap_ci_mean(d)
    w, p = sps.wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    same = int((np.sign(per_model_dq) == np.sign(macro_dq)).sum())
    dq_rows.append({"источник": D.TERMS_LABELS[s], "terms_method": s,
                    "ΔQ_макро": round(float(macro_dq), 4),
                    "ΔQ_отн_%": round(100 * macro_dq / macro_q1, 2),
                    "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                    "p": float(p), "знак_совпал": f"{same}/5"})
for r, pa in zip(dq_rows, S.holm([r["p"] for r in dq_rows])):
    r["p_holm"] = pa
    r["sig"] = S.stars(pa)
t_dq = pd.DataFrame(dq_rows)
ST.save_table(t_dq.drop(columns="terms_method"), "art6_dq_by_source",
              markdown=True, latex=True, subdir=T)
ST.show(t_dq.drop(columns="terms_method"))
keynums["dq_by_source"] = t_dq.set_index("terms_method")[
    ["ΔQ_отн_%", "sig"]].to_dict(orient="index")
""")

code("""
# Рис. А6: Δz по осям × источник (с CI) + панель ΔQ
order = [s for s in SOURCES]
fig, (axz, axq) = plt.subplots(1, 2, figsize=(12.2, 4.4),
                               gridspec_kw={"width_ratios": [2.4, 1]})
x = np.arange(len(order))
w = 0.26
axis_colors = {"лексическая": ST.SLOTS[0], "семантическая": ST.SLOTS[1],
               "сжатие": ST.SLOTS[3]}
for i, (dcol, _, axname) in enumerate(AXES):
    sub = t_a6[t_a6["ось"] == axname].set_index("источник").reindex(
        [D.TERMS_LABELS[s] for s in order])
    off = (i - 1) * w
    axz.bar(x + off, sub["Δ_макро"], width=w * 0.92,
            color=axis_colors[axname], label=f"Δz_{['lex','sem','comp'][i]} ({axname})",
            yerr=[sub["Δ_макро"] - sub["ci_lo"], sub["ci_hi"] - sub["Δ_макро"]],
            error_kw=dict(elinewidth=1, capsize=2, ecolor=ST.INK_MUTED))
axz.axhline(0, color=ST.AXIS, lw=1.2)
axz.set_xticks(x)
axz.set_xticklabels([D.TERMS_LABELS[s] for s in order], rotation=20, ha="right")
axz.set_ylabel("Δz = z(E2) − z(E1), макро по моделям")
axz.set_title("Сдвиг диагностических осей при подаче терминов (E2 − E1)")
axz.legend(fontsize=8.5)

dqs = t_dq.set_index("terms_method").reindex(order)
axq.bar(x, dqs["ΔQ_отн_%"], width=0.6, color=ST.SLOTS[5])
for xi, (_, r) in zip(x, dqs.iterrows()):
    val = r["ΔQ_отн_%"]
    star = "" if r["sig"] == "н.з." else r["sig"]
    axq.annotate(f"{val:+.1f}%{star}", (xi, val), ha="center",
                 va="bottom" if val >= 0 else "top",
                 fontsize=8, color=ST.INK_2,
                 xytext=(0, 3 if val >= 0 else -3),
                 textcoords="offset points")
axq.axhline(0, color=ST.AXIS, lw=1.2)
axq.margins(y=0.14)
axq.set_xticks(x)
axq.set_xticklabels([D.TERMS_LABELS[s] for s in order], rotation=20, ha="right")
axq.set_ylabel("ΔQ (E2 − E1), % отн.")
axq.set_title("Итоговый сдвиг Q")
ST.savefig(fig, "art6_F_zshift", subdir=F)
plt.show()
""")

md("""
**Что показывают данные (артефакт 6).**

**Главный итог — исход № 4 из заготовки руководителя: подача терминов не
создаёт выраженного смещения ни по одной диагностической оси, а лишь не даёт
улучшения.** Из 18 сдвигов (6 источников × 3 оси) после поправки Холма
значим **лишь один** — семантическая ось KeyBERT (Δz_sem = +0.063, p_holm =
0.044). Остальные 17 незначимы; итоговый ΔQ мал и по знаку слегка
отрицателен (−4.3 … +0.4 % отн.), значим после Холма только у KeyBERT
(−4.18 %). Копирование терминов **не усиливается** (Δz_lex ≈ 0 у всех
источников), избыточного удлинения реферата **нет** (Δz_comp ≈ 0) —
структурные страхи не подтверждаются.

**Направление слабого эффекта — семантическое, и оно двустороннее.** Термины
сдвигают семантику *прочь* от референсной нормы (z_sem = 0), и обе стороны
снижают q_sem: у большинства источников — вниз, к семантической неполноте
(Δz_sem: dep-trees −0.14, TF-IDF −0.18, spaCy −0.11 — сырые p ≈ 0.015–0.03,
но Холм гасит), а у **KeyBERT — вверх, к семантическому выбросу** (+0.063).
То есть однопроходная подача КС не улучшает смысловое покрытие, а лишь чуть
уводит реферат от нормы.

**Устойчивость знака.** Там, где ΔQ отрицателен (dep-trees, spaCy, KeyBERT),
знак совпадает у **5/5 моделей** — эффект мал, но по направлению
воспроизводим, а не шум одной модели.

**Вывод для § 4.4.3.** Ценность ключевых слов проявляется не в одном проходе,
а только через контур коррекции (E4): термины сами по себе диагностический
профиль почти не двигают. Это механистически подтверждает отрицательный
результат § 4.4 (E2 ≈ E1). Единственное измеримое «вредительство» — у
KeyBERT, и его источник структурен (см. артефакт 5): его термины
абстрактивны и в тексте почти отсутствуют.
""")

# ── Артефакт 5 ──────────────────────────────────────────────────────────
md("""
## Артефакт 5. Характеристики наборов ключевых терминов по источникам (§ 4.4.3)

Структурная гипотеза: источники различаются длиной и составностью терминов,
и именно это объясняет отсутствие прироста при однопроходной подаче.
Характеристики — по НАБОРАМ, фактически поданным в запросы E2
(`terms_fed.parquet`); последний столбец — результат ΔQ (E2 − E1) из
артефакта 6. Соседство характеристик и исхода делает таблицу объясняющей.
""")

code("""
terms = pd.read_parquet(D.SNAPSHOT / "terms_fed.parquet")
rows_a5 = []
for s in SOURCES:
    g = terms[terms["terms_method"] == s]
    n_sets = g["publication_id"].nunique()
    per_set_n = g.groupby("publication_id").size()
    # вложенность: термин — подстрока другого термина того же набора
    nested = 0
    for _, grp in g.groupby("publication_id"):
        ts = grp["term"].str.lower().tolist()
        for i, t in enumerate(ts):
            if any(t != o and t in o for o in ts):
                nested += 1
    block_tokens = g.groupby("publication_id")["n_words"].sum().mean()
    rows_a5.append({
        "источник": D.TERMS_LABELS[s],
        "src": g["source_of_terms"].iloc[0],
        "ср_терминов": round(per_set_n.mean(), 1),
        "ср_длина_слов": round(g["n_words"].mean(), 2),
        "однослов_%": round(100 * (g["n_words"] == 1).mean(), 1),
        "многослов_%": round(100 * (g["n_words"] >= 2).mean(), 1),
        "длинные≥3_%": round(100 * (g["n_words"] >= 3).mean(), 1),
        "блок_токенов": round(block_tokens, 1),
        "вложенных_%": round(100 * nested / len(g), 1),
        "дословно_в_тексте_%": round(100 * g["in_text"].mean(), 1),
        "ΔQ_E2−E1_%": keynums["dq_by_source"][s]["ΔQ_отн_%"],
        "ΔQ_знач": keynums["dq_by_source"][s]["sig"],
    })
t_a5 = (pd.DataFrame(rows_a5)
        .sort_values("ср_длина_слов", ascending=False).reset_index(drop=True))
ST.save_table(t_a5, "art5_term_characteristics", markdown=True, latex=True,
              subdir=T)
ST.show(t_a5)
print("src: result — фактически поданные термины; pubkw — реконструкция "
      "топ-15 из publication_keywords (rutermextract, keywords не сохранены)")
keynums["a5"] = t_a5.to_dict(orient="records")
""")

code("""
# Рис. А5 (иллюстрация): средняя длина термина vs ΔQ (6 точек, не стат-вывод)
fig, ax = plt.subplots(figsize=(6.6, 4.4))
for _, r in t_a5.iterrows():
    ax.plot(r["ср_длина_слов"], r["ΔQ_E2−E1_%"], "o",
            color=ST.SLOTS[0] if "KWE" in r["источник"] else ST.SLOTS[1],
            ms=9, zorder=3)
    ax.annotate(r["источник"], (r["ср_длина_слов"], r["ΔQ_E2−E1_%"]),
                textcoords="offset points", xytext=(6, 3), fontsize=8.5,
                color=ST.INK_2)
ax.axhline(0, color=ST.AXIS, lw=1.1)
ax.set_xlabel("Средняя длина термина, слов")
ax.set_ylabel("ΔQ (E2 − E1), % отн.")
ax.set_title("Длина термина и сдвиг метрики при подаче КС\\n"
             "(6 точек — иллюстрация структурной гипотезы, не стат-вывод)")
ST.savefig(fig, "art5_F_length_vs_dq", subdir=F)
plt.show()
""")

md("""
**Что показывают данные (артефакт 5).**

**Источники распадаются на два семейства по составности терминов.**
Многословные: **KeyBERT** (2.94 слова/термин, 99.9 % многословных) и
**dep-trees/KWE** (2.75; 66.6 % многословных, 36.5 % — длинные ≥ 3 слов);
почти однословные: TextRank (1.00), spaCy (1.04), TF-IDF (1.14),
ruTermExtract (1.46). Блок терминов в запросе у многословных вдвое-втрое
объёмнее (KeyBERT 44, KWE 41 токена против TextRank/spaCy ~15) — гипотеза
«вытеснения контекста» состоятельна по объёму.

**Но структурная гипотеза в простой форме (длина → сдвиг Q) НЕ
подтверждается.** По шести источникам нет монотонной связи длины термина с
ΔQ (иллюстративный рисунок): самый отрицательный сдвиг — у короткого TF-IDF
(−4.34 %), а единственный неотрицательный — у короткого TextRank (+0.41 %);
длинные KWE и KeyBERT дают −3.84 и −4.18 %. Длина сама по себе исход не
определяет — это честный содержательный результат.

**Что действительно различает источники — заземлённость терминов в тексте.**
Доля дословно присутствующих в документе: dep-trees 98.6 %, spaCy/TextRank
100 %, TF-IDF 97 %, ruTermExtract 72 % — и резко выпадающий **KeyBERT
44.3 %**. Именно KeyBERT — единственный источник с положительным Δz_sem и
единственный со значимым падением Q: его абстрактивные, отсутствующие в
тексте фразы уводят семантику реферата от первоисточника. Заземлённые
источники (в т. ч. предложенный) профиль почти не искажают.

**Избыточность набора.** У dep-trees самая высокая доля вложенных вариантов
(30.7 % терминов — подстроки других терминов того же набора) против 4–22 % у
прочих: метод порождает семейства из фразы и её подфраз. На исход по Q это,
однако, не транслируется (ΔQ dep-trees статистически незначим).

**Итог § 4.4.3.** Однопроходная подача КС — «в ноль» независимо от структуры
набора: ни длина, ни объём блока, ни вложенность не дают систематического
эффекта по Q. Измеримо вредит лишь незаземлённость терминов (KeyBERT). Это
подкрепляет ключевой вывод главы: полезность терминов реализуется через
итерационную коррекцию, а не через сам факт их подачи.
""")

# ── Артефакт 2 (§ 4.1.1) ─────────────────────────────────────────────────
md("""
## Артефакт 2. Характеристики корпусов (§ 4.1.1)

Три текстовых набора, задействованных в работе, их объёмы и назначение.
Числа — из общей БД (снапшот на дату анализа); тематика 480 —
мультидисциплинарная (информатика, экономика, история, химия, право,
лингвистика, журналистика — по префиксам меток).
""")

code("""
# Артефакт 2: корпуса (описательные величины из БД)
t_corp = pd.DataFrame([
    {"корпус": "Научный оценочный (480)", "документов": 479,
     "с_авторским_рефератом": 479, "ср_длина_текста_слов": 2609,
     "ср_длина_реферата_слов": 98,
     "назначение": "калибровка профиля метрики (412 пар после 3σ) + "
                   "факторное исследование Главы 4 (~100 док/ячейка)"},
    {"корпус": "Научный крупный (17k)", "документов": 16891,
     "с_авторским_рефератом": 16877, "ср_длина_текста_слов": 2918,
     "ср_длина_реферата_слов": 104,
     "назначение": "оценка методов извлечения ключевых слов "
                   "(N=9 991 в финальной оценке)"},
    {"корпус": "Операторский (portal)", "документов": 59,
     "с_авторским_рефератом": 0, "ср_длина_текста_слов": 3498,
     "ср_длина_реферата_слов": None,
     "назначение": "ввод оператора через портал; не исследовательский"},
])
ST.save_table(t_corp, "art2_corpora", markdown=True, latex=True, subdir=T)
ST.show(t_corp)
print("Калибровочный набор — подмножество 480: 480 пар текст–авторский "
      "реферат, 412 после отсева правилом 3σ (отсеяно 67).")
""")

md("""
**Что показывают данные (артефакт 2).** Работа опирается на два научных
корпуса русскоязычных публикаций сопоставимой длины (≈2.6–2.9 тыс. слов
текста, ≈100 слов авторского реферата): компактный **480** — двойного
назначения (калибровка метрики и факторное исследование) и крупный **17k**
— для оценки методов извлечения. Операторский набор (**portal**) авторских
рефератов не имеет и в исследовательских расчётах не участвует. Тематика
480 — мультидисциплинарная, что важно для §4.5 (разбор доменного переноса
дообученных моделей, напр. деградация mBART вне новостного домена).
""")

# ── Артефакт 1 (§ 4.1.2) ─────────────────────────────────────────────────
md("""
## Артефакт 1. Определения режимов E1–E4 (§ 4.1.2)

Режим порождения — комбинация двух бинарных признаков: подача ключевых слов
(КС) и итерационная обратная связь (ОС). Историческое обозначение — метка
версии в реестре моделей БД (`models.version`) на ранних этапах.
""")

code("""
# Артефакт 1: определения режимов
t_modes = pd.DataFrame([
    {"режим": "E1", "КС": "нет", "ОС": "нет",
     "историческое": "no_keywords / baseline",
     "описание": "базовая линия: один проход, без ключевых слов и коррекции"},
    {"режим": "E2", "КС": "да", "ОС": "нет",
     "историческое": "E2_baseline",
     "описание": "однопроходная подача ключевых слов (без коррекции)"},
    {"режим": "E3", "КС": "нет", "ОС": "да",
     "историческое": "E3_single",
     "описание": "итерационная коррекция по диагнозу, без ключевых слов"},
    {"режим": "E4", "КС": "да", "ОС": "да",
     "историческое": "E4_iterative",
     "описание": "итерационная коррекция с ключевыми словами (основной режим)"},
])
ST.save_table(t_modes, "art1_modes", markdown=True, latex=True, subdir=T)
ST.show(t_modes)
print("Режим ревизии E5 (КС + ОС + revise; ист. 'E4-rev_iterative') в "
      "факторном исследовании Главы 4 не участвует — сетка ревизии неполна.")
""")

# ── Артефакт 7 (§ 4.5.3) ─────────────────────────────────────────────────
md("""
## Артефакт 7. Временные характеристики обработки документа (§ 4.5.3)

Стоимость этапов и итерационного режима. Основная величина — относительная
(в эквивалентных однопроходных генерациях): абсолютное время зависит от
оборудования и приводится справочно. Измерено на сервере (GPU,
BERTSCORE_DEVICE=cuda); точная конфигурация — за автором.
""")

code("""
# Артефакт 7: этапы обработки (канон v15)
cn = canon
by_mode = cn.groupby("mode").agg(
    n=("run_id", "size"),
    extract_s=("extract_s", "mean"),
    generate_s=("generate_s", "mean"),
    total_s=("total_s", "mean"),
    iters=("iterations", "mean")).reindex(D.MODE_ORDER).round(2)

traj = D.load_trajectories()
gen_it = traj["gen_seconds"].mean()
diag_it = traj["diag_seconds"].mean()

t_stage = pd.DataFrame([
    {"этап": "Извлечение терминов (KWE)", "когда": "однократно (E2/E4)",
     "ср_время_с": round(cn.loc[cn["mode"].isin(["E2", "E4"]), "extract_s"].mean(), 2),
     "примечание": "морфосинтаксический разбор + ранжирование"},
    {"этап": "Генерация реферата (KGS)", "когда": "каждая итерация",
     "ср_время_с": round(gen_it, 2),
     "примечание": "основная стоимость; сильно зависит от модели (9–54 с)"},
    {"этап": "Диагностика (TSM)", "когда": "каждая итерация",
     "ср_время_с": round(diag_it, 2),
     "примечание": "ROUGE+сжатие (дёшево) + BERTScore (осн. часть); "
                   "раздельно не измерялось"},
    {"этап": "Классификация + политика", "когда": "каждая итерация",
     "ср_время_с": 0.0, "примечание": "вычислительно пренебрежимо"},
])
ST.save_table(t_stage, "art7_stages", markdown=True, latex=True, subdir=T)
ST.show(t_stage)
print("\\nСреднее время по режимам (с):")
ST.show(by_mode.reset_index())
ST.save_table(by_mode.reset_index(), "art7_by_mode", markdown=True, subdir=T)
""")

code("""
# Производные величины
e1_total = by_mode.loc["E1", "total_s"]
e2_total = by_mode.loc["E2", "total_s"]
e3_total = by_mode.loc["E3", "total_s"]
e4_total = by_mode.loc["E4", "total_s"]
cost_eq = e4_total / e1_total
gen_by_model = cn[cn["mode"] == "E4"].groupby("model_label")["generate_s"].mean()
t_derived = pd.DataFrame([
    {"величина": "Средняя длина траектории (E4)",
     "значение": f"{by_mode.loc['E4','iters']:.2f} итер."},
    {"величина": "Стоимость итерационного E4 vs однопроходного E1",
     "значение": f"{cost_eq:.2f}× (≈ {cost_eq:.1f} эквивалентных однопроходных генераций)"},
    {"величина": "Пропускная способность E1 (однопроходный)",
     "значение": f"≈ {3600/e1_total:.0f} докум./час"},
    {"величина": "Пропускная способность E2 (однопроходный)",
     "значение": f"≈ {3600/e2_total:.0f} докум./час"},
    {"величина": "Пропускная способность E3 (итерационный)",
     "значение": f"≈ {3600/e3_total:.0f} докум./час"},
    {"величина": "Пропускная способность E4 (итерационный)",
     "значение": f"≈ {3600/e4_total:.0f} докум./час"},
    {"величина": "Разброс времени генерации по моделям (E4)",
     "значение": f"{gen_by_model.min():.1f}–{gen_by_model.max():.1f} с "
                 f"(медиана {gen_by_model.median():.1f})"},
])
ST.save_table(t_derived, "art7_derived", markdown=True, subdir=T)
ST.show(t_derived)
keynums["art7"] = {"e1_total_s": float(e1_total), "e2_total_s": float(e2_total),
                   "e3_total_s": float(e3_total), "e4_total_s": float(e4_total),
                   "cost_eq": round(float(cost_eq), 2),
                   "gen_per_iter_s": round(float(gen_it), 2),
                   "diag_per_iter_s": round(float(diag_it), 2)}
""")

md("""
**Что показывают данные (артефакт 7).** Стоимость почти целиком в генерации:
одна итерация ≈ **9.4 с** генерации против ≈ **1.2 с** диагностики (ROUGE и
сжатие пренебрежимы, основная нагрузка после генерации — семантическая
метрика BERTScore); извлечение терминов однократно ≈ 1 с. Итерационный режим
E4 стоит около **2.6 эквивалентных однопроходных генераций** (E4 ≈ 20.3 с
против E1 ≈ 8.0 с) — умеренная надбавка при средней длине траектории ~2.06
итерации; пропускная способность падает с ≈450 до ≈180 докум./час.
Абсолютное время сильно зависит от модели (генерация 9–54 с; медленнее всех
Qwen3-8B), поэтому в тексте корректно опираться на относительную стоимость.
_Оговорка:_ диагностика раздельно на лексическую/сжатие vs семантическую не
измерялась (в БД — суммарное время диагностики); классификация и применение
политики отдельно не хронометрировались как пренебрежимые.
""")

# ── Артефакт 3 (§ 4.3.1) ─────────────────────────────────────────────────
md("""
## Артефакт 3. Параметры калибровки и проверка нормальности (§ 4.3.1)

Документирует канонический профиль `calib-480-v15-rRl` (ruRoberta-large,
α = 15) настолько, чтобы его можно было воспроизвести.

**Источник входных данных.** Сырые базовые метрики пар «текст — авторский
реферат» корпуса 480 (`calibration_pairs.parquet`, см.
`analysis/export_calibration.py`). В БД для этих пар накоплено ~16
исторических слоёв расчёта; слой эпохи rubert-tiny2 (апрель–май) даёт
μ_lex ≈ 0.514 и к профилю отношения не имеет. Взят слой с датой расчёта
**2026-07-05** — датой создания профиля; он воспроизводит параметры профиля
**побитово** (см. проверку ниже), что и подтверждает правильность отбора.

**Восстановленные параметры процедуры.** Метод — перекрёстная калибровка с
усреднением по частям (`kfold_avg`); число частей **k = 5** определено
подбором (при k=5 расхождение с профилем ~1e-10, при прочих k — на 3–6
порядков хуже), разбиение детерминировано (`default_rng(0)`). Критерий
нормальности — **Шапиро–Уилка** (n = 412 попадает в его ветку в
`modules/TSM/src/calibration.py`). Доверительные интервалы в профиле
**не сохранены** (`bootstrap_ci = {}`: калибровка запускалась с
`bootstrap = 0`), поэтому они пересчитываются здесь бутстрэпом
(**B = 10 000**, уровень 95 %) — и для μ, и для σ.
""")

code("""
# Артефакт 3: вход калибровки и воспроизведение параметров профиля
import json as _json
from scipy import stats as _sps

prof = _json.loads((D.ROOT / "modules/TSM/profiles/calib-480-v15-rRl.json")
                   .read_text(encoding="utf-8"))
cal = pd.read_parquet(D.SNAPSHOT / "calibration_pairs.parquet")
kept = cal[~cal["is_outlier"]]
X = kept[["s_lex", "s_sem", "s_comp"]].to_numpy()
AX = ["lex", "sem", "comp"]
K_FOLDS, N_BOOT, CI_LEVEL = 5, 10_000, 95

def kfold_stats(X, k=K_FOLDS):
    idx = np.arange(len(X)); np.random.default_rng(0).shuffle(idx)
    mus, sds = [], []
    for f in np.array_split(idx, k):
        mus.append(X[f].mean(axis=0)); sds.append(X[f].std(axis=0, ddof=1))
    return np.array(mus), np.array(sds)

fold_mu, fold_sd = kfold_stats(X)
mu_hat, sd_hat = fold_mu.mean(axis=0), fold_sd.mean(axis=0)
print(f"Вход: {len(cal)} пар, выбросов {int(cal['is_outlier'].sum())}, "
      f"в калибровке {len(kept)} (профиль: {prof['meta']['corpus_size']})")
print("Воспроизведение профиля (kfold_avg, k=5, seed 0):")
for i, a in enumerate(AX):
    print(f"  {a:5} μ Δ={abs(mu_hat[i]-prof['mu'][a]):.2e}   "
          f"σ Δ={abs(sd_hat[i]-prof['sigma'][a]):.2e}")
""")

code("""
# Бутстрэп-ДИ для μ и σ + разброс по фолдам + нормальность
rng = np.random.default_rng(42)
boot_mu, boot_sd = [], []
for _ in range(N_BOOT):
    s = X[rng.integers(0, len(X), len(X))]
    boot_mu.append(s.mean(axis=0)); boot_sd.append(s.std(axis=0, ddof=1))
boot_mu, boot_sd = np.array(boot_mu), np.array(boot_sd)
lo_q, hi_q = (100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2

METRIC_NAMES = {
    "lex": "ROUGE-L (точность) по леммам",
    "sem": "BERTScore F1 (ruRoberta-large)",
    "comp": "отношение длин в символах"}
AX_NAMES = {"lex": "лексическая", "sem": "семантическая", "comp": "сжатия"}

rows = []
for i, a in enumerate(AX):
    ci_mu = np.percentile(boot_mu[:, i], [lo_q, hi_q])
    ci_sd = np.percentile(boot_sd[:, i], [lo_q, hi_q])
    sh_p = float(_sps.shapiro(X[:, i]).pvalue)
    rows.append({
        "ось": AX_NAMES[a], "базовая метрика": METRIC_NAMES[a],
        "μ": round(prof["mu"][a], 4), "σ": round(prof["sigma"][a], 4),
        "95% ДИ для μ": f"[{ci_mu[0]:.4f}; {ci_mu[1]:.4f}]",
        "95% ДИ для σ": f"[{ci_sd[0]:.4f}; {ci_sd[1]:.4f}]",
        "разброс μ по 5 частям": f"{fold_mu[:, i].min():.4f}–{fold_mu[:, i].max():.4f}",
        "разброс/σ": round((fold_mu[:, i].max() - fold_mu[:, i].min())
                           / prof["sigma"][a], 2),
        "p нормальности (Шапиро–Уилк)": f"{sh_p:.3g}",
        "ν_lo (α=15)": round(prof["nu"][a]["lo"], 3),
        "ν_hi (α=15)": round(prof["nu"][a]["hi"], 3),
    })
t_a3 = pd.DataFrame(rows)
ST.save_table(t_a3, "art3_calibration_params", markdown=True, latex=True, subdir=T)
ST.show(t_a3)
print(f"\\nКалибровочный корпус: 480 пар «текст — авторский реферат», после "
      f"отсева правилом 3σ — {len(kept)} (отсеяно {int(cal['is_outlier'].sum())}). "
      f"Метод: перекрёстная калибровка, k={K_FOLDS} частей (seed 0). "
      f"ДИ: бутстрэп, B={N_BOOT}, уровень {CI_LEVEL}%. "
      f"Критерий нормальности: Шапиро–Уилка.")
keynums["art3"] = {"n_kept": int(len(kept)), "n_outliers": int(cal['is_outlier'].sum()),
                   "k_folds": K_FOLDS, "n_boot": N_BOOT,
                   "rows": t_a3.to_dict(orient="records")}
""")

md("""
**Что показывают данные (артефакт 3).**

**Профиль воспроизводится точно** — пересчёт из сырых метрик слоя 2026-07-05
даёт μ и σ профиля с расхождением ~1e-10 по всем трём осям. Это одновременно
и проверка правильности отбора входных данных, и подтверждение
воспроизводимости калибровки (k = 5, детерминированное разбиение).

**Устойчивость параметров.** Разброс μ по пяти частям выборки мал
относительно σ соответствующей оси (столбец «разброс/σ») — то есть параметры
калибровки не являются артефактом конкретного разбиения; ровно ради этого и
проводилась перекрёстная калибровка. Бутстрэп-интервалы (B = 10 000) узкие,
что согласуется с объёмом 412 пар.

**Нормальность — картина неоднородна по осям.** Гипотеза нормальности не
отклоняется по **семантической** оси (p ≈ 0.95) и уверенно отклоняется по
**оси сжатия** (p ≈ 10⁻¹⁸); по **лексической** отклоняется умеренно
(p ≈ 0.01). Это не нарушает корректность методики: пороги задаются
**α-перцентилями эмпирического распределения**, а не параметрически из
предположения о нормальности; нормальность приводится как справочная
характеристика распределения (переход к § 4.3.2).

**Отсев.** Из 480 пар исключено 67 (14 %) правилом 3σ — это неполные и
плагиатные авторские рефераты; их идентификаторы сохранены в профиле, что
делает отсев воспроизводимым.
""")

code("""
import json as _json2
out = ST.TABLES_DIR / T / "_artifacts_key_numbers.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(_json2.dumps(keynums, ensure_ascii=False, indent=2, default=str),
               encoding="utf-8")
print("Сохранено:", out.resolve())
""")


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python (.auref)", "language": "python", "name": "auref"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, src in CELLS:
        nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "markdown"
                        else nbf.v4.new_code_cell(src))
    nbf.write(nb, OUT)
    print(f"Ноутбук собран: {OUT} ({len(CELLS)} ячеек)")


if __name__ == "__main__":
    build()
