"""render_alpha_variants.py — v10/v20 версии всех v15-артефактов (на диск).

Канон Главы 4 строится на профиле calib-480-v15-rRl (α=15). Здесь для каждого
рисунка/таблицы, где фигурирует конфигурация v15, сохраняются альтернативы под
α=10 и α=20 — в results/figures/{v10,v20}/ и results/tables/{v10,v20}/.
В output ноутбука НЕ выводятся (matplotlib Agg, без plt.show).

Ключевой факт: **Q α-инвариантна** — тройка ruRoberta-профилей делит μ/σ и ядра
h/β, α меняет только пороги классификации. Поэтому z и Q (и всё, что на них
опирается: средние Q, парные тесты по Q, best-so-far) при v10/v20 ЧИСЛЕННО те
же, что при v15 — файлы перемаркированы под α, но значения совпадают. Реально
меняются классы c1–c7, доля целевой зоны и границы зон. Пересчёт классов — тем
же ядром TSM (qtools.classify_z), на тех же сохранённых z.

Профили α (ruRoberta): 10 → calib_480_2026-07-05, 15 → calib-480-v15-rRl,
20 → calib-480-v20-rRl. Фактические прогоны profile_id='calib-480-v10' НЕ
используются (их z частично считались rubert-tiny2).

Запуск: .auref/bin/python analysis/render_alpha_variants.py
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # без экрана/окон — только файлы

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ch4lib import data as D, stats as S, style as ST, qtools as Q

ALPHAS = (10, 15, 20)          # v15 уже есть в основном каталоге
CANON_MODE_TERMS = "dep_tree"  # представитель КС-режимов для блоков 3/5


# ── Подготовка кадров (тот же канон, что в ноутбуке) ─────────────────────

def build_base():
    items = D.load_items()
    canon = D.slice_canonical(items, D.CANONICAL_PROFILE)      # v15 арм
    prof15 = Q.load_alpha_profile(15)

    llm_e1 = canon[canon["mode"] == "E1"].copy()
    llm_e1["method_label"] = llm_e1["model_label"]
    llm_e1["family"] = "LLM"

    base = Q.diagnose_raw(prof15, D.load_baseline_raw())        # z фиксированы
    cols = ["method_label", "family", "publication_id", "q",
            "z_lex", "z_sem", "z_comp"]
    e1_all = pd.concat([llm_e1[cols], base[cols]], ignore_index=True)

    b3 = canon[(canon["mode"].isin(["E1", "E3"])) |
               (canon["mode"].isin(["E2", "E4"]) &
                (canon["terms_method"] == CANON_MODE_TERMS))].copy()
    b4 = canon[(canon["mode"] == "E4") &
               canon["terms_method"].isin(D.TERMS_ORDER)].copy()

    traj = D.load_trajectories()
    b5 = canon[(canon["use_feedback"]) &
               ((canon["mode"] == "E3") |
                ((canon["mode"] == "E4") &
                 (canon["terms_method"] == CANON_MODE_TERMS)))].copy()
    return dict(canon=canon, e1_all=e1_all, b3=b3, b4=b4, b5=b5, traj=traj)


def rediagnose(df, prof):
    """Копия df с классом, пересчитанным под профилем prof (z/Q не трогаем)."""
    out = df.copy()
    out["class"] = Q.classify_z(prof, out).values
    return out


# ── Блок 1 ────────────────────────────────────────────────────────────────

def render_block1(e1_all, prof, a, sub):
    e = rediagnose(e1_all, prof)
    rows = []
    for (lbl, fam), g in e.groupby(["method_label", "family"]):
        lo, hi = S.bootstrap_ci_mean(g["q"])
        rows.append({"method": lbl, "family": fam, "n": len(g),
                     "mean_q": round(g["q"].mean(), 4),
                     "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "median_q": round(g["q"].median(), 4),
                     "share_c1": round((g["class"] == "c1").mean(), 4),
                     "mean_z_lex": round(g["z_lex"].mean(), 3),
                     "mean_z_sem": round(g["z_sem"].mean(), 3),
                     "mean_z_comp": round(g["z_comp"].mean(), 3)})
    t1a = pd.DataFrame(rows).sort_values("mean_q", ascending=False).reset_index(drop=True)
    ST.save_table(t1a, f"refer_v{a}_block1_e1_methods_summary", markdown=True, subdir=sub)

    # T1B: средний Q пяти LLM против каждого базлайна (по общим документам)
    llm_doc = (e[e["family"] == "LLM"].groupby("publication_id")["q"]
               .mean().rename("llm_mean"))
    fam_rows = []
    for lbl, g in e[e["family"] != "LLM"].groupby("method_label"):
        b = g.set_index("publication_id")["q"]
        common = llm_doc.index.intersection(b.index)
        r = S.wilcoxon_paired(b.loc[common].values, llm_doc.loc[common].values)
        r.update({"baseline": lbl, "family": g["family"].iloc[0]})
        fam_rows.append(r)
    adj = S.holm([r["p"] for r in fam_rows])
    for r, pa in zip(fam_rows, adj):
        r["p_holm"], r["sig"] = pa, S.stars(pa)
    t1b = pd.DataFrame(fam_rows)[["baseline", "family", "n_pairs", "mean_base",
                                  "mean_treat", "delta_abs", "delta_rel_pct",
                                  "p", "p_holm", "r_rb", "sig"]]
    ST.save_table(t1b, f"refer_v{a}_block1_paired_llm_vs_baselines", markdown=True, subdir=sub)

    # F1A
    t1s = t1a.sort_values("mean_q", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(t1s) + 1.4))
    for yi, r in t1s.iterrows():
        c = ST.FAMILY_COLORS[r["family"]]
        ax.plot([r["ci_lo"], r["ci_hi"]], [yi, yi], color=c, lw=1.6, zorder=2)
        ax.plot(r["mean_q"], yi, ST.FAMILY_MARKERS[r["family"]], color=c,
                ms=7, zorder=3)
        ax.annotate(f"{r['mean_q']:.3f}", (r["mean_q"], yi),
                    textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=8, color=ST.INK_2)
    ax.set_yticks(range(len(t1s)))
    ax.set_yticklabels(t1s["method"])
    handles = [plt.Line2D([], [], marker=ST.FAMILY_MARKERS[f], color=c, ls="",
                          ms=7, label=f) for f, c in ST.FAMILY_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", fontsize=8.5)
    ax.set_xlabel(f"Средняя Q в режиме E1 (профиль α={a}, ruRoberta; 95% CI)")
    ax.set_title(f"Сравнение методов реферирования по метрике Q (E1, α={a})")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ST.savefig(fig, f"refer_v{a}_block1_F1A_methods_q", subdir=sub)
    plt.close(fig)


# ── Блок 2 ────────────────────────────────────────────────────────────────

def _axis_lims(vals, blo, bhi, cap=25.0):
    lo = min(float(np.quantile(vals, 0.005)), -blo) - 0.8
    hi = max(float(np.quantile(vals, 0.995)), bhi) + 0.8
    return max(lo, -cap), min(hi, cap)


def render_block2(e1_all, prof, a, sub):
    e = rediagnose(e1_all, prof)
    nu = Q.nu_dict(prof)
    FAM = ["LLM", "трансформер", "экстрактивный"]

    # F2A: z-пространство с границами зон (две проекции)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for fam in FAM:
        g = e[e["family"] == fam]
        for ax, (xc, yc) in zip(axes, (("z_lex", "z_sem"), ("z_comp", "z_sem"))):
            ax.scatter(g[xc], g[yc], s=11, alpha=0.35, lw=0,
                       color=ST.FAMILY_COLORS[fam],
                       marker=ST.FAMILY_MARKERS[fam], label=fam)
    for v in (-nu["lex"]["lo"], nu["lex"]["hi"]):
        axes[0].axvline(v, color=ST.INK_MUTED, lw=1.0, ls="--")
    for v in (-nu["sem"]["lo"], nu["sem"]["hi"]):
        axes[0].axhline(v, color=ST.INK_MUTED, lw=1.0, ls="--")
    for v in (-nu["comp"]["lo"], nu["comp"]["hi"]):
        axes[1].axvline(v, color=ST.INK_MUTED, lw=1.0, ls="--")
    for v in (-nu["sem"]["lo"], nu["sem"]["hi"]):
        axes[1].axhline(v, color=ST.INK_MUTED, lw=1.0, ls="--")
    axes[0].set_xlabel("z_lex (лексическое перекрытие)")
    axes[0].set_ylabel("z_sem (семантическая близость)")
    axes[1].set_xlabel("z_comp (коэффициент сжатия)")
    ylim = _axis_lims(e["z_sem"], nu["sem"]["lo"], nu["sem"]["hi"])
    axes[0].set_xlim(*_axis_lims(e["z_lex"], nu["lex"]["lo"], nu["lex"]["hi"]))
    axes[1].set_xlim(*_axis_lims(e["z_comp"], nu["comp"]["lo"], nu["comp"]["hi"]))
    for ax in axes:
        ax.set_ylim(*ylim)
    leg = axes[0].legend(loc="upper left", fontsize=8.5, markerscale=1.8)
    for lh in leg.legend_handles:
        lh.set_alpha(1.0)
    fig.suptitle(f"Диагностическое пространство z (E1; границы зон ν, α={a})",
                 y=0.98)
    ST.savefig(fig, f"refer_v{a}_block2_F2A_z_scatter", subdir=sub)
    plt.close(fig)

    # T2B + F2C
    t2b = e.groupby(["family", "class"]).size().rename("n").reset_index()
    t2b["share"] = t2b.groupby("family")["n"].transform(lambda s: s / s.sum())
    ST.save_table(t2b, f"refer_v{a}_block2_class_by_family", markdown=True, subdir=sub)
    pv = (t2b.pivot(index="family", columns="class", values="share")
          .reindex(FAM).reindex(columns=D.CLASS_ORDER).fillna(0))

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
    ax.set_title(f"Диагностические классы по семействам методов (E1, α={a})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2,
              fontsize=8)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ST.savefig(fig, f"refer_v{a}_block2_F2C_classes_by_family", subdir=sub)
    plt.close(fig)


# ── Блок 3 ────────────────────────────────────────────────────────────────

def render_block3(b3, prof, a, sub):
    b = rediagnose(b3, prof)
    rows = []
    for (mdl, mode), g in b.groupby(["model_label", "mode"]):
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
    ST.save_table(t3a, f"refer_v{a}_block3_modes_summary", markdown=True, subdir=sub)

    xpos = {m: i for i, m in enumerate(D.MODE_ORDER)}
    offsets = np.linspace(-0.22, 0.22, len(D.MODEL_ORDER))

    # F3A (Q по режимам — α-инвариантна, перемаркирована)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for off, mdl in zip(offsets, D.MODEL_ORDER):
        sub_t = t3a[t3a["model"] == mdl]
        x = [xpos[m] + off for m in sub_t["mode"]]
        ax.plot(x, sub_t["mean_q"], color=ST.MODEL_COLORS[mdl], alpha=0.35,
                lw=1.2, zorder=1)
        ax.errorbar(x, sub_t["mean_q"],
                    yerr=[sub_t["mean_q"] - sub_t["ci_lo"],
                          sub_t["ci_hi"] - sub_t["mean_q"]],
                    fmt=ST.MODEL_MARKERS[mdl], color=ST.MODEL_COLORS[mdl],
                    ms=6.5, lw=0, elinewidth=1.4, capsize=2.5, zorder=3, label=mdl)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["E1\nбез КС, без ОС", "E2\nКС, без ОС",
                        "E3\nбез КС, ОС", "E4\nКС + ОС"])
    ax.set_ylabel(f"Средняя Q (профиль α={a}, ruRoberta)")
    ax.set_title(f"Метрика Q по режимам E1–E4 (α={a}; Q α-инвариантна)")
    ax.legend(loc="upper left", ncols=2)
    ST.savefig(fig, f"refer_v{a}_block3_F3A_q_by_mode", subdir=sub)
    plt.close(fig)

    # F3B (доля c1 по режимам — зависит от α)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for off, mdl in zip(offsets, D.MODEL_ORDER):
        sub_t = t3a[t3a["model"] == mdl]
        x = [xpos[m] + off for m in sub_t["mode"]]
        ax.plot(x, sub_t["share_c1"] * 100, color=ST.MODEL_COLORS[mdl],
                alpha=0.35, lw=1.2, zorder=1)
        ax.plot(x, sub_t["share_c1"] * 100, ST.MODEL_MARKERS[mdl],
                color=ST.MODEL_COLORS[mdl], ms=6.5, zorder=3, label=mdl)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["E1\nбез КС, без ОС", "E2\nКС, без ОС",
                        "E3\nбез КС, ОС", "E4\nКС + ОС"])
    ax.set_ylabel("Доля рефератов в целевой зоне (c1), %")
    ax.set_title(f"Достижение целевой зоны по режимам E1–E4 (α={a})")
    ax.legend(loc="upper left", ncols=2)
    ST.savefig(fig, f"refer_v{a}_block3_F3B_c1_by_mode", subdir=sub)
    plt.close(fig)

    # T3B: парные тесты по Q (α-инвариантны)
    COMPARISONS = [("E2", "E1"), ("E3", "E1"), ("E4", "E1"),
                   ("E4", "E2"), ("E4", "E3")]
    test_rows = []
    for treat, base_m in COMPARISONS:
        fam = []
        for mdl in D.MODEL_ORDER:
            g = b[b["model_label"] == mdl]
            pv = S.paired_frame(g, "mode", base_m, treat)
            if len(pv) < 10:
                continue
            r = S.wilcoxon_paired(pv[base_m].values, pv[treat].values)
            r.update({"comparison": f"{treat}−{base_m}", "model": mdl})
            fam.append(r)
        adj = S.holm([r["p"] for r in fam])
        for r, pa in zip(fam, adj):
            r["p_holm"], r["sig"] = pa, S.stars(pa)
        test_rows += fam
    t3b = pd.DataFrame(test_rows)[["comparison", "model", "n_pairs", "mean_base",
                                   "mean_treat", "delta_abs", "delta_rel_pct",
                                   "p", "p_holm", "r_rb", "sig"]]
    ST.save_table(t3b, f"refer_v{a}_block3_paired_tests", markdown=True, subdir=sub)


# ── Блок 4 ────────────────────────────────────────────────────────────────

def render_block4(b4, prof, a, sub):
    b = rediagnose(b4, prof)
    rows = []
    for (mdl, tm), g in b.groupby(["model_label", "terms_method"]):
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
    ST.save_table(t4a, f"refer_v{a}_block4_terms_summary", markdown=True, subdir=sub)
    ST.save_table(macro4, f"refer_v{a}_block4_terms_macro", markdown=True, subdir=sub)

    order4 = macro4.sort_values("mean_q", ascending=True)["terms_method"].tolist()
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for yi, tm in enumerate(order4):
        sub_t = t4a[t4a["terms_method"] == tm]
        for mdl in D.MODEL_ORDER:
            row = sub_t[sub_t["model"] == mdl]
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
    ax.set_xlabel(f"Средняя Q в режиме E4 (профиль α={a})")
    ax.set_title("Ablation источника терминов в контуре обратной связи\n"
                 f"(α={a}; маркеры — модели; чёрная черта — среднее)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ST.savefig(fig, f"refer_v{a}_block4_F4A_terms_ablation", subdir=sub)
    plt.close(fig)

    # T4B: dep_tree против источников (парный Wilcoxon по Q — α-инвариант)
    test_rows = []
    for mdl in D.MODEL_ORDER:
        g = b[b["model_label"] == mdl]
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
            r["p_holm"], r["sig"] = pa, S.stars(pa)
        test_rows += fam
    t4b = pd.DataFrame(test_rows)[["model", "vs", "n_pairs", "mean_base",
                                   "mean_treat", "delta_abs", "delta_rel_pct",
                                   "p", "p_holm", "r_rb", "sig"]]
    t4b = t4b.rename(columns={"mean_base": "mean_q_vs",
                              "mean_treat": "mean_q_dep_tree"})
    ST.save_table(t4b, f"refer_v{a}_block4_paired_tests", markdown=True, subdir=sub)


# ── Блок 5 (α-инвариант: best-so-far, выживаемость; перемаркировка) ───────

def render_block5(b5, traj, a, sub):
    tj5 = traj[traj["run_id"].isin(b5["run_id"])].sort_values(["run_id", "iteration"])

    def run_features(g):
        q = g["q"].values
        return pd.Series({"length": len(q), "q0": q[0], "q_best": q.max(),
                          "best_ne_last": int(q.argmax()) != len(q) - 1,
                          "nonmonotone": bool((np.diff(q) < 0).any()) if len(q) > 1 else False,
                          "gain": q.max() - q[0]})
    feats = (tj5.groupby("run_id").apply(run_features, include_groups=False)
             .reset_index().merge(b5[["run_id", "mode", "stop_reason"]], on="run_id"))

    T_MAX = 5
    xs = np.arange(T_MAX)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
    fig.subplots_adjust(wspace=0.28)
    for mode in ["E3", "E4"]:
        ids = feats.loc[feats["mode"] == mode, "run_id"]
        lengths = feats.loc[feats["mode"] == mode, "length"].values
        c = ST.MODE_COLORS[mode]
        share_active = [float((lengths > t).mean()) for t in xs]
        axes[0].plot(xs, [s * 100 for s in share_active],
                     marker=ST.MODE_MARKERS[mode], color=c,
                     label=f"{mode} (N={len(lengths)})")
        for t in xs:
            axes[0].annotate(f"{int((lengths > t).sum())}",
                             (t, share_active[t] * 100),
                             textcoords="offset points", xytext=(0, 7),
                             ha="center", fontsize=7.5, color=c)
        gtr = tj5[tj5["run_id"].isin(ids)]
        bs = (gtr.pivot(index="run_id", columns="iteration", values="q")
              .reindex(ids).cummax(axis=1).reindex(columns=range(T_MAX)).ffill(axis=1))
        axes[1].plot(xs, [bs[t].mean() for t in xs], marker=ST.MODE_MARKERS[mode],
                     color=c, label=f"{mode} (best-so-far)")
        axes[1].fill_between(xs, [bs[t].quantile(.25) for t in xs],
                             [bs[t].quantile(.75) for t in xs], color=c,
                             alpha=0.13, lw=0)
    axes[0].set_title("Доля прогонов, ещё активных на итерации t\n(подписи — число активных)")
    axes[0].set_ylabel("Доля активных, %")
    axes[0].set_ylim(0, 105)
    axes[1].set_title("Средний best-so-far Q* к итерации t (IQR)")
    axes[1].set_ylabel(f"Q* (профиль α={a})")
    for ax in axes:
        ax.set_xlabel("Итерация t")
        ax.set_xticks(xs)
        ax.legend(loc="best", fontsize=8.5)
    fig.suptitle(f"Динамика итерационного процесса (E3 и E4·dep-trees, α={a})", y=1.03)
    ST.savefig(fig, f"refer_v{a}_block5_F5A_q_dynamics", subdir=sub)
    plt.close(fig)

    summ = []
    for mode, g in feats.groupby("mode"):
        multi = g[g["length"] > 1]
        summ.append({"mode": mode, "n_runs": len(g),
                     "mean_length": round(g["length"].mean(), 2),
                     "share_len1": round((g["length"] == 1).mean(), 4),
                     "share_nonmonotone_len>1": round(multi["nonmonotone"].mean(), 4),
                     "share_best_ne_last_len>1": round(multi["best_ne_last"].mean(), 4),
                     "mean_gain": round(g["gain"].mean(), 4)})
    ST.save_table(pd.DataFrame(summ), f"refer_v{a}_block5_trajectory_summary",
                  markdown=True, subdir=sub)


README = """# Альтернативные версии артефактов Главы 4 под α={a}

Профиль: **{pid}** (ruRoberta, α={a}). Канонический анализ — на α=15
(`../` / основной каталог). Здесь — те же рисунки и таблицы, пересчитанные
под α={a}.

**Важно — Q α-инвариантна.** Тройка ruRoberta-профилей делит μ/σ и ядра h/β;
α задаёт только пороги классификации. Поэтому всё, что опирается на Q, при
α={a} **численно совпадает с α=15** (перемаркировано под α, значения те же):
- рисунки: block1_F1A, block3_F3A, block4_F4A, block5_F5A (best-so-far);
- таблицы: колонки mean_q/median_q, block3_paired_tests, block4_paired_tests,
  block1_paired_llm_vs_baselines (парные тесты по Q).

**Реально меняются с α** (границы зон ν и классификация):
- рисунки: block2_F2A (границы зон), block2_F2C и block3_F3B (классы/доля c1);
- таблицы: колонка share_c1 (block1/3/4), block2_class_by_family.

Сгенерировано `analysis/render_alpha_variants.py`.
"""


def main():
    ST.apply_style()
    ctx = build_base()
    for a in ALPHAS:
        sub = f"v{a}"
        prof = Q.load_alpha_profile(a)
        render_block1(ctx["e1_all"], prof, a, sub)
        render_block2(ctx["e1_all"], prof, a, sub)
        render_block3(ctx["b3"], prof, a, sub)
        render_block4(ctx["b4"], prof, a, sub)
        render_block5(ctx["b5"], ctx["traj"], a, sub)
        for base_dir in (ST.FIGURES_DIR, ST.TABLES_DIR):
            (base_dir / sub / "README.md").write_text(
                README.format(a=a, pid=Q.ALPHA_PROFILE_FILES[a]), encoding="utf-8")
        n_fig = len(list((ST.FIGURES_DIR / sub).glob("*.png")))
        n_tab = len(list((ST.TABLES_DIR / sub).glob("*.csv")))
        print(f"α={a}: рисунков {n_fig}, таблиц {n_tab} → results/*/{sub}/")
    print("[done]")


if __name__ == "__main__":
    main()
