"""figures.py — построители Plotly-фигур (чистые функции → go.Figure).

Вся математика — через `src.q_kernel`; здесь только визуализация. Тестируются на
синтетических DataFrame без БД и браузера.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src import q_kernel as qk
from .styling import CLASS_COLORS, CLASS_NAMES, model_short_label


def _q_c1_suffix(df) -> str:
    """'  Q̄=.. c1=..%' — средний Q и доля целевой зоны для набора точек."""
    if df is None or len(df) == 0 or "diag_class" not in df.columns:
        return ""
    q = float(df["q_inf"].mean()) if "q_inf" in df.columns else float("nan")
    pct = float((df["diag_class"] == "c1").mean() * 100.0)
    return f"  Q̄={q:.3f}  c1={pct:.0f}%"


def kernel_shapes(h_lex: float, h_sem: float, h_comp: float, beta: float,
                  q_thr: dict[str, float]) -> go.Figure:
    """Три панели q(z) по осям с порогом q_thr, ν-линиями и зоной нарушения."""
    z = np.linspace(-4.0, 6.0, 501)
    panels = [
        ("z_lex (h=%.1f)" % h_lex, h_lex, q_thr.get("lex")),
        ("z_sem (h=%.1f)" % h_sem, h_sem, q_thr.get("sem")),
        ("z_comp (h=%.1f)" % h_comp, h_comp, q_thr.get("comp")),
    ]
    fig = make_subplots(rows=1, cols=3, subplot_titles=[p[0] for p in panels])
    for col, (title, h, qt) in enumerate(panels, 1):
        qv = np.array([qk.phi(float(zi), h, beta) for zi in z])
        fig.add_trace(go.Scatter(x=z, y=qv, mode="lines",
                                 line=dict(color="#333", width=2), showlegend=False,
                                 hovertemplate="z=%{x:.2f}  q=%{y:.3f}<extra></extra>"),
                      row=1, col=col)
        if qt is not None:
            viol = qv < qt
            if viol.any():
                fig.add_trace(go.Scatter(
                    x=np.concatenate([z[viol], z[viol][::-1]]),
                    y=np.concatenate([qv[viol], np.full(viol.sum(), qt)[::-1]]),
                    fill="toself", fillcolor="rgba(214,39,40,0.18)",
                    line=dict(width=0), showlegend=False, hoverinfo="skip"),
                    row=1, col=col)
            fig.add_hline(y=qt, line=dict(color="#d62728", width=1.2, dash="dash"),
                          annotation_text=f"q_thr={qt:.3f}", annotation_font_size=10,
                          row=1, col=col)
            lo, hi = qk.solve_nu_bounds(h, beta, qt)
            for nu in (-lo, hi):
                fig.add_vline(x=nu, line=dict(color="#d62728", width=1.1, dash="dot"),
                              annotation_text=f"ν={nu:.2f}", annotation_font_size=9,
                              row=1, col=col)
        fig.add_vline(x=0, line=dict(color="#bbb", width=1), row=1, col=col)
    fig.update_layout(height=300, margin=dict(l=40, r=10, t=50, b=35),
                      plot_bgcolor="white", paper_bgcolor="white")
    fig.update_yaxes(range=[-0.04, 1.12], gridcolor="#eee", tickformat=".2f")
    fig.update_xaxes(gridcolor="#eee", zeroline=False)
    return fig


def probe_bar(q_lex: float, q_sem: float, q_comp: float,
              q_thr: dict[str, float]) -> go.Figure:
    """Бар-чарт покомпонентных q с пунктиром q_thr (красный — нарушение)."""
    labels = ["q_lex", "q_sem", "q_comp"]
    vals = [q_lex, q_sem, q_comp]
    thrs = [q_thr.get("lex"), q_thr.get("sem"), q_thr.get("comp")]
    colors = ["#d62728" if (t is not None and v < t) else "#5b9bd5"
              for v, t in zip(vals, thrs)]
    fig = go.Figure(go.Bar(x=labels, y=vals, marker_color=colors,
                           marker_line_color="#333", marker_line_width=0.8,
                           text=[f"{v:.3f}" for v in vals], textposition="outside"))
    for i, t in enumerate(thrs):
        if t is not None:
            fig.add_shape(type="line", x0=i - 0.4, x1=i + 0.4, y0=t, y1=t,
                          line=dict(color="#111", width=1.5, dash="dash"))
    fig.update_layout(title=dict(text="q-компоненты", font=dict(size=12)),
                      yaxis=dict(range=[0, 1.18], gridcolor="#eee"),
                      plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=40, r=10, t=40, b=30), height=300, showlegend=False)
    return fig


def density_grid_figure(df_model, df_oa, profile, selected_doc=None) -> go.Figure:
    """Density-плот одной модели: контур OA + scatter по классам + ν-линии + маргиналы."""
    fig = make_subplots(rows=2, cols=2, column_widths=[0.82, 0.18],
                        row_heights=[0.18, 0.82], shared_xaxes=True,
                        shared_yaxes=True, horizontal_spacing=0.02,
                        vertical_spacing=0.02)
    if df_oa is not None and len(df_oa) > 0:
        fig.add_trace(go.Histogram2dContour(
            x=df_oa["z_lex"], y=df_oa["z_sem"], colorscale="Blues",
            showscale=False, opacity=0.25, hoverinfo="skip", ncontours=8,
            showlegend=False), row=2, col=1)

    for cls in sorted(CLASS_COLORS):
        d = df_model[df_model["diag_class"] == cls]
        if len(d) == 0:
            continue
        fig.add_trace(go.Scatter(
            x=d["z_lex"], y=d["z_sem"], mode="markers",
            marker=dict(color=CLASS_COLORS[cls], size=5, opacity=0.75),
            name=f"{cls}: {CLASS_NAMES.get(cls, '')}",
            customdata=d[["doc_id", "q_inf", "z_comp"]].values,
            hovertemplate=("doc=%{customdata[0]}<br>z_lex=%{x:.2f} z_sem=%{y:.2f}"
                           "<br>z_comp=%{customdata[2]:.2f}<br>"
                           f"{cls}: {CLASS_NAMES.get(cls, '')}<br>"
                           "Q=%{customdata[1]:.3f}<extra></extra>"),
            showlegend=False), row=2, col=1)

    if selected_doc is not None:
        sel = df_model[df_model["doc_id"] == selected_doc]
        if len(sel) > 0:
            fig.add_trace(go.Scatter(x=sel["z_lex"], y=sel["z_sem"], mode="markers",
                          marker=dict(color="red", size=14, symbol="x",
                                      line=dict(width=2, color="black")),
                          showlegend=False, hoverinfo="skip"), row=2, col=1)

    if profile is not None and profile.nu:
        ls = dict(color="#2ca02c", width=1.0, dash="dash")
        fig.add_vline(x=-profile.nu["lex"].lo, line=ls, row=2, col=1)
        fig.add_vline(x=profile.nu["lex"].hi, line=ls, row=2, col=1)
        fig.add_hline(y=-profile.nu["sem"].lo, line=ls, row=2, col=1)
        fig.add_hline(y=profile.nu["sem"].hi, line=dict(color="#2ca02c", width=1.0,
                      dash="dot"), row=2, col=1)

    fig.add_trace(go.Histogram(x=df_model["z_lex"], nbinsx=40,
                  marker_color="#9bc6ed", showlegend=False), row=1, col=1)
    fig.add_trace(go.Histogram(y=df_model["z_sem"], nbinsy=40,
                  marker_color="#9bc6ed", showlegend=False), row=2, col=2)

    label = model_short_label(df_model["model"].iloc[0]) if len(df_model) else ""
    fig.update_layout(title=dict(text=label + _q_c1_suffix(df_model), font=dict(size=12)),
                      margin=dict(l=40, r=10, t=35, b=35), plot_bgcolor="white",
                      paper_bgcolor="white", height=380)
    fig.update_xaxes(gridcolor="#eee", zeroline=True, zerolinewidth=0.5)
    fig.update_yaxes(gridcolor="#eee", zeroline=True, zerolinewidth=0.5)
    fig.update_yaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(showticklabels=False, row=2, col=2)
    return fig


# Размер точек на эталонном графике ОТ–АР — подобрать здесь.
REF_MARKER_SIZE = 7


def reference_distribution(df_oa, profile, point=None,
                           point_label="реферат") -> go.Figure:
    """Эталонное распределение ОТ–АР в (z_lex, z_sem): плотность + точки + ν-линии.

    Точки окрашены по диагностическому классу; в легенде — доля каждого класса.
    point=(z_lex, z_sem) — опционально нанести обработанный реферат (для «Ручного
    анализа»). df_oa должен содержать z_lex/z_sem (после classify_df); при наличии
    diag_class точки красятся по классу, иначе — единым цветом.
    """
    fig = go.Figure()
    n = 0 if df_oa is None else len(df_oa)
    if n > 0:
        fig.add_trace(go.Histogram2dContour(
            x=df_oa["z_lex"], y=df_oa["z_sem"], colorscale="Blues",
            showscale=False, opacity=0.3, ncontours=10, hoverinfo="skip",
            showlegend=False))
        if "diag_class" in df_oa.columns:
            for cls in sorted(CLASS_COLORS):
                d = df_oa[df_oa["diag_class"] == cls]
                if len(d) == 0:
                    continue
                pct = 100.0 * len(d) / n
                cd = d[["doc_id"]].values if "doc_id" in d.columns else None
                fig.add_trace(go.Scatter(
                    x=d["z_lex"], y=d["z_sem"], mode="markers",
                    marker=dict(color=CLASS_COLORS[cls], size=REF_MARKER_SIZE,
                                opacity=0.8, line=dict(width=0.5, color="#555")),
                    name=f"{cls}: {CLASS_NAMES.get(cls, '')} — {pct:.0f}% ({len(d)})",
                    customdata=cd,
                    hovertemplate=(f"ОТ–АР · {cls}<br>z=(%{{x:.2f}}, %{{y:.2f}})"
                                   "<extra></extra>")))
        else:
            fig.add_trace(go.Scatter(
                x=df_oa["z_lex"], y=df_oa["z_sem"], mode="markers",
                marker=dict(color="#e3c000", size=REF_MARKER_SIZE, opacity=0.7,
                            line=dict(width=0.5, color="#7a6a00")),
                name="ОТ–АР (эталон)",
                hovertemplate="ОТ–АР<br>z=(%{x:.2f}, %{y:.2f})<extra></extra>"))
    if profile is not None and profile.nu:
        ls = dict(color="#2ca02c", width=1.2, dash="dash")
        fig.add_vline(x=-profile.nu["lex"].lo, line=ls)
        fig.add_vline(x=profile.nu["lex"].hi, line=ls)
        fig.add_hline(y=-profile.nu["sem"].lo, line=ls)
        fig.add_hline(y=profile.nu["sem"].hi,
                      line=dict(color="#2ca02c", width=1.2, dash="dot"))
    if point is not None:
        fig.add_trace(go.Scatter(
            x=[point[0]], y=[point[1]], mode="markers+text",
            marker=dict(color="red", size=16, symbol="x",
                        line=dict(width=2, color="black")),
            text=[point_label], textposition="top center", name=point_label,
            hovertemplate=point_label + "<br>z=(%{x:.2f}, %{y:.2f})<extra></extra>"))
    fig.update_layout(
        title=dict(text="Эталонное распределение ОТ–АР (z_lex, z_sem)"
                   + _q_c1_suffix(df_oa), font=dict(size=13)),
        xaxis_title="z_lex", yaxis_title="z_sem",
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=40, r=10, t=40, b=35), height=440,
        legend=dict(font=dict(size=10)))
    fig.update_xaxes(gridcolor="#eee", zeroline=True, zerolinewidth=0.5)
    fig.update_yaxes(gridcolor="#eee", zeroline=True, zerolinewidth=0.5)
    return fig


def scatter_3d(df, selected_doc=None, color_by="model") -> go.Figure:
    """3D-облако z_lex × z_sem × z_comp. По умолчанию цвет по МОДЕЛЯМ (color_by)."""
    fig = go.Figure()
    if color_by == "model":
        for m in sorted(df["model"].unique()):
            d = df[df["model"] == m]
            fig.add_trace(go.Scatter3d(
                x=d["z_lex"], y=d["z_sem"], z=d["z_comp"], mode="markers",
                marker=dict(size=3, opacity=0.7), name=model_short_label(m),
                customdata=d[["doc_id", "q_inf", "diag_class"]].values,
                hovertemplate=("doc=%{customdata[0]}<br>z=(%{x:.2f},%{y:.2f},%{z:.2f})"
                               "<br>Q=%{customdata[1]:.3f} %{customdata[2]}<extra></extra>")))
    else:
        for cls in sorted(CLASS_COLORS):
            d = df[df["diag_class"] == cls]
            if len(d) == 0:
                continue
            fig.add_trace(go.Scatter3d(
                x=d["z_lex"], y=d["z_sem"], z=d["z_comp"], mode="markers",
                marker=dict(size=3, color=CLASS_COLORS[cls], opacity=0.7),
                name=f"{cls}: {CLASS_NAMES.get(cls, '')}",
                customdata=d[["doc_id", "q_inf"]].values,
                hovertemplate=("doc=%{customdata[0]}<br>z=(%{x:.2f},%{y:.2f},%{z:.2f})"
                               "<br>Q=%{customdata[1]:.3f}<extra></extra>")))
    if selected_doc is not None:
        sel = df[df["doc_id"] == selected_doc]
        if len(sel) > 0:
            fig.add_trace(go.Scatter3d(x=sel["z_lex"], y=sel["z_sem"], z=sel["z_comp"],
                          mode="markers", marker=dict(size=7, color="red", symbol="x"),
                          showlegend=False))
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0),
                      scene=dict(xaxis_title="z_lex", yaxis_title="z_sem",
                                 zaxis_title="z_comp"))
    return fig
