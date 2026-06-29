"""app.py — Dash-приложение TSM (3 вкладки). Часть TSM, порт 8050.

Вкладки: «Анализ моделей» (сетка density по моделям из БД), «Ядро и проба»
(формы q(z) + интерактивный зонд), «Ручной анализ» (ОТ/СР/АР → диагноз).
Вся математика — через `src.q_kernel`/`calibration`/`service`.
"""

from __future__ import annotations

import io
import traceback

import pandas as pd
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from src import db
from src import q_kernel as qk
from src import service
from src.config import settings
from src.profile import CalibrationProfile, list_profiles, save_profile

from . import data, figures, styling

app = Dash(__name__, suppress_callback_exceptions=True, title="TSM Dashboard")
server = app.server

_INPUT = {"width": "90px"}
_LBL = {"fontSize": "12px", "marginRight": "6px"}


def _num(id_, value, **kw):
    return dcc.Input(id=id_, type="number", value=value, style=_INPUT, **kw)


def _dropdown(id_, options, value):
    return dcc.Dropdown(id=id_, options=[{"label": o, "value": o} for o in options],
                        value=value, clearable=False, style={"width": "150px"})


# ── Вкладка 1: анализ моделей ────────────────────────────────────────────
_settings = html.Div([
    html.Div([html.Span("source", style=_LBL), _num("in-source", "480"),
              html.Span("  tag", style=_LBL), dcc.Input(id="in-tag", value="",
              style=_INPUT)], style={"marginBottom": "6px"}),
    html.Div([
        html.Span("lex", style=_LBL), _dropdown("dd-lex", styling.LEX_MODES, "rougeL"),
        _dropdown("dd-lex-m", ["p", "r", "f"], "p"),
        html.Span("  sem", style=_LBL), _dropdown("dd-sem", styling.SEM_MODES, "bertscore"),
        _dropdown("dd-sem-m", ["p", "r", "f"], "f"),
        html.Span("  сжатие", style=_LBL), _dropdown("dd-comp", styling.COMP_UNITS, "chars"),
    ], style={"display": "flex", "alignItems": "center", "gap": "6px",
              "flexWrap": "wrap", "marginBottom": "6px"}),
    html.Div([
        html.Span("α%", style=_LBL), _num("in-alpha", 20.0, min=1, max=49, step=1),
        html.Span("  h_sem", style=_LBL), _num("in-hsem", 2.0, min=1, max=8, step=0.1),
        html.Span("  h_comp", style=_LBL), _num("in-hcomp", 1.5, min=1, max=8, step=0.1),
        html.Span("  β", style=_LBL), _num("in-beta", 2.0, min=0.1, max=8, step=0.1),
        html.Span("  колонок", style=_LBL), _num("in-cols", 3, min=1, max=6, step=1),
    ], style={"display": "flex", "alignItems": "center", "gap": "4px",
              "flexWrap": "wrap", "marginBottom": "6px"}),
    html.Div([
        html.Button("Применить", id="btn-apply", n_clicks=0),
        dcc.Dropdown(id="dd-models", multi=True, placeholder="модели (после загрузки)",
                     style={"minWidth": "320px"}),
    ], style={"display": "flex", "alignItems": "center", "gap": "10px",
              "marginBottom": "6px"}),
    html.Div([
        dcc.Input(id="in-profile-label", placeholder="имя профиля", style={"width": "160px"}),
        html.Button("Сохранить профиль", id="btn-save"),
        html.Button("Пересчитать+перезаписать (ОТ–АР)", id="btn-recompute"),
        html.Span(id="span-action", style={"fontSize": "12px", "color": "#666"}),
    ], style={"display": "flex", "alignItems": "center", "gap": "10px"}),
], style={"padding": "8px", "background": "#f8f9fa", "borderRadius": "6px"})

tab_models = dcc.Tab(label="Анализ моделей", value="tab-models", children=[
    _settings,
    html.Div(id="div-calib-stats", style={"padding": "8px 4px", "fontSize": "12px",
             "fontFamily": "monospace", "whiteSpace": "pre-wrap"}),
    dcc.Checklist(id="chk-3d", options=[{"label": " 3D-график", "value": "on"}], value=[]),
    html.Div(id="div-3d"),
    html.Div(id="div-grid", style={"display": "grid", "gap": "10px"}),
    html.Div(id="div-info", style={"padding": "10px", "marginTop": "10px",
             "borderTop": "1px solid #eee"}),
    dcc.Store(id="store-df"), dcc.Store(id="store-profile"),
    dcc.Store(id="store-doc"),
])

# ── Вкладка 2: ядро и проба ──────────────────────────────────────────────
tab_kernel = dcc.Tab(label="Ядро и проба", value="tab-kernel", children=[
    html.Div([
        html.Span("h_lex", style=_LBL), _num("k-hlex", 1.0, min=1, max=8, step=0.1),
        html.Span("  h_sem", style=_LBL), _num("k-hsem", 2.0, min=1, max=8, step=0.1),
        html.Span("  h_comp", style=_LBL), _num("k-hcomp", 1.5, min=1, max=8, step=0.1),
        html.Span("  β", style=_LBL), _num("k-beta", 2.0, min=0.1, max=8, step=0.1),
    ], style={"display": "flex", "alignItems": "center", "gap": "4px",
              "padding": "8px", "flexWrap": "wrap"}),
    html.Div("Пороги q_thr берутся из последней калибровки (вкладка «Анализ моделей»).",
             style={"fontSize": "11px", "color": "#888", "padding": "0 8px"}),
    dcc.Graph(id="graph-kernel"),
    html.Div([
        html.Div([html.Span("z_lex"), dcc.Slider(id="sl-zlex", min=-4, max=6, step=0.1,
                  value=0.0, marks=None, tooltip={"placement": "bottom"})]),
        html.Div([html.Span("z_sem"), dcc.Slider(id="sl-zsem", min=-4, max=6, step=0.1,
                  value=0.0, marks=None, tooltip={"placement": "bottom"})]),
        html.Div([html.Span("z_comp"), dcc.Slider(id="sl-zcomp", min=-4, max=6, step=0.1,
                  value=0.0, marks=None, tooltip={"placement": "bottom"})]),
    ], style={"padding": "8px"}),
    html.Div([dcc.Graph(id="graph-probe", style={"flex": "1"}),
              html.Div(id="div-probe", style={"width": "240px", "padding": "8px"})],
             style={"display": "flex", "gap": "10px"}),
])

# ── Вкладка 3: ручной анализ ─────────────────────────────────────────────
tab_manual = dcc.Tab(label="Ручной анализ", value="tab-manual", children=[
    html.Div([
        html.Span("Профиль:", style=_LBL),
        dcc.Dropdown(id="dd-profile-manual", style={"width": "260px"}),
    ], style={"padding": "8px", "display": "flex", "alignItems": "center"}),
    dcc.Textarea(id="ta-orig", placeholder="Оригинальный текст (ОТ)",
                 style={"width": "100%", "height": "120px"}),
    dcc.Textarea(id="ta-summ", placeholder="Реферат (СР)",
                 style={"width": "100%", "height": "80px"}),
    html.Button("Вычислить диагноз", id="btn-manual", n_clicks=0,
                style={"marginTop": "6px"}),
    html.Div(id="div-manual", style={"marginTop": "10px"}),
])

app.layout = html.Div([
    html.H3("TSM — дашборд диагностики качества рефератов"),
    dcc.Tabs(id="tabs", value="tab-models", children=[tab_models, tab_kernel, tab_manual]),
], style={"maxWidth": "1200px", "margin": "0 auto", "fontFamily": "system-ui"})


# ═══════════════ Callbacks: вкладка 1 ════════════════════════════════════

@app.callback(
    Output("store-df", "data"), Output("store-profile", "data"),
    Output("div-calib-stats", "children"), Output("dd-models", "options"),
    Output("dd-models", "value"),
    Input("btn-apply", "n_clicks"),
    State("in-source", "value"), State("in-tag", "value"),
    State("dd-lex", "value"), State("dd-lex-m", "value"),
    State("dd-sem", "value"), State("dd-sem-m", "value"), State("dd-comp", "value"),
    State("in-alpha", "value"), State("in-hsem", "value"),
    State("in-hcomp", "value"), State("in-beta", "value"),
    prevent_initial_call=True,
)
def update_pipeline(_n, source, tag, lex, lexm, sem, semm, comp, alpha,
                    h_sem, h_comp, beta):
    if not settings.db_dsn:
        return no_update, no_update, "DB_DSN не настроен — чтение метрик невозможно.", [], []
    try:
        lex_name, sem_name, comp_name = styling.resolve_metric_names(
            lex, lexm, sem, semm, comp)
        df = db.read_metrics_dataframe(settings.db_dsn, source, lex_name, sem_name,
                                       comp_name, tag=tag or None)
        if df.empty:
            return no_update, no_update, "Нет метрик для выбранной конвенции.", [], []
        profile, df_z = data.calibrate_and_classify(
            df, h_sem=float(h_sem), h_comp=float(h_comp), beta=float(beta),
            alpha=float(alpha), lex_mode=lex, rouge_measure=lexm, comp_unit=comp)
        models = sorted(df_z[df_z["comparison"] == "OT-SR"]["model"].unique())
        opts = [{"label": styling.model_short_label(m), "value": m} for m in models]
        return (df_z.to_json(orient="records"), profile.model_dump(),
                _calib_text(profile, lex_name, sem_name, comp_name),
                opts, models)
    except Exception:  # noqa: BLE001
        return no_update, no_update, f"Ошибка:\n{traceback.format_exc()}", [], []


def _calib_text(profile, lex_name, sem_name, comp_name) -> str:
    mu, sg, th = profile.mu, profile.sigma, profile.thresholds
    nu = profile.nu
    o = profile.meta.outliers.get("count", 0)
    return (
        f"Метрики: {lex_name} + {sem_name} + {comp_name}\n"
        f"N={profile.meta.corpus_size} (выбросов: {o})\n"
        f"μ=({mu.lex:.3f}, {mu.sem:.3f}, {mu.comp:.3f})  "
        f"σ=({sg.lex:.3f}, {sg.sem:.3f}, {sg.comp:.3f})\n"
        f"q_thr: lex={th.lex:.3f} sem={th.sem:.3f} comp={th.comp:.3f}\n"
        f"ν: lex=[-{nu['lex'].lo:.2f},+{nu['lex'].hi:.2f}] "
        f"sem=[-{nu['sem'].lo:.2f},+{nu['sem'].hi:.2f}] "
        f"comp=[-{nu['comp'].lo:.2f},+{nu['comp'].hi:.2f}]"
    )


def _load_df(json_str):
    return pd.read_json(io.StringIO(json_str), orient="records")


@app.callback(
    Output("div-grid", "children"), Output("div-grid", "style"),
    Input("store-df", "data"), Input("store-profile", "data"),
    Input("dd-models", "value"), Input("in-cols", "value"), Input("store-doc", "data"),
)
def render_grid(df_json, prof_dict, models, cols, doc):
    style = {"display": "grid", "gap": "10px",
             "gridTemplateColumns": f"repeat({int(cols or 3)}, 1fr)"}
    if not df_json or not prof_dict:
        return [html.Div("Нажмите «Применить».", style={"color": "#999"})], style
    df = _load_df(df_json)
    profile = CalibrationProfile.model_validate(prof_dict)
    df_oa = df[df["comparison"] == "OT-AR"]
    cards = []
    for m in (models or sorted(df[df["comparison"] == "OT-SR"]["model"].unique())):
        sub = df[(df["comparison"] == "OT-SR") & (df["model"] == m)]
        if sub.empty:
            continue
        fig = figures.density_grid_figure(sub, df_oa, profile, doc)
        cards.append(dcc.Graph(id={"type": "graph-2d", "index": m}, figure=fig))
    return cards, style


@app.callback(Output("store-doc", "data"),
              Input({"type": "graph-2d", "index": ALL}, "clickData"),
              prevent_initial_call=True)
def on_click(clicks):
    for cd in clicks:
        if cd:
            p = cd["points"][0]
            if "customdata" in p:
                return int(p["customdata"][0])
    return no_update


@app.callback(Output("div-info", "children"),
              Input("store-doc", "data"), State("store-df", "data"))
def info_panel(doc, df_json):
    if doc is None or not df_json:
        return html.Div("Кликните точку на графике.", style={"color": "#999"})
    df = _load_df(df_json)
    sub = df[(df["comparison"] == "OT-SR") & (df["doc_id"] == doc)].sort_values(
        "q_inf", ascending=False)
    rows = []
    for _, r in sub.iterrows():
        c = r["diag_class"]
        rows.append(html.Div(
            f"{styling.model_short_label(r['model'])}: {c} "
            f"({styling.CLASS_NAMES.get(c,'')}) | Q={r['q_inf']:.3f} | "
            f"z=({r['z_lex']:+.2f},{r['z_sem']:+.2f},{r['z_comp']:+.2f})",
            style={"fontSize": "12px", "color": styling.CLASS_COLORS.get(c, "#333")}))
    return html.Div([html.B(f"Документ {doc}"), *rows])


@app.callback(Output("div-3d", "children"),
              Input("chk-3d", "value"), State("store-df", "data"),
              Input("store-doc", "data"))
def toggle_3d(chk, df_json, doc):
    if "on" not in (chk or []) or not df_json:
        return None
    df = _load_df(df_json)
    return dcc.Graph(figure=figures.scatter_3d(df[df["comparison"] == "OT-SR"], doc))


@app.callback(Output("span-action", "children"),
              Input("btn-save", "n_clicks"), State("store-profile", "data"),
              State("in-profile-label", "value"), prevent_initial_call=True)
def do_save(_n, prof_dict, label):
    if not prof_dict:
        return "Нет калибровки для сохранения."
    profile = CalibrationProfile.model_validate(prof_dict)
    if label:
        profile.profile_id = styling.model_short_label(label) if False else label
        profile.label = label
    path = save_profile(profile, settings.profiles_dir)
    return f"Сохранён профиль: {path.name}"


@app.callback(Output("span-action", "children", allow_duplicate=True),
              Input("btn-recompute", "n_clicks"),
              State("in-source", "value"), State("in-tag", "value"),
              prevent_initial_call=True)
def do_recompute(_n, source, tag):
    if not settings.db_dsn:
        return "DB_DSN не настроен."
    try:
        n = data.recompute_overwrite(settings.db_dsn, source, "author", tag=tag or None)
        return f"Пересчитано и перезаписано пар ОТ–АР: {n}"
    except Exception as exc:  # noqa: BLE001
        return f"Ошибка пересчёта: {exc}"


# ═══════════════ Callbacks: вкладка 2 ════════════════════════════════════

def _q_thr(prof_dict):
    if not prof_dict or not prof_dict.get("thresholds"):
        return {}
    t = prof_dict["thresholds"]
    return {"lex": t["lex"], "sem": t["sem"], "comp": t["comp"]}


@app.callback(Output("graph-kernel", "figure"),
              Input("k-hlex", "value"), Input("k-hsem", "value"),
              Input("k-hcomp", "value"), Input("k-beta", "value"),
              Input("store-profile", "data"))
def update_kernel(hl, hs, hc, beta, prof_dict):
    return figures.kernel_shapes(float(hl or 1), float(hs or 2), float(hc or 1.5),
                                 float(beta or 2), _q_thr(prof_dict))


@app.callback(Output("graph-probe", "figure"), Output("div-probe", "children"),
              Input("sl-zlex", "value"), Input("sl-zsem", "value"),
              Input("sl-zcomp", "value"), Input("k-hlex", "value"),
              Input("k-hsem", "value"), Input("k-hcomp", "value"),
              Input("k-beta", "value"), Input("store-profile", "data"))
def update_probe(zl, zs, zc, hl, hs, hc, beta, prof_dict):
    zl, zs, zc = float(zl or 0), float(zs or 0), float(zc or 0)
    hl, hs, hc, beta = float(hl or 1), float(hs or 2), float(hc or 1.5), float(beta or 2)
    comp = qk.component_scores(zl, zs, zc, hl, hs, hc, beta)
    q = qk.combine_q(comp["q_lex"], comp["q_sem"], comp["q_comp"], comp["q_align"])
    q_thr = _q_thr(prof_dict)
    fig = figures.probe_bar(comp["q_lex"], comp["q_sem"], comp["q_comp"], q_thr)
    cls = "—"
    if prof_dict and prof_dict.get("nu"):
        nu = {ax: prof_dict["nu"][ax] for ax in ("lex", "sem", "comp")}
        cls = qk.classify(zl, zs, zc, nu)
    color = styling.CLASS_COLORS.get(cls, "#999")
    info = html.Div([
        html.Div(f"{cls} — {styling.CLASS_NAMES.get(cls, '')}",
                 style={"fontWeight": "bold", "color": color, "fontSize": "16px"}),
        html.Div(f"Q = {q:.4f}", style={"fontWeight": "bold", "marginTop": "6px"}),
        html.Div(f"z = ({zl:+.2f}, {zs:+.2f}, {zc:+.2f})",
                 style={"fontSize": "12px", "color": "#666"}),
        html.Div(f"q_align = {comp['q_align']:.3f}", style={"fontSize": "12px"}),
    ], style={"border": f"2px solid {color}", "borderRadius": "6px", "padding": "10px"})
    return fig, info


# ═══════════════ Callbacks: вкладка 3 ════════════════════════════════════

@app.callback(Output("dd-profile-manual", "options"),
              Input("tabs", "value"))
def fill_profiles(_tab):
    return [{"label": p.profile_id, "value": p.profile_id}
            for p in list_profiles(settings.profiles_dir)]


@app.callback(Output("div-manual", "children"),
              Input("btn-manual", "n_clicks"),
              State("dd-profile-manual", "value"),
              State("ta-orig", "value"), State("ta-summ", "value"),
              prevent_initial_call=True)
def manual_compute(_n, profile_id, orig, summ):
    if not profile_id:
        return html.Div("Выберите профиль.", style={"color": "#c00"})
    if not orig or not summ:
        return html.Div("Заполните ОТ и СР.", style={"color": "#c00"})
    try:
        from src.profile import load_profile
        profile = load_profile(settings.profiles_dir, profile_id)
        metrics, z, cls, q = service.diagnose_texts(profile, orig, summ)
    except Exception as exc:  # noqa: BLE001
        return html.Div(f"Ошибка: {exc}", style={"color": "#c00"})
    color = styling.CLASS_COLORS.get(cls, "#333")
    return html.Div([
        html.Div(f"{cls} — {styling.CLASS_NAMES.get(cls, '')}",
                 style={"fontWeight": "bold", "color": color, "fontSize": "16px"}),
        html.Div(f"Q = {q:.4f}", style={"fontWeight": "bold"}),
        html.Div(f"z = ({z.lex:+.2f}, {z.sem:+.2f}, {z.comp:+.2f})"),
        html.Div(f"метрики: lex={metrics.lex:.3f} sem={metrics.sem:.3f} "
                 f"comp={metrics.comp:.3f}", style={"fontSize": "12px", "color": "#666"}),
    ])
