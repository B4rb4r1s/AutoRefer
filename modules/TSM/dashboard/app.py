"""app.py — Dash-приложение TSM (3 вкладки). Часть TSM, порт 8050.

Вкладки: «Анализ моделей» (калибровка + сетка density по моделям из БД),
«Ядро и проба» (формы q(z) + интерактивный зонд), «Ручной анализ» (ОТ/СР → диагноз).
Вся математика — через `src.q_kernel`/`calibration`/`service`.
"""

from __future__ import annotations

import io
import traceback

import pandas as pd
import plotly.graph_objects as go
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

from src import db
from src import q_kernel as qk
from src import service
from src.encoder_cache import local_encoders
from src.config import settings
from src.profile import (CalibrationProfile, ProfileError, list_profiles,
                         load_profile, save_profile, catalog_lock, profile_path)

from . import data, figures, styling

app = Dash(__name__, suppress_callback_exceptions=True, title="TSM Dashboard")
server = app.server

AXES = ("lex", "sem", "comp")
_INPUT = {"width": "80px"}
_LBL = {"fontSize": "12px", "marginRight": "6px"}


def _num(id_, value, **kw):
    return dcc.Input(id=id_, type="number", value=value, style=_INPUT, **kw)


def _dropdown(id_, options, value):
    return dcc.Dropdown(id=id_, options=[{"label": o, "value": o} for o in options],
                        value=value, clearable=False, style={"width": "140px"})


def _load_df(json_str):
    return pd.read_json(io.StringIO(json_str), orient="records")


def _collapsible(title, text, color="#333"):
    """Разворачиваемый блок текста (html.Details)."""
    return html.Details([
        html.Summary(title, style={"cursor": "pointer", "fontWeight": "bold",
                     "fontSize": "12px", "color": color}),
        html.Div(text or "(пусто)", style={
            "whiteSpace": "pre-wrap", "fontSize": "12px", "maxHeight": "320px",
            "overflowY": "auto", "padding": "6px", "background": "#fafafa",
            "border": "1px solid #eee", "marginTop": "4px"}),
    ], style={"marginTop": "4px"})


# ── Вкладка 1: анализ моделей ────────────────────────────────────────────
_settings = html.Div([
    html.Div([html.Span("source", style=_LBL), _num("in-source", "480"),
              html.Span("  tag", style=_LBL), dcc.Input(id="in-tag", value="",
              style=_INPUT)], style={"marginBottom": "6px"}),
    # Выбор существующего профиля (графики перестраиваются под него).
    html.Div([
        html.Span("Профиль:", style=_LBL),
        dcc.Dropdown(id="dd-profile-models", placeholder="выбрать существующий…",
                     style={"width": "260px"}, clearable=True),
        html.Span("  (или задать конвенцию ниже и «Калибровать»)",
                  style={"fontSize": "11px", "color": "#888", "marginLeft": "6px"}),
    ], style={"display": "flex", "alignItems": "center", "marginBottom": "6px"}),
    html.Div([
        html.Span("lex", style=_LBL), _dropdown("dd-lex", styling.LEX_MODES, "rougeL"),
        _dropdown("dd-lex-m", ["p", "r", "f"], "p"),
        html.Span("  sem", style=_LBL), _dropdown("dd-sem", styling.SEM_MODES, "bertscore"),
        _dropdown("dd-sem-m", ["p", "r", "f"], "f"),
        html.Span("  сжатие", style=_LBL), _dropdown("dd-comp", styling.COMP_UNITS, "chars"),
    ], style={"display": "flex", "alignItems": "center", "gap": "6px",
              "flexWrap": "wrap", "marginBottom": "6px"}),
    # Параметры калибровки + кнопка «Калибровать».
    html.Div([
        html.Span("h_lex", style=_LBL), _num("in-hlex", 1.0, min=1, max=8, step=0.1),
        html.Span("  h_sem", style=_LBL), _num("in-hsem", 2.0, min=1, max=8, step=0.1),
        html.Span("  h_comp", style=_LBL), _num("in-hcomp", 1.5, min=1, max=8, step=0.1),
        html.Span("  β", style=_LBL), _num("in-beta", 2.0, min=0.1, max=8, step=0.1),
        html.Span("  α%", style=_LBL), _num("in-alpha", 20.0, min=1, max=49, step=1),
        html.Button("Калибровать", id="btn-calibrate", n_clicks=0,
                    style={"marginLeft": "8px"}),
    ], style={"display": "flex", "alignItems": "center", "gap": "4px",
              "flexWrap": "wrap", "marginBottom": "6px"}),
    # Параметры отображения + кнопка «Показать модели».
    html.Div([
        html.Span("колонок", style=_LBL), _num("in-cols", 3, min=1, max=6, step=1),
        html.Button("Показать модели", id="btn-show", n_clicks=0,
                    style={"marginLeft": "8px"}),
    ], style={"display": "flex", "alignItems": "center", "gap": "4px",
              "marginBottom": "6px"}),
    html.Details([
        html.Summary("Модели (после калибровки)", style={"cursor": "pointer",
                     "fontWeight": "bold", "fontSize": "13px"}),
        html.Div([
            html.Button("Выбрать все", id="btn-models-all", n_clicks=0),
            html.Button("Убрать все", id="btn-models-none", n_clicks=0,
                        style={"marginLeft": "6px"}),
        ], style={"margin": "6px 0"}),
        html.Div(id="div-model-groups", style={"marginTop": "6px"}),
    ], open=True, style={"marginBottom": "6px"}),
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
    dcc.Graph(id="graph-ref"),
    dcc.Checklist(id="chk-3d", options=[{"label": " 3D-график (по моделям)",
                  "value": "on"}], value=[]),
    html.Div(id="div-3d"),
    html.Div(id="div-grid", style={"display": "grid", "gap": "10px"}),
    html.Div(id="div-info", style={"padding": "10px", "marginTop": "10px",
             "borderTop": "1px solid #eee"}),
    dcc.Store(id="store-metrics"), dcc.Store(id="store-profile"),
    dcc.Store(id="store-classified"), dcc.Store(id="store-doc"),
])

# ── Вкладка 2: ядро и проба ──────────────────────────────────────────────
tab_kernel = dcc.Tab(label="Ядро и проба", value="tab-kernel", children=[
    html.Div([
        html.Span("h_lex", style=_LBL), _num("k-hlex", 1.0, min=1, max=8, step=0.1),
        html.Span("  h_sem", style=_LBL), _num("k-hsem", 2.0, min=1, max=8, step=0.1),
        html.Span("  h_comp", style=_LBL), _num("k-hcomp", 1.5, min=1, max=8, step=0.1),
        html.Span("  β", style=_LBL), _num("k-beta", 2.0, min=0.1, max=8, step=0.1),
        html.Span("  α%", style=_LBL), _num("k-alpha", 20.0, min=1, max=49, step=1),
    ], style={"display": "flex", "alignItems": "center", "gap": "4px",
              "padding": "8px", "flexWrap": "wrap"}),
    html.Div("μ/σ и выборка ОТ–АР берутся из последней калибровки (вкладка «Анализ "
             "моделей»); h/β/α здесь меняются интерактивно и пересчитывают q_thr/ν.",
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
    html.Div([
        html.Span("Целевая длина (слов):", style=_LBL),
        _num("in-target-words", None, min=1, step=1),
        html.Span(" — если задана, сжатие оценивается относительно цели, а не корпуса",
                  style={"fontSize": "11px", "color": "#888", "marginLeft": "6px"}),
    ], style={"marginTop": "6px", "display": "flex", "alignItems": "center"}),
    html.Button("Вычислить диагноз", id="btn-manual", n_clicks=0,
                style={"marginTop": "6px"}),
    html.Div(id="div-manual", style={"marginTop": "10px"}),
    dcc.Graph(id="graph-manual-ref"),
])

app.layout = html.Div([
    html.H3("TSM – дашборд диагностики качества рефератов"),
    dcc.Tabs(id="tabs", value="tab-models", children=[tab_models, tab_kernel, tab_manual]),
], style={"maxWidth": "1200px", "margin": "0 auto", "fontFamily": "system-ui"})


# ═══════════════ Вкладка 1: калибровка ═══════════════════════════════════

def _calib_text(profile, lex_name, sem_name, comp_name) -> str:
    mu, sg, th = profile.mu, profile.sigma, profile.thresholds
    nu, hp = profile.nu, profile.hyperparams
    o = profile.meta.outliers.get("count", 0)
    return (
        f"Метрики: {lex_name} + {sem_name} + {comp_name}\n"
        f"N={profile.meta.corpus_size} (выбросов: {o})\n"
        f"h=({hp.h_lex}, {hp.h_sem}, {hp.h_comp})  β={hp.beta}  α={hp.alpha}%\n"
        f"μ=({mu.lex:.3f}, {mu.sem:.3f}, {mu.comp:.3f})  "
        f"σ=({sg.lex:.3f}, {sg.sem:.3f}, {sg.comp:.3f})\n"
        f"q_thr: lex={th.lex:.3f} sem={th.sem:.3f} comp={th.comp:.3f}\n"
        f"ν: lex=[-{nu['lex'].lo:.2f},+{nu['lex'].hi:.2f}] "
        f"sem=[-{nu['sem'].lo:.2f},+{nu['sem'].hi:.2f}] "
        f"comp=[-{nu['comp'].lo:.2f},+{nu['comp'].hi:.2f}]"
    )


def _model_groups(models):
    """Сгруппированные сворачиваемые чекбоксы моделей (по версии ≈ методу KWE)."""
    groups: dict[str, list[str]] = {}
    for m in models:
        groups.setdefault(styling.model_group(m), []).append(m)
    children = []
    for g in sorted(groups):
        opts = [{"label": styling.model_short_label(m), "value": m}
                for m in sorted(groups[g])]
        children.append(html.Details([
            html.Summary(f"{g} ({len(opts)})",
                         style={"cursor": "pointer", "fontWeight": "bold"}),
            dcc.Checklist(id={"type": "model-check", "group": g}, options=opts,
                          value=[o["value"] for o in opts],
                          style={"marginLeft": "16px"}),
        ], open=True))
    return children


@app.callback(
    Output("store-metrics", "data"), Output("store-profile", "data"),
    Output("div-calib-stats", "children"), Output("div-model-groups", "children"),
    Output("graph-ref", "figure"),
    Input("btn-calibrate", "n_clicks"), Input("dd-profile-models", "value"),
    State("in-source", "value"), State("in-tag", "value"),
    State("dd-lex", "value"), State("dd-lex-m", "value"),
    State("dd-sem", "value"), State("dd-sem-m", "value"), State("dd-comp", "value"),
    State("in-hlex", "value"), State("in-hsem", "value"), State("in-hcomp", "value"),
    State("in-beta", "value"), State("in-alpha", "value"),
    prevent_initial_call=True,
)
def build_view(_n, selected_profile, source, tag, lex, lexm, sem, semm, comp,
               h_lex, h_sem, h_comp, beta, alpha):
    """Собрать вид под профиль: либо ЖИВАЯ калибровка («Калибровать»), либо ВЫБОР
    существующего профиля из списка (конвенция и μ/σ/ν берутся из него)."""
    empty = go.Figure()
    if not settings.db_dsn:
        return no_update, no_update, "DB_DSN не настроен – чтение метрик невозможно.", [], empty
    by_profile = ctx.triggered_id == "dd-profile-models"
    if by_profile and not selected_profile:      # очистили выбор — не пересобираем
        return no_update, no_update, no_update, no_update, no_update
    try:
        if by_profile:
            profile = load_profile(settings.profiles_dir, selected_profile)
            lex_name, sem_name, comp_name = styling.metric_names_from_convention(
                profile.metric_convention)
        else:
            lex_name, sem_name, comp_name = styling.resolve_metric_names(
                lex, lexm, sem, semm, comp)
        df = db.read_metrics_dataframe(settings.db_dsn, source, lex_name, sem_name,
                                       comp_name, tag=tag or None)
        if df.empty:
            return no_update, no_update, "Нет метрик для выбранной конвенции.", [], empty
        if not by_profile:
            profile = data.calibrate(
                df, h_lex=float(h_lex), h_sem=float(h_sem), h_comp=float(h_comp),
                beta=float(beta), alpha=float(alpha),
                lex_mode=lex, rouge_measure=lexm, comp_unit=comp)
            profile.meta.parameters["unverified_metric_source"] = True
        oa_z = data.classify_df(df[df["comparison"] == "OT-AR"], profile)
        models = sorted(df[df["comparison"] == "OT-SR"]["model"].unique())
        ref_fig = figures.reference_distribution(oa_z, profile)
        return (df.to_json(orient="records"), profile.model_dump(),
                _calib_text(profile, lex_name, sem_name, comp_name),
                _model_groups(models), ref_fig)
    except ProfileError as exc:
        return no_update, no_update, f"Профиль не загружен: {exc}", [], empty
    except Exception:  # noqa: BLE001
        return no_update, no_update, f"Ошибка:\n{traceback.format_exc()}", [], empty


@app.callback(
    Output({"type": "model-check", "group": ALL}, "value"),
    Input("btn-models-all", "n_clicks"), Input("btn-models-none", "n_clicks"),
    State({"type": "model-check", "group": ALL}, "options"),
    prevent_initial_call=True,
)
def toggle_all_models(_all, _none, all_options):
    """«Выбрать все» / «Убрать все» для сгруппированных чекбоксов моделей."""
    if ctx.triggered_id == "btn-models-all":
        return [[o["value"] for o in (opts or [])] for opts in all_options]
    return [[] for _ in all_options]


@app.callback(
    Output("store-classified", "data"),
    Input("btn-show", "n_clicks"),
    State("store-metrics", "data"), State("store-profile", "data"),
    State({"type": "model-check", "group": ALL}, "value"),
    prevent_initial_call=True,
)
def on_show(_n, metrics_json, prof_dict, checkvals):
    if not metrics_json or not prof_dict:
        return no_update
    df = _load_df(metrics_json)
    profile = CalibrationProfile.model_validate(prof_dict)
    selected = [m for sub in (checkvals or []) for m in (sub or [])]
    sr = df[df["comparison"] == "OT-SR"]
    if selected:
        sr = sr[sr["model"].isin(selected)]
    sel_df = pd.concat([df[df["comparison"] == "OT-AR"], sr], ignore_index=True)
    return data.classify_df(sel_df, profile).to_json(orient="records")


@app.callback(
    Output("div-grid", "children"), Output("div-grid", "style"),
    Input("store-classified", "data"), Input("in-cols", "value"),
    Input("store-doc", "data"), State("store-profile", "data"),
)
def render_grid(clf_json, cols, doc, prof_dict):
    style = {"display": "grid", "gap": "10px",
             "gridTemplateColumns": f"repeat({int(cols or 3)}, 1fr)"}
    if not clf_json or not prof_dict:
        return [html.Div("Калибруйте и нажмите «Показать модели».",
                style={"color": "#999"})], style
    df = _load_df(clf_json)
    profile = CalibrationProfile.model_validate(prof_dict)
    df_oa = df[df["comparison"] == "OT-AR"]
    cards = []
    for m in sorted(df[df["comparison"] == "OT-SR"]["model"].unique()):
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
              Input("store-doc", "data"), State("store-classified", "data"))
def info_panel(doc, clf_json):
    if doc is None or not clf_json:
        return html.Div("Кликните точку на графике.", style={"color": "#999"})
    df = _load_df(clf_json)
    sub = df[(df["comparison"] == "OT-SR") & (df["doc_id"] == doc)].sort_values(
        "q_inf", ascending=False)
    rows = []
    for _, r in sub.iterrows():
        c = r["diag_class"]
        rows.append(html.Div(
            f"{styling.model_short_label(r['model'])}: {c} "
            f"({styling.CLASS_NAMES.get(c, '')}) | Q={r['q_inf']:.3f} | "
            f"z=({r['z_lex']:+.2f},{r['z_sem']:+.2f},{r['z_comp']:+.2f})",
            style={"fontSize": "12px", "color": styling.CLASS_COLORS.get(c, "#333")}))

    # Развёрнутые тексты документа (оригинал + рефераты) из БД.
    blocks = []
    if settings.db_dsn:
        try:
            texts = db.read_document_texts(settings.db_dsn, int(doc))
            if texts.get("title"):
                blocks.append(html.Div(texts["title"], style={"fontStyle": "italic",
                              "fontSize": "12px", "margin": "6px 0"}))
            blocks.append(_collapsible("Оригинал (ОТ)", texts["original"], "#1f77b4"))
            for ab in texts["abstracts"]:
                blocks.append(_collapsible(f"Реферат — {ab['label']}", ab["text"], "#7a5c00"))
        except Exception as exc:  # noqa: BLE001
            blocks.append(html.Div(f"Тексты недоступны: {exc}",
                          style={"color": "#c00", "fontSize": "11px"}))
    return html.Div([html.B(f"Документ {doc}"), *rows,
                     html.Hr(style={"margin": "6px 0"}), *blocks])


@app.callback(Output("div-3d", "children"),
              Input("chk-3d", "value"), State("store-classified", "data"),
              Input("store-doc", "data"))
def toggle_3d(chk, clf_json, doc):
    if "on" not in (chk or []) or not clf_json:
        return None
    df = _load_df(clf_json)
    fig = figures.scatter_3d(df[df["comparison"] == "OT-SR"], doc, color_by="model")
    return dcc.Graph(figure=fig)


@app.callback(Output("span-action", "children"),
              Input("btn-save", "n_clicks"), State("store-profile", "data"),
              State("in-profile-label", "value"), prevent_initial_call=True)
def do_save(_n, prof_dict, label):
    if not prof_dict:
        return "Нет калибровки для сохранения."
    profile = CalibrationProfile.model_validate(prof_dict)
    if profile.meta.parameters.get("unverified_metric_source"):
        return ("У архивных метрик отсутствует ID энкодера. Для рабочего профиля "
                "откройте «Инструменты → Калибровка» и пересчитайте метрики на текстах.")
    if label:
        profile.profile_id = label
        profile.label = label
    try:
        with catalog_lock(settings.profiles_dir):
            if profile_path(settings.profiles_dir, profile.profile_id).exists():
                return "ID уже занят. Для обновления используйте калибровку в портале."
            path = save_profile(profile, settings.profiles_dir)
    except ProfileError as exc:
        return str(exc)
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


# ═══════════════ Вкладка 2: ядро и проба ═════════════════════════════════

def _kernel_thresholds(metrics_json, prof_dict, hl, hs, hc, beta, alpha):
    """q_thr и ν: при наличии выборки ОТ–АР пересчитываем при текущих h/β/α."""
    if metrics_json and prof_dict:
        df = _load_df(metrics_json)
        oa = df[df["comparison"] == "OT-AR"]
        profile = CalibrationProfile.model_validate(prof_dict)
        if len(oa) > 0:
            return data.axis_thresholds(oa, profile.mu, profile.sigma,
                                        hl, hs, hc, beta, alpha)
    if prof_dict and prof_dict.get("thresholds") and prof_dict.get("nu"):
        t = prof_dict["thresholds"]
        return ({ax: t[ax] for ax in AXES},
                {ax: prof_dict["nu"][ax] for ax in AXES})
    return {}, {}


@app.callback(Output("graph-kernel", "figure"),
              Input("k-hlex", "value"), Input("k-hsem", "value"),
              Input("k-hcomp", "value"), Input("k-beta", "value"),
              Input("k-alpha", "value"), State("store-metrics", "data"),
              Input("store-profile", "data"))
def update_kernel(hl, hs, hc, beta, alpha, metrics_json, prof_dict):
    hl, hs, hc, beta, alpha = (float(hl or 1), float(hs or 2), float(hc or 1.5),
                               float(beta or 2), float(alpha or 20))
    q_thr, _ = _kernel_thresholds(metrics_json, prof_dict, hl, hs, hc, beta, alpha)
    return figures.kernel_shapes(hl, hs, hc, beta, q_thr)


@app.callback(Output("graph-probe", "figure"), Output("div-probe", "children"),
              Input("sl-zlex", "value"), Input("sl-zsem", "value"),
              Input("sl-zcomp", "value"), Input("k-hlex", "value"),
              Input("k-hsem", "value"), Input("k-hcomp", "value"),
              Input("k-beta", "value"), Input("k-alpha", "value"),
              State("store-metrics", "data"), Input("store-profile", "data"))
def update_probe(zl, zs, zc, hl, hs, hc, beta, alpha, metrics_json, prof_dict):
    zl, zs, zc = float(zl or 0), float(zs or 0), float(zc or 0)
    hl, hs, hc, beta, alpha = (float(hl or 1), float(hs or 2), float(hc or 1.5),
                               float(beta or 2), float(alpha or 20))
    comp = qk.component_scores(zl, zs, zc, hl, hs, hc, beta)
    q = qk.combine_q(comp["q_lex"], comp["q_sem"], comp["q_comp"], comp["q_align"])
    q_thr, nu = _kernel_thresholds(metrics_json, prof_dict, hl, hs, hc, beta, alpha)
    fig = figures.probe_bar(comp["q_lex"], comp["q_sem"], comp["q_comp"], q_thr)
    cls = qk.classify(zl, zs, zc, nu) if nu else "–"
    color = styling.CLASS_COLORS.get(cls, "#999")
    info = html.Div([
        html.Div(f"{cls} – {styling.CLASS_NAMES.get(cls, '')}",
                 style={"fontWeight": "bold", "color": color, "fontSize": "16px"}),
        html.Div(f"Q = {q:.4f}", style={"fontWeight": "bold", "marginTop": "6px"}),
        html.Div(f"z = ({zl:+.2f}, {zs:+.2f}, {zc:+.2f})",
                 style={"fontSize": "12px", "color": "#666"}),
        html.Div(f"q_align = {comp['q_align']:.3f}", style={"fontSize": "12px"}),
    ], style={"border": f"2px solid {color}", "borderRadius": "6px", "padding": "10px"})
    return fig, info


# ═══════════════ Вкладка 3: ручной анализ ════════════════════════════════

@app.callback(Output("dd-profile-manual", "options"),
              Output("dd-profile-models", "options"), Input("tabs", "value"))
def fill_profiles(_tab):
    profiles = list_profiles(settings.profiles_dir)
    available = local_encoders()
    opts = [{"label": f"{p.profile_id} · {p.metric_convention.encoder}", "value": p.profile_id}
            for p in profiles]
    manual = [option for p, option in zip(profiles, opts) if p.metric_convention.encoder in available]
    return manual, opts


@app.callback(Output("div-manual", "children"), Output("graph-manual-ref", "figure"),
              Input("btn-manual", "n_clicks"),
              State("dd-profile-manual", "value"),
              State("ta-orig", "value"), State("ta-summ", "value"),
              State("in-target-words", "value"),
              State("store-metrics", "data"), prevent_initial_call=True)
def manual_compute(_n, profile_id, orig, summ, target_words, metrics_json):
    empty = go.Figure()
    if not profile_id:
        return html.Div("Выберите профиль.", style={"color": "#c00"}), empty
    if not orig or not summ:
        return html.Div("Заполните ОТ и СР.", style={"color": "#c00"}), empty
    try:
        profile = load_profile(settings.profiles_dir, profile_id)
        tw = int(target_words) if target_words else None
        metrics, z, cls, q, _components = service.diagnose_texts(
            profile, orig, summ, target_words=tw)
    except Exception as exc:  # noqa: BLE001
        return html.Div(f"Ошибка: {exc}", style={"color": "#c00"}), empty
    color = styling.CLASS_COLORS.get(cls, "#333")
    text = html.Div([
        html.Div(f"{cls} – {styling.CLASS_NAMES.get(cls, '')}",
                 style={"fontWeight": "bold", "color": color, "fontSize": "16px"}),
        html.Div(f"Q = {q:.4f}", style={"fontWeight": "bold"}),
        html.Div(f"z = ({z.lex:+.2f}, {z.sem:+.2f}, {z.comp:+.2f})"),
        html.Div(f"метрики: lex={metrics.lex:.3f} sem={metrics.sem:.3f} "
                 f"comp={metrics.comp:.3f}", style={"fontSize": "12px", "color": "#666"}),
    ])
    # Точка реферата на эталонном распределении ОТ–АР (если есть выборка сессии).
    oa_z = None
    if metrics_json:
        df = _load_df(metrics_json)
        oa = df[df["comparison"] == "OT-AR"]
        if len(oa) > 0:
            oa_z = data.classify_df(oa, profile)
    ref_fig = figures.reference_distribution(oa_z, profile, point=(z.lex, z.sem))
    return text, ref_fig
