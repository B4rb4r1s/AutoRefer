"""
app.py — Dash-приложение для интерактивной трёхфакторной оценки рефератов.

Две вкладки:
1. Анализ моделей — визуализация метрик из БД
2. Ручной анализ — ввод текста + реферата, вычисление метрик в реальном времени
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import dash
from dash import dcc, html, Input, Output, State, callback, ctx, ALL, no_update
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ═══════════════════════════════════════════════════════════════════════
# sys.path для cross-project импортов (после переезда в modules/, ADR-0003):
#   .../AutoRefer/modules/TSM/app.py
#     parent.parent = .../AutoRefer/modules  (соседние модули: KGS, TSM)
#     parents[2]    = .../AutoRefer          (корень: DATA, shared)
# ═══════════════════════════════════════════════════════════════════════

_MODULES_ROOT = str(Path(__file__).resolve().parent.parent)
_REPO_ROOT    = str(Path(__file__).resolve().parents[2])
_KGS_ROOT     = os.path.join(_MODULES_ROOT, 'KGS')
for _p in (_MODULES_ROOT, _REPO_ROOT, _KGS_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from KGS.src.diagnostics import (
    CalibrationParams,
    calibrate,
    classify_kernel,
    compute_q_axes,
    compute_q_inf,
    compute_z_scores,
    _fill_nu_from_q_thr,
    CLASS_NAMES,
    CLASS_CODES,
    CLASS_BALANCED,
)
from TSM.src.q_kernel import q_kernel

import tsm_engine as eng
import metrics_compute as mc
import tsm_config as config
from db import Database
import tsm_db

# ═══════════════════════════════════════════════════════════════════════
# Конфигурация
# ═══════════════════════════════════════════════════════════════════════

DEFAULT_SOURCE = '480'
GRID_COLS = 4

# Цвета диагностических классов c1..c7
CLASS_COLORS = {
    1: '#2ecc71',
    2: '#3498db',
    3: '#9b59b6',
    4: '#f39c12',
    5: '#e74d3c',
    6: '#008f8f',
    7: '#95a5a6',
}

# ═══════════════════════════════════════════════════════════════════════
# Инициализация
# ═══════════════════════════════════════════════════════════════════════

db = Database()

model_versions_data = tsm_db.get_model_versions_from_db(db, source=DEFAULT_SOURCE)
MODEL_SHORT = {mv['label']: config.make_model_short_label(mv['name'], mv['version'])
               for mv in model_versions_data}
MODEL_SHORT['reference'] = 'АР (эталон)'
available_lex, available_sem = tsm_db.get_available_metric_modes(db, source=DEFAULT_SOURCE)

# ═══════════════════════════════════════════════════════════════════════
# Новый пайплайн: калибровка и классификация
# ═══════════════════════════════════════════════════════════════════════

def calibrate_from_oa_metrics(
    df_oa: pd.DataFrame,
    *,
    alpha_pct: float = 10.0,
    lex_mode: str,
    rouge_measure: str,
    compression_unit: str = "chars",
) -> CalibrationParams:
    """Калибровка по корпусу пар ОТ–АР (авторских рефератов).

    Вызывает diagnostics.calibrate() с classification_mode='kernel',
    получая μ/σ, q_thr_*, ν-пороги.
    """
    df_clean = df_oa.dropna(subset=['lexical', 'semantic', 'compression_ratio'])
    if len(df_clean) == 0:
        raise ValueError("В OA-данных нет строк после отсева NaN. "
                         "Проверьте выбор метрик и источник.")
    return calibrate(
        lex_scores=df_clean['lexical'].tolist(),
        sem_scores=df_clean['semantic'].tolist(),
        comp_ratios=df_clean['compression_ratio'].tolist(),
        lex_mode=lex_mode,
        rouge_measure=rouge_measure,
        compression_unit=compression_unit,
        lemmatize=False,
        classification_mode="kernel",
        classification_alpha=alpha_pct,
    )


def compute_z_for_sr(df_sr: pd.DataFrame, params: CalibrationParams) -> pd.DataFrame:
    """Добавляет z-оценки, класс и Q_inf к DataFrame машинных рефератов."""
    rows = []
    for _, row in df_sr.iterrows():
        z_lex, z_sem, z_comp = compute_z_scores(
            float(row['lexical']), float(row['semantic']),
            float(row['compression_ratio']), params,
        )
        diag_class = classify_kernel(z_lex, z_sem, z_comp, params)
        q_inf      = compute_q_inf(z_lex, z_sem, z_comp, params=params)
        q_lex, q_sem, q_comp = compute_q_axes(z_lex, z_sem, z_comp, params)
        d = row.to_dict()
        d.update({
            'z_lex': z_lex, 'z_sem': z_sem, 'z_comp': z_comp,
            'diag_class': diag_class, 'q_inf': q_inf,
            'q_lex': q_lex, 'q_sem': q_sem, 'q_comp': q_comp,
        })
        rows.append(d)
    return pd.DataFrame(rows)


def _params_from_store(cal_dict: dict) -> CalibrationParams:
    """Восстанавливает CalibrationParams из словаря dcc.Store."""
    params = CalibrationParams()
    for key, value in cal_dict.items():
        if hasattr(params, key):
            setattr(params, key, value)
    return params


# ═══════════════════════════════════════════════════════════════════════
# Приложение Dash
# ═══════════════════════════════════════════════════════════════════════

app = dash.Dash(__name__)
app.title = 'TSM — Трёхфакторная оценка рефератов'

# ═══════════════════════════════════════════════════════════════════════
# Построение группированного списка моделей
# ═══════════════════════════════════════════════════════════════════════

def _build_model_groups(model_versions):
    """Сгруппированные чеклисты моделей по типу версии."""
    version_models = {}
    seen = set()
    ordered = []

    for v in config.VERSION_ORDER:
        mvs = [mv for mv in model_versions if mv['version'] == v]
        if mvs:
            version_models[v] = mvs
            ordered.append(v)
            seen.add(v)

    for mv in model_versions:
        v = mv['version']
        if v not in seen:
            if v not in version_models:
                version_models[v] = []
                ordered.append(v)
                seen.add(v)
            version_models[v].append(mv)

    children = []
    for version in ordered:
        mvs = version_models[version]
        group_label = config.VERSION_GROUP_LABELS.get(version, version)

        options = []
        defaults = []
        for mv in sorted(mvs, key=lambda x: x['name']):
            short = config.make_model_short_label(mv['name'], mv['version'])
            opt_label = short if mv['has_metrics'] else f"{short} [нет метрик]"
            options.append({
                'label': opt_label,
                'value': mv['label'],
                'disabled': not mv['has_metrics'],
            })
            if mv['has_metrics']:
                defaults.append(mv['label'])

        children.append(html.Div([
            html.Span(group_label + ':', style={
                'fontWeight': 'bold', 'fontSize': '12px', 'color': '#555',
                'minWidth': '200px', 'display': 'inline-block',
            }),
            dcc.Checklist(
                id={'type': 'model-check', 'group': version},
                options=options,
                value=defaults,
                inline=True,
                style={'fontSize': '12px', 'display': 'inline'},
                inputStyle={'marginRight': '3px', 'marginLeft': '8px'},
            ),
        ], style={'marginBottom': '4px', 'display': 'flex', 'alignItems': 'center',
                  'flexWrap': 'wrap'}))

    return children


# ═══════════════════════════════════════════════════════════════════════
# Layout — Вкладка 1: Анализ моделей
# ═══════════════════════════════════════════════════════════════════════

tab_models = dcc.Tab(label='Анализ моделей', value='tab-models', children=[
    # ── Панель настроек ──
    html.Details([
        html.Summary('Настройки', style={'cursor': 'pointer', 'fontWeight': 'bold',
                                          'fontSize': '15px', 'padding': '8px 0'}),
        html.Div([
            # Строка 1: Метрики
            html.Div([
                html.Div([
                    html.Label('Лексическая метрика', style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Dropdown(
                        id='dd-lex-metric',
                        options=[{'label': eng.LEXICAL_LABELS.get(m, m), 'value': m} for m in available_lex],
                        value=available_lex[2] if available_lex else 'rouge1',
                        clearable=False,
                        style={'fontSize': '13px'},
                    ),
                ], style={'flex': '1', 'minWidth': '150px'}),

                html.Div([
                    html.Label('Семантическая метрика', style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Dropdown(
                        id='dd-sem-metric',
                        options=[{'label': eng.SEMANTIC_LABELS.get(m, m.replace('emb:', '')), 'value': m}
                                 for m in available_sem],
                        value=available_sem[0] if available_sem else 'bertscore',
                        clearable=False,
                        style={'fontSize': '13px'},
                    ),
                ], style={'flex': '1', 'minWidth': '150px'}),

                html.Div([
                    html.Label('ROUGE мера', style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.RadioItems(
                        id='radio-rouge-measure',
                        options=[
                            {'label': 'Precision', 'value': 'p'},
                            {'label': 'Recall', 'value': 'r'},
                            {'label': 'F-мера', 'value': 'f'},
                        ],
                        value='p',
                        inline=True,
                        style={'fontSize': '13px'},
                    ),
                ], style={'flex': '1', 'minWidth': '200px'}),

                html.Div([
                    html.Label('BERTScore мера', style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.RadioItems(
                        id='radio-bertscore-measure',
                        options=[
                            {'label': 'Precision', 'value': 'p'},
                            {'label': 'Recall', 'value': 'r'},
                            {'label': 'F-мера', 'value': 'f'},
                        ],
                        value='f',
                        inline=True,
                        style={'fontSize': '13px'},
                    ),
                ], style={'flex': '1', 'minWidth': '200px'}),
            ], style={'display': 'flex', 'gap': '20px', 'flexWrap': 'wrap', 'marginBottom': '12px'}),

            # Строка 1.5: Колонки и калибровка
            html.Div([
                html.Div([
                    html.Label('Колонок в сетке 2D:', style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='col-count', type='number', value=4, min=1, max=10, step=1,
                              style={'width': '55px', 'fontSize': '13px'}),
                ], style={'display': 'flex', 'alignItems': 'center', 'gap': '4px'}),

                html.Div([
                    html.Label('α-перцентиль OA (q_thr):', style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='input-alpha-pct', type='number', value=10.0,
                              min=1.0, max=40.0, step=0.5,
                              style={'width': '65px', 'fontSize': '13px'}),
                    html.Span('%', style={'fontSize': '12px', 'marginLeft': '2px'}),
                ], style={'display': 'flex', 'alignItems': 'center', 'gap': '4px'}),

                html.Div([
                    html.Label('Единица сжатия:', style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.RadioItems(
                        id='radio-comp-unit',
                        options=[
                            {'label': 'символы', 'value': 'chars'},
                            {'label': 'слова',   'value': 'words'},
                        ],
                        value='chars',
                        inline=True,
                        style={'fontSize': '13px'},
                    ),
                ], style={'display': 'flex', 'alignItems': 'center', 'gap': '8px'}),
            ], style={'display': 'flex', 'gap': '24px', 'flexWrap': 'wrap',
                      'marginBottom': '12px', 'alignItems': 'center'}),


            # Строка 3: Коэффициенты Q
            # html.Div([
            #     html.Label('Коэффициенты Q:', style={'fontWeight': 'bold', 'fontSize': '13px'}),
            #     html.Span(' α(сем)=', style={'fontSize': '12px'}),
            #     dcc.Input(id='input-alpha', type='number', value=0.45, min=0, max=1, step=0.05,
            #               style={'width': '55px', 'fontSize': '13px'}),
            #     html.Span(' β(лекс)=', style={'fontSize': '12px'}),
            #     dcc.Input(id='input-beta', type='number', value=0.25, min=0, max=1, step=0.05,
            #               style={'width': '55px', 'fontSize': '13px'}),
            #     html.Span(' γ(согл)=', style={'fontSize': '12px'}),
            #     dcc.Input(id='input-gamma', type='number', value=0.15, min=0, max=1, step=0.05,
            #               style={'width': '55px', 'fontSize': '13px'}),
            #     html.Span(' δ(сж)=', style={'fontSize': '12px'}),
            #     dcc.Input(id='input-delta', type='number', value=0.15, min=0, max=1, step=0.05,
            #               style={'width': '55px', 'fontSize': '13px'}),
            # ], style={'display': 'flex', 'alignItems': 'center', 'gap': '4px',
            #           'flexWrap': 'wrap', 'marginBottom': '12px'}),


            # Строка 2: Модели
            html.Div([
                html.Div([
                    html.Label('Модели СР:', style={'fontWeight': 'bold', 'fontSize': '13px',
                                                     'display': 'inline-block',
                                                     'marginRight': '12px'}),
                    html.Button('Выделить все', id='btn-select-all-models', n_clicks=0,
                                style={'fontSize': '11px', 'padding': '2px 10px',
                                       'marginRight': '6px', 'cursor': 'pointer',
                                       'border': '1px solid #aaa', 'background': '#fff',
                                       'borderRadius': '3px'}),
                    html.Button('Снять выделение', id='btn-deselect-all-models', n_clicks=0,
                                style={'fontSize': '11px', 'padding': '2px 10px',
                                       'cursor': 'pointer', 'border': '1px solid #aaa',
                                       'background': '#fff', 'borderRadius': '3px'}),
                ], style={'marginBottom': '8px'}),
                html.Div(_build_model_groups(model_versions_data)),
            ], style={'marginBottom': '12px'}),

            # Кнопка
            html.Button('Применить', id='btn-apply', n_clicks=0,
                        style={'backgroundColor': '#3498db', 'color': 'white', 'border': 'none',
                               'padding': '8px 24px', 'fontSize': '14px', 'cursor': 'pointer',
                               'borderRadius': '4px'}),
        ], style={'padding': '10px 0'}),
    ], open=True, style={'padding': '0 20px'}),

    # ── Статистика калибровки ──
    html.Div(id='div-calibration-stats',
             style={'padding': '10px 20px', 'background': '#f8f9fa',
                    'borderBottom': '1px solid #ddd', 'fontSize': '13px'}),

    # ── Форма ядер + интерактивный зонд ──
    html.Details([
        html.Summary('Форма штрафных ядер · интерактивный зонд',
                     style={'cursor': 'pointer', 'fontWeight': 'bold',
                            'fontSize': '13px', 'padding': '6px 0'}),
        html.Div([
            # Параметры асимметрии
            html.Div([
                html.Span('Параметры асимметрии:',
                          style={'fontWeight': 'bold', 'fontSize': '12px', 'marginRight': '12px'}),
                html.Span('Лексика — H:', style={'fontSize': '12px'}),
                dcc.Input(id='input-h-lex', type='number', value=1.0, min=1.0, max=8.0, step=0.1,
                          style={'width': '58px', 'fontSize': '12px', 'marginLeft': '4px'}),
                html.Span(' K:', style={'fontSize': '12px', 'marginLeft': '6px'}),
                dcc.Input(id='input-k-lex', type='number', value=1.0, min=-8.0, max=8.0, step=0.1,
                          style={'width': '58px', 'fontSize': '12px', 'marginLeft': '4px'}),
                html.Span('Семантика — H:', style={'fontSize': '12px'}),
                dcc.Input(id='input-h-sem', type='number', value=2.0, min=1.0, max=8.0, step=0.1,
                          style={'width': '58px', 'fontSize': '12px', 'marginLeft': '4px'}),
                html.Span(' K:', style={'fontSize': '12px', 'marginLeft': '6px'}),
                dcc.Input(id='input-k-sem', type='number', value=3.0, min=-8.0, max=8.0, step=0.1,
                          style={'width': '58px', 'fontSize': '12px', 'marginLeft': '4px'}),
                html.Span('  Сжатие — H:', style={'fontSize': '12px', 'marginLeft': '16px'}),
                dcc.Input(id='input-h-comp', type='number', value=1.5, min=1.0, max=8.0, step=0.1,
                          style={'width': '58px', 'fontSize': '12px', 'marginLeft': '4px'}),
                html.Span(' K:', style={'fontSize': '12px', 'marginLeft': '6px'}),
                dcc.Input(id='input-k-comp', type='number', value=3.0, min=-8.0, max=8.0, step=0.1,
                          style={'width': '58px', 'fontSize': '12px', 'marginLeft': '4px'}),
                html.Span(' (K>0 → сжимает +хвост; K<0 → −хвост)',
                          style={'fontSize': '11px', 'color': '#888', 'marginLeft': '10px'}),
            ], style={'display': 'flex', 'alignItems': 'center', 'flexWrap': 'wrap',
                      'marginBottom': '8px'}),

            # Форма ядер
            dcc.Graph(id='graph-kernel-shapes', figure=go.Figure(),
                      config={'displayModeBar': False},
                      style={'height': '280px'}),

            # Интерактивный зонд: слайдеры + график + инфо
            html.Div([
                # Слайдеры z
                html.Div([
                    html.Div([
                        html.Label('z_lex', style={'fontSize': '12px', 'fontWeight': 'bold'}),
                        dcc.Slider(id='slider-probe-zlex', min=-4, max=4, step=0.1, value=0.0,
                                   marks={i: str(i) for i in range(-4, 5)},
                                   tooltip={'placement': 'bottom', 'always_visible': True}),
                    ], style={'marginBottom': '10px'}),
                    html.Div([
                        html.Label('z_sem', style={'fontSize': '12px', 'fontWeight': 'bold'}),
                        dcc.Slider(id='slider-probe-zsem', min=-4, max=4, step=0.1, value=0.0,
                                   marks={i: str(i) for i in range(-4, 5)},
                                   tooltip={'placement': 'bottom', 'always_visible': True}),
                    ], style={'marginBottom': '10px'}),
                    html.Div([
                        html.Label('z_comp', style={'fontSize': '12px', 'fontWeight': 'bold'}),
                        dcc.Slider(id='slider-probe-zcomp', min=-4, max=4, step=0.1, value=0.0,
                                   marks={i: str(i) for i in range(-4, 5)},
                                   tooltip={'placement': 'bottom', 'always_visible': True}),
                    ]),
                ], style={'minWidth': '320px', 'maxWidth': '360px',
                          'paddingRight': '16px', 'paddingTop': '20px'}),

                # График зонда
                dcc.Graph(id='graph-probe', figure=go.Figure(),
                          config={'displayModeBar': False},
                          style={'flex': '1', 'height': '280px', 'minWidth': '260px'}),

                # Инфо-блок
                html.Div(id='div-probe-info',
                         style={'minWidth': '170px', 'paddingTop': '20px'}),
            ], style={'display': 'flex', 'alignItems': 'flex-start',
                      'gap': '8px', 'marginTop': '10px'}),
        ], style={'padding': '8px 20px 12px 20px'}),
    ], open=False, style={'padding': '0 0', 'background': '#f8f9fa',
                          'borderBottom': '1px solid #ddd', 'fontSize': '13px'}),

    # ── Ν-пороги диагностических классов ──
    html.Details([
        html.Summary('ν-пороги диагностических классов (z-пространство)',
                     style={'cursor': 'pointer', 'fontWeight': 'bold',
                            'fontSize': '13px', 'padding': '6px 0'}),
        html.Div(id='div-thresholds-info', style={'padding': '4px 0 8px 0'}),
    ], open=False, style={'padding': '4px 20px', 'background': '#f8f9fa',
                          'borderBottom': '1px solid #ddd', 'fontSize': '13px'}),

    # ── Основная область: графики + инфо-панель ──
    html.Div([
        # Левая часть: графики
        html.Div([
            # 2D графики (сетка)
            html.Div(id='div-2d-graphs',
                     style={'display': 'grid', 'gridTemplateColumns': f'repeat({GRID_COLS}, 1fr)',
                            'gap': '4px'}),

            # Переключатель 2D/3D
            html.Div([
                dcc.Checklist(
                    id='toggle-3d',
                    options=[{'label': ' Показать 3D график (z_lex × z_sem × z_comp)', 'value': 'show'}],
                    value=['show'],
                    style={'fontSize': '13px', 'padding': '8px 0'},
                ),
            ]),

            # 3D график
            html.Div(id='div-3d-graph', style={'display': 'none'}),
        ], style={'flex': '1', 'minWidth': '0'}),

        # Правая часть: инфо-панель
        html.Div(id='div-info-panel', children=[
            html.Div('Кликните на точку на графике', style={'color': '#999', 'fontStyle': 'italic'}),
        ], style={'width': '400px', 'minWidth': '360px', 'padding': '10px',
                  'borderLeft': '2px solid #ddd', 'overflowY': 'auto',
                  'maxHeight': '180vh', 'fontSize': '13px'}),
    ], style={'display': 'flex', 'padding': '10px 20px', 'gap': '10px'}),
])


# ═══════════════════════════════════════════════════════════════════════
# Layout — Вкладка 2: Ручной анализ
# ═══════════════════════════════════════════════════════════════════════

_textarea_style = {
    'width': '100%', 'minHeight': '120px', 'fontSize': '13px',
    'padding': '8px', 'borderRadius': '4px', 'border': '1px solid #ccc',
    'fontFamily': 'Arial, sans-serif', 'resize': 'vertical',
}

tab_manual = dcc.Tab(label='Ручной анализ', value='tab-manual', children=[
    html.Div([
        # ── Ввод текстов ──
        html.Div([
            html.H4('Ввод текстов', style={'margin': '0 0 10px 0', 'color': '#2c3e50'}),
            html.P('Параметры метрик и калибровка берутся из вкладки «Анализ моделей».',
                   style={'fontSize': '12px', 'color': '#7f8c8d', 'margin': '0 0 12px 0'}),

            html.Div([
                html.Label('Исходный текст (ОТ) *',
                           style={'fontWeight': 'bold', 'fontSize': '13px', 'marginBottom': '4px'}),
                dcc.Textarea(
                    id='textarea-source',
                    placeholder='Вставьте исходный текст статьи...',
                    style={**_textarea_style, 'minHeight': '150px'},
                ),
            ], style={'marginBottom': '12px'}),

            html.Div([
                html.Label('Реферат (СР) *',
                           style={'fontWeight': 'bold', 'fontSize': '13px', 'marginBottom': '4px'}),
                dcc.Textarea(
                    id='textarea-summary',
                    placeholder='Вставьте реферат для оценки...',
                    style=_textarea_style,
                ),
            ], style={'marginBottom': '12px'}),

            html.Div([
                html.Label('Авторский реферат (АР) — опционально',
                           style={'fontWeight': 'bold', 'fontSize': '13px', 'marginBottom': '4px'}),
                html.Span(' (для полного Q-score)',
                          style={'fontSize': '11px', 'color': '#999'}),
                dcc.Textarea(
                    id='textarea-reference',
                    placeholder='Вставьте авторский реферат (если есть)...',
                    style=_textarea_style,
                ),
            ], style={'marginBottom': '16px'}),

            html.Button('Вычислить метрики', id='btn-compute-manual', n_clicks=0,
                        style={'backgroundColor': '#27ae60', 'color': 'white', 'border': 'none',
                               'padding': '10px 30px', 'fontSize': '15px', 'cursor': 'pointer',
                               'borderRadius': '4px', 'fontWeight': 'bold'}),
        ], style={'maxWidth': '900px'}),

        dcc.Loading(
            id='loading-manual',
            type='default',
            color='#27ae60',
            children=[html.Div(id='div-manual-results', style={'marginTop': '20px'})],
        ),

    ], style={'padding': '15px 20px'}),
])


# ═══════════════════════════════════════════════════════════════════════
# Общий Layout
# ═══════════════════════════════════════════════════════════════════════

app.layout = html.Div([
    dcc.Store(id='store-results',     data=None),
    dcc.Store(id='store-calibration', data=None),
    dcc.Store(id='store-thresholds',  data=None),
    dcc.Store(id='store-oa-data',     data=None),
    dcc.Store(id='store-selected-doc', data=None),
    dcc.Store(id='store-manual-metrics', data=None),

    html.Div([
        html.H2('Трёхфакторная оценка качества машинных рефератов',
                style={'margin': 0, 'color': '#2c3e50'}),
        html.P('Интерактивный анализ: лексика × семантика × сжатие',
               style={'margin': 0, 'color': '#7f8c8d', 'fontSize': '14px'}),
    ], style={'padding': '15px 20px', 'borderBottom': '2px solid #3498db',
              'background': '#ecf0f1'}),

    dcc.Tabs(id='main-tabs', value='tab-models', children=[
        tab_models,
        tab_manual,
    ], style={'fontSize': '14px'}),

], style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '95%', 'margin': '0 auto'})


# ═══════════════════════════════════════════════════════════════════════
# Callback 1: Пересчёт пайплайна (Вкладка 1)
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('store-results',     'data'),
    Output('store-calibration', 'data'),
    Output('store-thresholds',  'data'),
    Output('store-oa-data',     'data'),
    Output('div-calibration-stats', 'children'),
    Input('btn-apply', 'n_clicks'),
    State('dd-lex-metric',          'value'),
    State('dd-sem-metric',          'value'),
    State('radio-rouge-measure',    'value'),
    State('radio-bertscore-measure','value'),
    # State('input-alpha',    'value'),
    # State('input-beta',     'value'),
    # State('input-gamma',    'value'),
    # State('input-delta',    'value'),
    State('input-alpha-pct',        'value'),
    State('radio-comp-unit',        'value'),
    State({'type': 'model-check', 'group': ALL}, 'value'),
)
def update_pipeline(n_clicks, lex_mode, sem_mode, rouge_measure, bertscore_measure,
                    # alpha, beta, gamma, delta,
                    alpha_pct, comp_unit, selected_models_groups):
    selected_models = [m for grp in (selected_models_groups or []) for m in (grp or [])]
    if not selected_models:
        return None, None, None, None, html.Span(
            'Выберите хотя бы одну модель', style={'color': 'red'})

    alpha_pct   = float(alpha_pct  or 10.0)
    comp_unit   = comp_unit or 'chars'

    try:
        df_raw = tsm_db.prepare_dataframe_from_db(
            db,
            source=DEFAULT_SOURCE,
            lex_mode=lex_mode,
            sem_mode=sem_mode,
            rouge_measure=rouge_measure,
            bertscore_measure=bertscore_measure or 'f',
            models=selected_models,
            model_label='name_version',
            verbose=True,
        )
    except Exception as e:
        return None, None, None, None, html.Span(f'Ошибка загрузки данных: {e}',
                                                   style={'color': 'red'})

    # Разделяем ОА (авторские) и СР (машинные)
    df_oa = df_raw[df_raw['comparison'] == 'OT-AR'].copy()
    df_sr = df_raw[df_raw['comparison'] == 'OT-SR'].copy()

    if len(df_oa) == 0:
        return None, None, None, None, html.Span(
            'Нет данных авторских рефератов (OT-AR) для калибровки.',
            style={'color': 'red'})

    try:
        params = calibrate_from_oa_metrics(
            df_oa,
            alpha_pct=alpha_pct,
            lex_mode=lex_mode,
            rouge_measure=rouge_measure,
            compression_unit=comp_unit,
        )
    except Exception as e:
        return None, None, None, None, html.Span(f'Ошибка калибровки: {e}',
                                                   style={'color': 'red'})

    try:
        df_result = compute_z_for_sr(df_sr, params)
    except Exception as e:
        return None, None, None, None, html.Span(f'Ошибка классификации: {e}',
                                                   style={'color': 'red'})

    # CalibrationParams → dict для dcc.Store
    cal_dict = {
        attr: getattr(params, attr)
        for attr in vars(params)
        if not attr.startswith('_')
           and not callable(getattr(params, attr))
           and isinstance(getattr(params, attr), (int, float, str, bool, type(None), list))
    }
    # alias для совместимости со старым форматом (вкладка 2)
    cal_dict['n_clean']    = params.corpus_size
    cal_dict['n_outliers'] = params.n_outliers
    cal_dict['mu_lex']     = params.mu_lex
    cal_dict['sigma_lex']  = params.sigma_lex
    cal_dict['mu_sem']     = params.mu_sem
    cal_dict['sigma_sem']  = params.sigma_sem
    cal_dict['mu_comp']    = params.mu_comp
    cal_dict['sigma_comp'] = params.sigma_comp

    # Пороги в legacy-формате (для eng.evaluate_manual_input во вкладке 2)
    legacy_thr = {
        'tau_lex_lower':  params.nu_lex_lo,
        'tau_lex_upper':  params.nu_lex_hi,
        'tau_sem_lower':  params.nu_sem_lo,
        'tau_sem_upper':  params.nu_sem_hi,
        'tau_comp_lower': params.nu_comp_lo,
        'tau_comp_upper': params.nu_comp_hi,
        'mode': 'kernel',
    }

    # z-оценки ОА для оверлея на 2D графиках
    oa_rows = []
    for _, row in df_oa.iterrows():
        z_lex, z_sem, z_comp = compute_z_scores(
            float(row['lexical']), float(row['semantic']),
            float(row['compression_ratio']), params,
        )
        oa_rows.append({'z_lex': z_lex, 'z_sem': z_sem, 'z_comp': z_comp})
    df_oa_z = pd.DataFrame(oa_rows)

    # Статистика
    lex_label = eng.LEXICAL_LABELS.get(lex_mode, lex_mode)
    sem_label = eng.SEMANTIC_LABELS.get(sem_mode, sem_mode.replace('emb:', ''))
    n_c1 = int((df_result['diag_class'] == CLASS_BALANCED).sum())
    n_total = len(df_result)

    def _fmt_nu(lo, hi):
        if lo is None or hi is None:
            return '—'
        return f'[{lo:+.2f}, {hi:+.2f}]'

    stats = html.Div([
        html.Span(f'Метрики: {lex_label} + {sem_label} | ', style={'fontWeight': 'bold'}),
        html.Span(f'μ_lex={params.mu_lex:.4f}  σ_lex={params.sigma_lex:.4f} | '),
        html.Span(f'μ_sem={params.mu_sem:.4f}  σ_sem={params.sigma_sem:.4f} | '),
        html.Span(f'μ_comp={params.mu_comp:.4f}  σ_comp={params.sigma_comp:.4f} | '),
        html.Span(f'N_OA={params.corpus_size} | '),
        html.Span(f'ν_lex={_fmt_nu(params.nu_lex_lo, params.nu_lex_hi)}  '
                  f'ν_sem={_fmt_nu(params.nu_sem_lo, params.nu_sem_hi)}  '
                #   f'ν_sem≥{params.nu_sem_lo:.2f}  '
                  f'ν_comp={_fmt_nu(params.nu_comp_lo, params.nu_comp_hi)} | '),
        html.Span(f'c1(целевая)={n_c1}/{n_total} '
                  f'({100*n_c1/max(n_total,1):.0f}%)',
                  style={'fontWeight': 'bold', 'color': CLASS_COLORS[1]}),
    ])

    return (
        df_result.to_json(orient='records'),
        cal_dict,
        legacy_thr,
        df_oa_z.to_json(orient='records'),
        stats,
    )


# ═══════════════════════════════════════════════════════════════════════
# Callback: Выделить все / Снять выделение моделей
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output({'type': 'model-check', 'group': ALL}, 'value'),
    Input('btn-select-all-models',   'n_clicks'),
    Input('btn-deselect-all-models', 'n_clicks'),
    State({'type': 'model-check', 'group': ALL}, 'options'),
    prevent_initial_call=True,
)
def select_all_models(n_all, n_none, all_options):
    triggered = ctx.triggered_id
    if triggered == 'btn-select-all-models':
        return [
            [opt['value'] for opt in (options or []) if not opt.get('disabled')]
            for options in (all_options or [])
        ]
    if triggered == 'btn-deselect-all-models':
        return [[] for _ in (all_options or [])]
    return [no_update for _ in (all_options or [])]


# ═══════════════════════════════════════════════════════════════════════
# Callback: Блок ν-порогов
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('div-thresholds-info', 'children'),
    Input('store-calibration', 'data'),
)
def render_thresholds_block(cal_dict):
    if cal_dict is None:
        return html.Div('Нажмите «Применить», чтобы рассчитать пороги.',
                        style={'color': '#888', 'fontStyle': 'italic', 'fontSize': '12px'})

    def _fv(key, fmt='.4f'):
        v = cal_dict.get(key)
        return f'{v:{fmt}}' if v is not None else '—'

    alpha   = cal_dict.get('classification_alpha', 10.0)
    n_oa    = cal_dict.get('corpus_size', '?')
    q_mode  = cal_dict.get('q_inf_mode', '?')

    lines1 = [
        f'Классификация: ядерный метод (kernel), α={alpha}%, N_OA={n_oa}',
        f'Режим Q_inf: {q_mode}',
        '',
        f'  q_thr_lex  = {_fv("q_thr_lex")}   '
        f'q_thr_sem  = {_fv("q_thr_sem")}   '
        f'q_thr_comp = {_fv("q_thr_comp")}',
        '',
        'Эффективные ν-пороги (z-пространство, эквивалент q < q_thr):',
        f'  z_lex  ∈ [{_fv("nu_lex_lo", "+.3f")}, {_fv("nu_lex_hi", "+.3f")}]'
        f'   (μ={_fv("mu_lex", ".4f")}, σ={_fv("sigma_lex", ".4f")})',
        # f'  z_sem  ≥  {_fv("nu_sem_lo", "+.3f")}  (верхний хвост не штрафуется)'
        f'  z_sem  ∈ [{_fv("nu_sem_lo", "+.3f")}, {_fv("nu_sem_hi", "+.3f")}]'
        f'   (μ={_fv("mu_sem", ".4f")}, σ={_fv("sigma_sem", ".4f")})',
        f'  z_comp ∈ [{_fv("nu_comp_lo", "+.3f")}, {_fv("nu_comp_hi", "+.3f")}]'
        f'   (μ={_fv("mu_comp", ".4f")}, σ={_fv("sigma_comp", ".4f")})',
        '',
        'Классы (приоритет: c5→c6→c3→c2→c4→c7→c1):',
    ]

    # lines2 = [
    #     f'Режим: ν-пороги (kernel, α={alpha:.0f}%)',
    #     f'',
    #     f'  Лексика:   ν ∈ [{_fv("nu_lex_lo", "+.3f")}, {_fv("nu_lex_hi", "+.3f")}]   (q_thr_lex  = {_fv("q_thr_lex")})',
    #     f'  Семантика: ν ∈ [{_fv("nu_sem_lo", "+.3f")}, {_fv("nu_sem_hi", "+.3f")}]   (q_thr_sem  = {_fv("q_thr_sem")})',
    #     f'  Сжатие:    ν ∈ [{_fv("nu_comp_lo", "+.3f")}, {_fv("nu_comp_hi", "+.3f")}]  (q_thr_comp = {_fv("q_thr_comp")})',
    #     f'',
    #     f'  μ_lex={_fv("mu_lex", ".4f")}  σ_lex={_fv("sigma_lex", ".4f")}',
    #     f'  μ_sem={_fv("mu_sem", ".4f")}  σ_sem={_fv("sigma_sem", ".4f")}',
    #     f'  μ_comp={_fv("mu_comp", ".4f")}  σ_comp={_fv("sigma_comp", ".4f")}',
    # ]

    for cls_id, name in CLASS_NAMES.items():
        lines1.append(f'  c{cls_id}: {name}  [{CLASS_CODES.get(cls_id, "")}]')
        # lines2.append(f'  c{cls_id}: {name}  [{CLASS_CODES.get(cls_id, "")}]')

    return html.Div(
        html.Pre('\n'.join(lines1), style={
            'margin': 0, 'fontSize': '12px',
            'fontFamily': 'Consolas, monospace',
            'whiteSpace': 'pre',
        }),
        style={'border': '2px solid #3498db', 'background': '#eaf4fc',
               'padding': '8px 10px', 'borderRadius': '4px', 'marginBottom': '4px'},
    )


# ═══════════════════════════════════════════════════════════════════════
# Callback 2: Стиль сетки 2D графиков
# ═══════════════════════════════════════════════════════════════════════

@app.callback(
    Output('div-2d-graphs', 'style'),
    Input('col-count', 'value'),
)
def update_grid_style(cols):
    return {
        'display': 'grid',
        'gridTemplateColumns': f'repeat({cols or GRID_COLS}, 1fr)',
        'gap': '4px',
    }


# ═══════════════════════════════════════════════════════════════════════
# Callback 2b: Отрисовка 2D графиков
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('div-2d-graphs', 'children'),
    Input('store-results',     'data'),
    Input('store-calibration', 'data'),
    Input('store-oa-data',     'data'),
    Input('store-selected-doc','data'),
)
def update_2d_graphs(results_json, cal_dict, oa_data_json, selected_doc):
    if results_json is None:
        return [html.Div('Нажмите «Применить»',
                         style={'padding': '40px', 'color': '#999',
                                'gridColumn': '1 / -1', 'textAlign': 'center'})]

    df = pd.read_json(results_json, orient='records')
    params = _params_from_store(cal_dict) if cal_dict else None
    df_oa  = pd.read_json(oa_data_json, orient='records') if oa_data_json else None
    models = sorted(df['model'].unique())

    graphs = []
    for model in models:
        fig = _make_2d_density(df, model, params, df_oa, selected_doc)
        stats_panel = _make_model_stats_panel(df, model)
        card = html.Div([
            html.Div(
                dcc.Graph(
                    id={'type': 'graph-2d', 'index': model},
                    figure=fig,
                    config={'displayModeBar': False},
                    style={'height': '100%'},
                ),
                style={'height': '380px', 'position': 'relative', 'overflow': 'hidden'},
            ),
            stats_panel,
        ], style={'border': '1px solid #ddd', 'borderRadius': '4px'})
        graphs.append(card)

    return graphs


def _make_model_stats_panel(df, model):
    """Плашка со средними показателями модели под графиком."""
    sub = df[df['model'] == model]
    n = len(sub)
    if n == 0:
        return html.Div()

    model_label = MODEL_SHORT.get(model, model)
    q_mean      = sub['q_inf'].mean()
    z_lex_mean  = sub['z_lex'].mean()
    z_sem_mean  = sub['z_sem'].mean()
    z_comp_mean = sub['z_comp'].mean()
    n_c1        = int((sub['diag_class'] == CLASS_BALANCED).sum())
    pct_c1      = n_c1 / n * 100

    q_color = '#2ecc71' if q_mean >= 0.6 else '#f39c12' if q_mean >= 0.35 else '#e74c3c'
    s  = {'fontSize': '11px', 'color': '#555'}
    sb = {**s, 'fontWeight': 'bold'}

    return html.Div([
        html.Div([
            html.Span('Q̄_inf=', style=s),
            html.Span(f'{q_mean:.3f}', style={**sb, 'color': q_color, 'fontSize': '13px'}),
            html.Span(f'  c1={pct_c1:.0f}%', style={**sb, 'color': CLASS_COLORS[1], 'fontSize': '13px'}),
            html.Span(f'  n={n}', style=s),
        ]),
        html.Div([
            html.Span(f'z̄_lex={z_lex_mean:+.2f}', style=s),
            html.Span(f'  z̄_sem={z_sem_mean:+.2f}', style=s),
            html.Span(f'  z̄_comp={z_comp_mean:+.2f}', style=s),
        ]),
    ], style={'padding': '4px 8px', 'background': '#f8f9fa',
              'borderTop': '1px solid #eee', 'lineHeight': '1.4'})


def _make_2d_density(df, model, params, df_oa, selected_doc):
    """Density-plot (Histogram2dContour + scatter) для одной модели."""
    sub = df[df['model'] == model]
    model_label = MODEL_SHORT.get(model, model)

    fig = make_subplots(
        rows=2, cols=2,
        column_widths=[0.82, 0.18],
        row_heights=[0.18, 0.82],
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.02,
        vertical_spacing=0.02,
    )

    # ── Контур распределения СР ──
    # fig.add_trace(go.Histogram2dContour(
    #     x=sub['z_lex'], y=sub['z_sem'],
    #     colorscale='Viridis', showscale=False, ncontours=12,
    #     contours=dict(showlines=False),
    #     name='Плотность',
    # ), row=2, col=1)

    # ── ОА-распределение: фоновый контур ──
    if df_oa is not None and len(df_oa) > 0:
        fig.add_trace(
            go.Histogram2dContour(
                x=df_oa['z_lex'], y=df_oa['z_sem'],
                colorscale='Blues', showscale=False,
                opacity=0.25, name='ОА', showlegend=False,
                hoverinfo='skip', ncontours=8,
            ),
            row=2, col=1,
        )

    # ── Scatter: точки по классам ──
    for cls in sorted(CLASS_COLORS.keys()):
        mask = sub['diag_class'] == cls
        if mask.sum() == 0:
            continue
        d = sub[mask]
        fig.add_trace(
            go.Scatter(
                x=d['z_lex'], y=d['z_sem'],
                mode='markers',
                marker=dict(color=CLASS_COLORS[cls], size=5, opacity=0.75,
                            line=dict(width=0)),
                name=f'c{cls}: {CLASS_NAMES.get(cls, "")}',
                customdata=d[['doc_id', 'q_inf', 'diag_class', 'z_comp']].values,
                hovertemplate=(
                    'doc=%{customdata[0]}<br>'
                    'z_lex=%{x:.2f}  z_sem=%{y:.2f}<br>'
                    'z_comp=%{customdata[3]:.2f}<br>'
                    f'c{cls}: {CLASS_NAMES.get(cls, "")}<br>'
                    'Q_inf=%{customdata[1]:.3f}<extra></extra>'
                ),
                showlegend=False,
            ),
            row=2, col=1,
        )

    # ── Выделенный документ ──
    if selected_doc is not None:
        sel = sub[sub['doc_id'] == selected_doc]
        if len(sel) > 0:
            fig.add_trace(
                go.Scatter(
                    x=sel['z_lex'], y=sel['z_sem'],
                    mode='markers',
                    marker=dict(color='red', size=14, symbol='x',
                                line=dict(width=2, color='black')),
                    showlegend=False, hoverinfo='skip',
                ),
                row=2, col=1,
            )

    # ── ν-пороговые линии ──
    if params is not None:
        line_style = dict(color='rgba(44,160,44,0.7)', width=1.0, dash='dash')
        line_style = dict(color='#2ca02c', width=1.0, dash='dash')
        if params.nu_lex_lo is not None:
            fig.add_vline(x=params.nu_lex_lo, line=line_style, row=2, col=1)
        if params.nu_lex_hi is not None:
            fig.add_vline(x=params.nu_lex_hi, line=line_style, row=2, col=1)
        
        # line_style = dict(color='rgba(31,119,180,0.7)', width=1.0, dash='dash')
        line_style = dict(color='#2ca02c', width=1.0, dash='dash')
        if params.nu_sem_lo is not None:
            fig.add_hline(y=params.nu_sem_lo, line=line_style, row=2, col=1)
        if params.nu_sem_hi is not None:
            fig.add_hline(y=params.nu_sem_hi, line=line_style, row=2, col=1)

    # if params is not None:
    #     fig.add_shape(type='rect', 
    #                   x0=params.nu_lex_lo,
    #                   x1=params.nu_lex_hi,
    #                   y0=params.nu_sem_lo,
    #                   y1=params.nu_sem_hi,
    #                   fillcolor='rgba(46,204,113,0.08)', line=dict(color='#2ecc71', width=1, dash='dash'))

    # ── Маргинальные гистограммы ──
    fig.add_trace(go.Histogram(x=sub['z_lex'], nbinsx=40,
                               marker_color="#9bc6ed", showlegend=False), row=1, col=1)
    fig.add_trace(go.Histogram(y=sub['z_sem'], nbinsy=40,
                               marker_color='#9bc6ed', showlegend=False), row=2, col=2)

    fig.update_layout(
        title=dict(text=model_label, font=dict(size=12)),
        margin=dict(l=40, r=10, t=35, b=35),
        plot_bgcolor='white',
        paper_bgcolor='white',
        height=380,
    )
    fig.update_xaxes(gridcolor='#eee', gridwidth=0.5, zeroline=True, zerolinewidth=0.5)
    fig.update_yaxes(gridcolor='#eee', gridwidth=0.5, zeroline=True, zerolinewidth=0.5)
    # Скрыть оси маргинальных гистограмм
    fig.update_yaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(showticklabels=False, row=2, col=2)

    return fig


# ═══════════════════════════════════════════════════════════════════════
# Callback 3: Клик по точке → выбор документа
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('store-selected-doc', 'data'),
    Input({'type': 'graph-2d', 'index': ALL}, 'clickData'),
    prevent_initial_call=True,
)
def on_click(click_data_list):
    for cd in click_data_list:
        if cd is not None:
            point = cd['points'][0]
            if 'customdata' in point:
                return int(point['customdata'][0])
    return no_update


# ═══════════════════════════════════════════════════════════════════════
# Callback 4: Инфо-панель
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('div-info-panel', 'children'),
    Input('store-selected-doc', 'data'),
    State('store-results',      'data'),
)
def update_info_panel(selected_doc, results_json):
    if selected_doc is None or results_json is None:
        return html.Div('Кликните на точку на графике',
                        style={'color': '#999', 'fontStyle': 'italic'})

    df  = pd.read_json(results_json, orient='records')
    sub = df[df['doc_id'] == selected_doc].sort_values('q_inf', ascending=False)

    if len(sub) == 0:
        return html.Div(f'Документ {selected_doc} не найден')

    pub_id      = int(sub.iloc[0]['publication_id'])
    first_model = sub.iloc[0]['model']
    texts       = tsm_db.load_texts_from_db(db, pub_id, first_model)

    children = [
        html.H4(f'Документ #{selected_doc} (pub_id={pub_id})',
                style={'margin': '0 0 10px 0', 'color': '#2c3e50'}),
    ]

    # Таблица моделей
    table_rows = [html.Tr([
        html.Th('Модель',  style={'padding': '4px 8px', 'textAlign': 'left'}),
        html.Th('Класс',   style={'padding': '4px 8px'}),
        html.Th('Q_inf',   style={'padding': '4px 8px'}),
        html.Th('z_lex',   style={'padding': '4px 8px'}),
        html.Th('z_sem',   style={'padding': '4px 8px'}),
        html.Th('z_comp',  style={'padding': '4px 8px'}),
        html.Th('q_lex',   style={'padding': '4px 8px'}),
        html.Th('q_sem',   style={'padding': '4px 8px'}),
        html.Th('q_comp',  style={'padding': '4px 8px'}),
    ], style={'background': '#2c3e50', 'color': 'white', 'fontSize': '11px'})]

    for _, row in sub.iterrows():
        cls   = int(row['diag_class'])
        color = CLASS_COLORS.get(cls, '#ccc')
        cls_label = f'c{cls}: {CLASS_NAMES.get(cls, "")}'
        table_rows.append(html.Tr([
            html.Td(MODEL_SHORT.get(row['model'], row['model']),
                    style={'padding': '3px 8px', 'fontWeight': 'bold'}),
            html.Td(cls_label,
                    style={'padding': '3px 8px', 'color': color, 'fontWeight': 'bold',
                           'whiteSpace': 'nowrap'}),
            html.Td(f'{row["q_inf"]:.3f}', style={'padding': '3px 8px', 'textAlign': 'center'}),
            html.Td(f'{row["z_lex"]:+.2f}', style={'padding': '3px 8px', 'textAlign': 'center'}),
            html.Td(f'{row["z_sem"]:+.2f}', style={'padding': '3px 8px', 'textAlign': 'center'}),
            html.Td(f'{row["z_comp"]:+.2f}', style={'padding': '3px 8px', 'textAlign': 'center'}),
            html.Td(f'{row["q_lex"]:.3f}',  style={'padding': '3px 8px', 'textAlign': 'center'}),
            html.Td(f'{row["q_sem"]:.3f}',  style={'padding': '3px 8px', 'textAlign': 'center'}),
            html.Td(f'{row["q_comp"]:.3f}', style={'padding': '3px 8px', 'textAlign': 'center'}),
        ], style={'borderBottom': f'2px solid {color}', 'fontSize': '11px'}))

    children.append(html.Table(table_rows, style={
        'borderCollapse': 'collapse', 'width': '100%', 'marginBottom': '15px',
    }))

    # Тексты
    if texts.get('target_summary'):
        children.append(_collapsible_text_block(
            title='Авторский реферат',
            text=texts['target_summary'],
            border_color='#2c3e50',
            bg_color='#f0f0f0',
        ))

    if len(sub) > 0:
        best  = sub.iloc[0]
        worst = sub.iloc[-1]

        for label, row in [('Лучший', best), ('Худший', worst)]:
            model_col   = row['model']
            model_texts = tsm_db.load_texts_from_db(db, pub_id, model_col)
            model_text  = model_texts.get('model_summary', '')
            if not model_text:
                continue
            cls   = int(row['diag_class'])
            color = CLASS_COLORS.get(cls, '#ccc')
            children.append(_collapsible_text_block(
                title=f'{label}: {MODEL_SHORT.get(model_col, model_col)}',
                subtitle=f'c{cls}: {CLASS_NAMES.get(cls, "")} (Q_inf={row["q_inf"]:.3f})',
                text=model_text,
                border_color=color,
                bg_color=f'{color}11',
                open_default=True,
            ))

        shown_models = {best['model'], worst['model']}
        rest = sub[~sub['model'].isin(shown_models)]
        if len(rest) > 0:
            rest_blocks = []
            for _, row in rest.iterrows():
                model_col   = row['model']
                model_texts = tsm_db.load_texts_from_db(db, pub_id, model_col)
                model_text  = model_texts.get('model_summary', '')
                if not model_text:
                    continue
                cls   = int(row['diag_class'])
                color = CLASS_COLORS.get(cls, '#ccc')
                rest_blocks.append(_collapsible_text_block(
                    title=MODEL_SHORT.get(model_col, model_col),
                    subtitle=f'c{cls}: {CLASS_NAMES.get(cls, "")} (Q_inf={row["q_inf"]:.3f})',
                    text=model_text,
                    border_color=color,
                    bg_color=f'{color}11',
                    open_default=False,
                ))

            if rest_blocks:
                children.append(html.Details([
                    html.Summary(f'Остальные модели ({len(rest_blocks)})',
                                 style={'cursor': 'pointer', 'fontWeight': 'bold',
                                        'fontSize': '13px', 'padding': '6px 0',
                                        'color': '#2c3e50'}),
                    html.Div(rest_blocks, style={'paddingTop': '6px'}),
                ], open=False, style={'marginBottom': '10px',
                                      'border': '1px solid #ddd', 'borderRadius': '4px',
                                      'padding': '6px 10px'}))

    return children


def _collapsible_text_block(title, text, border_color='#ccc', bg_color='#f8f8f8',
                            subtitle=None, open_default=True, preview_len=400):
    title_parts = [html.Strong(title, style={'color': border_color})]
    if subtitle:
        title_parts.append(html.Span(f' — {subtitle}',
                                     style={'fontSize': '11px', 'color': '#666'}))
    title_parts.append(html.Span(f' ({len(text)} симв.)',
                                 style={'color': '#999', 'fontSize': '11px'}))
    text_style = {
        'padding': '6px', 'background': bg_color,
        'borderLeft': f'3px solid {border_color}', 'borderRadius': '4px',
        'fontSize': '12px', 'marginTop': '4px', 'whiteSpace': 'pre-wrap',
    }
    if len(text) <= preview_len:
        body = html.Div(text, style=text_style)
    else:
        body = html.Div([
            html.Div(text[:preview_len] + '…', style=text_style),
            html.Details([
                html.Summary('Развернуть полностью',
                             style={'cursor': 'pointer', 'fontSize': '11px',
                                    'color': '#3498db', 'padding': '4px 0',
                                    'userSelect': 'none'}),
                html.Div(text, style=text_style),
            ], open=False),
        ])
    return html.Div([html.Div(title_parts), body], style={'marginBottom': '10px'})


# ═══════════════════════════════════════════════════════════════════════
# Callback 5: 3D график
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('div-3d-graph', 'children'),
    Output('div-3d-graph', 'style'),
    Input('toggle-3d',         'value'),
    Input('store-results',     'data'),
    Input('store-selected-doc','data'),
)
def update_3d_graph(toggle_value, results_json, selected_doc):
    if 'show' not in (toggle_value or []) or results_json is None:
        return [], {'display': 'none'}

    df     = pd.read_json(results_json, orient='records')
    fig    = go.Figure()
    symbols = ['circle', 'square', 'diamond', 'cross', 'x',
               'circle-open', 'square-open', 'diamond-open']
    models = sorted(df['model'].unique())

    for i, model in enumerate(models):
        sub         = df[df['model'] == model]
        model_label = MODEL_SHORT.get(model, model)
        colors      = [CLASS_COLORS.get(int(d), '#ccc') for d in sub['diag_class']]

        fig.add_trace(go.Scatter3d(
            x=sub['z_lex'], y=sub['z_sem'], z=sub['z_comp'],
            mode='markers',
            marker=dict(color=colors, size=4, opacity=0.6,
                        symbol=symbols[i % len(symbols)]),
            name=model_label,
            customdata=sub[['doc_id', 'q_inf', 'diag_class']].values,
            hovertemplate=(
                f'{model_label}<br>'
                'doc=%{customdata[0]}<br>'
                'z_lex=%{x:.2f}  z_sem=%{y:.2f}  z_comp=%{z:.2f}<br>'
                'Q_inf=%{customdata[1]:.3f}<br>'
                'class=%{customdata[2]}<extra></extra>'
            ),
        ))

    # Выделенный документ
    if selected_doc is not None:
        sel = df[df['doc_id'] == selected_doc]
        if len(sel) > 0:
            fig.add_trace(go.Scatter3d(
                x=sel['z_lex'], y=sel['z_sem'], z=sel['z_comp'],
                mode='markers',
                marker=dict(color='red', size=8, symbol='x',
                            line=dict(width=2, color='black')),
                name=f'doc #{selected_doc}', showlegend=True,
            ))

    fig.update_layout(
        scene=dict(
            xaxis_title='z_lex', yaxis_title='z_sem', zaxis_title='z_comp',
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        height=550,
        legend=dict(font=dict(size=11)),
    )

    return ([dcc.Graph(figure=fig, style={'height': '550px'})],
            {'display': 'block', 'marginBottom': '15px', 'border': '1px solid #ddd'})


# ═══════════════════════════════════════════════════════════════════════
# Callback 6: Вычисление метрик ручного ввода (Вкладка 2)
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('div-manual-results', 'children'),
    Input('btn-compute-manual', 'n_clicks'),
    State('textarea-source',         'value'),
    State('textarea-summary',        'value'),
    State('textarea-reference',      'value'),
    State('store-calibration',       'data'),
    State('store-thresholds',        'data'),
    State('store-results',           'data'),
    State('dd-lex-metric',           'value'),
    State('dd-sem-metric',           'value'),
    State('radio-rouge-measure',     'value'),
    State('radio-bertscore-measure', 'value'),
    prevent_initial_call=True,
)
def compute_manual_metrics(n_clicks, source_text, summary_text, reference_text,
                           calibration, thresholds, results_json,
                           lex_mode, sem_mode, rouge_measure, bertscore_measure):
    if not source_text or not source_text.strip():
        return html.Div('Введите исходный текст.', style={'color': '#e74c3c', 'fontWeight': 'bold'})
    if not summary_text or not summary_text.strip():
        return html.Div('Введите реферат.', style={'color': '#e74c3c', 'fontWeight': 'bold'})
    if calibration is None or thresholds is None:
        return html.Div(
            'Сначала запустите анализ на вкладке «Анализ моделей» (нажмите «Применить»).',
            style={'color': '#e74c3c', 'fontWeight': 'bold'},
        )
    if sem_mode and sem_mode.startswith('emb:'):
        return html.Div(
            'Embedding-метрики не поддерживаются для ручного ввода. '
            'Выберите BERTScore на вкладке «Анализ моделей».',
            style={'color': '#e74c3c'},
        )

    source_text    = source_text.strip()
    summary_text   = summary_text.strip()
    reference_text = reference_text.strip() if reference_text else None

    # 1. Вычислить метрики
    try:
        all_metrics = mc.compute_all_metrics(
            source=source_text,
            summary=summary_text,
            reference=reference_text,
            device='cuda',
        )
    except Exception as e:
        return html.Div(f'Ошибка вычисления метрик: {e}', style={'color': '#e74c3c'})

    # 2. Оценить через старый движок (z-оценки, legacy Q)
    try:
        result = eng.evaluate_manual_input(
            metrics_dict=all_metrics,
            calibration=calibration,
            thresholds=thresholds,
            lex_mode=lex_mode or 'rouge1',
            sem_mode=sem_mode or 'bertscore',
            rouge_measure=rouge_measure or 'p',
            bertscore_measure=bertscore_measure or 'f',
            alpha=0.35, beta=0.30, gamma=0.10, delta=0.25,
        )
    except Exception as e:
        return html.Div(f'Ошибка оценки: {e}', style={'color': '#e74c3c'})

    if 'error' in result:
        return html.Div(f'Ошибка: {result["error"]}', style={'color': '#e74c3c'})

    # 3. Дополнить ядерной классификацией и Q_inf
    try:
        params    = _params_from_store(calibration)
        z_lex, z_sem, z_comp = result['z_lex'], result['z_sem'], result['z_comp']
        diag_class = classify_kernel(z_lex, z_sem, z_comp, params)
        q_inf      = compute_q_inf(z_lex, z_sem, z_comp, params=params)
        q_lex, q_sem, q_comp = compute_q_axes(z_lex, z_sem, z_comp, params)
        result['diag_class'] = diag_class
        result['q_inf']      = q_inf
        result['q_lex']      = q_lex
        result['q_sem']      = q_sem
        result['q_comp']     = q_comp
    except Exception as e:
        result['diag_class'] = 1
        result['q_inf']      = result.get('Q', 0.0)
        result['q_lex']      = result.get('q_lex', 0.0)
        result['q_sem']      = result.get('q_sem', 0.0)
        result['q_comp']     = result.get('q_comp', 0.0)

    return _build_manual_results_ui(result, all_metrics, thresholds, results_json,
                                    lex_mode, sem_mode, rouge_measure)


def _build_manual_results_ui(result, all_metrics, thresholds, results_json,
                              lex_mode, sem_mode, rouge_measure):
    cls        = int(result.get('diag_class', 1))
    cls_color  = CLASS_COLORS.get(cls, '#ccc')
    cls_label  = f'c{cls}: {CLASS_NAMES.get(cls, "")}'
    has_ref    = result.get('has_reference', False)
    lengths    = all_metrics.get('lengths', {})

    length_items = [
        html.Span(f'ОТ: {lengths.get("source", 0)} симв.', style={'fontSize': '12px'}),
        html.Span(' | '),
        html.Span(f'СР: {lengths.get("summary", 0)} симв.', style={'fontSize': '12px'}),
        html.Span(' | '),
        html.Span(f'Сжатие: {all_metrics.get("compression_ratio", 0):.3f}',
                  style={'fontSize': '12px'}),
    ]
    if lengths.get('reference'):
        length_items += [html.Span(' | '),
                         html.Span(f'АР: {lengths["reference"]} симв.',
                                   style={'fontSize': '12px'})]

    children = [html.Div([
        # ЛЕВАЯ КОЛОНКА: Карточка + таблица метрик
        html.Div([
            html.Div([
                html.Div([
                    html.Span('Класс: ', style={'fontSize': '16px', 'fontWeight': 'bold'}),
                    html.Span(cls_label, style={
                        'fontSize': '16px', 'fontWeight': 'bold', 'color': 'white',
                        'backgroundColor': cls_color, 'padding': '4px 12px',
                        'borderRadius': '4px',
                    }),
                ], style={'marginBottom': '10px'}),

                html.Div([
                    html.Span('Q_inf: ', style={'fontSize': '15px', 'fontWeight': 'bold'}),
                    html.Span(f'{result["q_inf"]:.4f}', style={
                        'fontSize': '20px', 'fontWeight': 'bold', 'color': '#2c3e50',
                    }),
                ], style={'marginBottom': '10px'}),

                html.Div([
                    _z_badge('z_lex',  result['z_lex']),
                    _z_badge('z_sem',  result['z_sem']),
                    _z_badge('z_comp', result['z_comp']),
                ], style={'display': 'flex', 'gap': '8px', 'marginBottom': '10px'}),

                html.Div([
                    html.Strong('q-компоненты:', style={'fontSize': '12px'}),
                    html.Div([
                        html.Span(f'q_lex={result["q_lex"]:.3f}',  style={'fontSize': '12px'}),
                        html.Span(' | ', style={'color': '#ddd'}),
                        html.Span(f'q_sem={result["q_sem"]:.3f}',  style={'fontSize': '12px'}),
                        html.Span(' | ', style={'color': '#ddd'}),
                        html.Span(f'q_comp={result["q_comp"]:.3f}', style={'fontSize': '12px'}),
                    ]),
                ], style={'padding': '6px', 'background': '#f8f9fa', 'borderRadius': '4px',
                          'marginBottom': '10px'}),

                html.Div(length_items, style={'marginBottom': '10px', 'color': '#666'}),

            ], style={'padding': '12px', 'border': f'2px solid {cls_color}',
                      'borderRadius': '8px', 'marginBottom': '12px'}),

            _build_metrics_table(all_metrics),

        ], style={'width': '380px', 'minWidth': '340px'}),

        # ПРАВАЯ КОЛОНКА: 2D + 3D scatter
        html.Div([
            dcc.Graph(
                id='graph-manual-scatter',
                figure=_make_manual_scatter(result, thresholds, results_json),
                config={'displayModeBar': True, 'displaylogo': False},
                style={'height': '500px'},
            ),
            dcc.Graph(
                id='graph-manual-3d',
                figure=_make_manual_scatter_3d(result, thresholds, results_json),
                config={'displayModeBar': True, 'displaylogo': False},
                style={'height': '550px', 'marginTop': '10px', 'border': '1px solid #ddd'},
            ),
        ], style={'flex': '1', 'minWidth': '400px'}),

    ], style={'display': 'flex', 'gap': '20px', 'flexWrap': 'wrap'})]

    return children


def _z_badge(label, value):
    color = '#2ecc71' if abs(value) < 1 else '#f39c12' if abs(value) < 2 else '#e74c3c'
    return html.Span(
        f'{label} = {value:+.3f}',
        style={'fontSize': '13px', 'fontWeight': 'bold', 'padding': '3px 8px',
               'borderRadius': '4px', 'border': f'1px solid {color}', 'color': color},
    )


def _build_metrics_table(all_metrics):
    ot_sr  = all_metrics.get('ot_sr', {})
    ar_sr  = all_metrics.get('ar_sr')

    rows = [html.Tr([
        html.Th('Метрика',  style={'padding': '4px 8px', 'textAlign': 'left'}),
        html.Th('ОТ-СР',    style={'padding': '4px 8px', 'textAlign': 'center'}),
        *([html.Th('АР-СР', style={'padding': '4px 8px', 'textAlign': 'center'})] if ar_sr else []),
    ], style={'background': '#2c3e50', 'color': 'white', 'fontSize': '11px'})]

    def _fmt(val):
        return 'н/д' if val is None else f'{val:.4f}'

    rouge    = ot_sr.get('rouge', {})
    rouge_ar = (ar_sr or {}).get('rouge', {})
    for rtype in ('rouge1', 'rouge2', 'rougeL'):
        for measure, mlabel in [('p', 'P'), ('r', 'R'), ('f', 'F')]:
            val    = rouge.get(rtype, {}).get(measure)
            val_ar = rouge_ar.get(rtype, {}).get(measure) if ar_sr else None
            rows.append(html.Tr([
                html.Td(f'{rtype.upper()} {mlabel}',
                        style={'padding': '2px 8px', 'fontSize': '12px'}),
                html.Td(_fmt(val), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'}),
                *([html.Td(_fmt(val_ar), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'})] if ar_sr else []),
            ], style={'borderBottom': '1px solid #eee'}))

    for metric_key, metric_label in [('bleu', 'BLEU'), ('chrf', 'chrF++'), ('meteor', 'METEOR')]:
        val    = ot_sr.get(metric_key)
        val_ar = (ar_sr or {}).get(metric_key) if ar_sr else None
        rows.append(html.Tr([
            html.Td(metric_label, style={'padding': '2px 8px', 'fontSize': '12px', 'fontWeight': 'bold'}),
            html.Td(_fmt(val), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'}),
            *([html.Td(_fmt(val_ar), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'})] if ar_sr else []),
        ], style={'borderBottom': '1px solid #ddd', 'background': '#f8f9fa'}))

    bs    = ot_sr.get('bertscore')
    bs_ar = (ar_sr or {}).get('bertscore') if ar_sr else None
    if bs is not None:
        for key, label in [('precision', 'P'), ('recall', 'R'), ('f1', 'F1')]:
            val    = bs.get(key)    if isinstance(bs,    dict) else None
            val_ar = bs_ar.get(key) if isinstance(bs_ar, dict) else None
            rows.append(html.Tr([
                html.Td(f'BERTScore {label}', style={'padding': '2px 8px', 'fontSize': '12px'}),
                html.Td(_fmt(val),    style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'}),
                *([html.Td(_fmt(val_ar), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'})] if ar_sr else []),
            ], style={'borderBottom': '1px solid #eee'}))
    else:
        rows.append(html.Tr([
            html.Td('BERTScore', style={'padding': '2px 8px', 'fontSize': '12px'}),
            html.Td('н/д', style={'padding': '2px 8px', 'textAlign': 'center',
                                  'fontSize': '12px', 'color': '#999'}),
            *([html.Td('н/д', style={'padding': '2px 8px', 'textAlign': 'center',
                                     'fontSize': '12px', 'color': '#999'})] if ar_sr else []),
        ], style={'borderBottom': '1px solid #eee'}))

    bleurt_val = ot_sr.get('bleurt')
    bleurt_ar  = (ar_sr or {}).get('bleurt') if ar_sr else None
    rows.append(html.Tr([
        html.Td('BLEURT', style={'padding': '2px 8px', 'fontSize': '12px', 'fontWeight': 'bold'}),
        html.Td(_fmt(bleurt_val), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'}),
        *([html.Td(_fmt(bleurt_ar), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'})] if ar_sr else []),
    ], style={'borderBottom': '1px solid #ddd', 'background': '#f8f9fa'}))

    comp = all_metrics.get('compression_ratio')
    rows.append(html.Tr([
        html.Td('Сжатие', style={'padding': '2px 8px', 'fontSize': '12px', 'fontWeight': 'bold'}),
        html.Td(_fmt(comp), style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'}),
        *([html.Td('—', style={'padding': '2px 8px', 'textAlign': 'center', 'fontSize': '12px'})] if ar_sr else []),
    ], style={'background': '#f8f9fa'}))

    return html.Div([
        html.Strong('Все метрики', style={'fontSize': '13px', 'marginBottom': '6px',
                                          'display': 'block'}),
        html.Table(rows, style={'borderCollapse': 'collapse', 'width': '100%',
                                'border': '1px solid #ddd'}),
    ])


def _make_manual_scatter(result, thresholds, results_json):
    """Scatter plot вкладки 2: фон моделей + точка ручного реферата."""
    fig = go.Figure()

    # Пороговые линии (из ν-значений)
    if thresholds:
        tll = thresholds.get('tau_lex_lower', -2)
        tlu = thresholds.get('tau_lex_upper',  2)
        tsl = thresholds.get('tau_sem_lower', -2)
        tsu = thresholds.get('tau_sem_upper',  2)
        fig.add_shape(type='rect', x0=tll, x1=tlu, y0=tsl, y1=tsu,
                      fillcolor='rgba(44,160,44,0.08)',
                      line=dict(color='#2ca02c', width=1, dash='dash'))

    # Фоновые точки моделей
    if results_json:
        try:
            df = pd.read_json(results_json, orient='records')
            colors = [CLASS_COLORS.get(int(d), '#ccc') for d in df['diag_class']]
            fig.add_trace(go.Scatter(
                x=df['z_lex'], y=df['z_sem'],
                mode='markers',
                marker=dict(color=colors, size=4, opacity=0.15),
                name='Модели', hoverinfo='skip', showlegend=True,
            ))
        except Exception:
            pass

    # Точка ручного реферата
    cls       = int(result.get('diag_class', 1))
    cls_color = CLASS_COLORS.get(cls, '#ccc')
    cls_label = f'c{cls}: {CLASS_NAMES.get(cls, "")}'

    fig.add_trace(go.Scatter(
        x=[result['z_lex']], y=[result['z_sem']],
        mode='markers+text',
        marker=dict(color=cls_color, size=18, symbol='star',
                    line=dict(width=2, color='#2c3e50')),
        text=[f'  {cls_label}'],
        textposition='middle right',
        textfont=dict(size=12, color=cls_color),
        name='Ручной реферат',
        hovertemplate=(
            f'Ручной реферат<br>'
            f'z_lex=%{{x:.3f}}<br>'
            f'z_sem=%{{y:.3f}}<br>'
            f'z_comp={result["z_comp"]:.3f}<br>'
            f'Q_inf={result["q_inf"]:.4f}<br>'
            f'{cls_label}<extra></extra>'
        ),
        showlegend=True,
    ))

    fig.update_layout(
        title=dict(text='Позиция реферата среди моделей', font=dict(size=14)),
        xaxis=dict(title='z_lex', zeroline=True, zerolinewidth=0.5),
        yaxis=dict(title='z_sem', zeroline=True, zerolinewidth=0.5),
        margin=dict(l=50, r=20, t=40, b=40),
        plot_bgcolor='white', paper_bgcolor='white', height=500,
        legend=dict(yanchor='top', y=0.99, xanchor='left', x=0.01,
                    bgcolor='rgba(255,255,255,0.8)', font=dict(size=11)),
    )
    fig.update_xaxes(gridcolor='#eee', gridwidth=0.5)
    fig.update_yaxes(gridcolor='#eee', gridwidth=0.5)
    return fig


def _make_manual_scatter_3d(result, thresholds, results_json):
    """3D scatter вкладки 2: фон моделей + точка ручного реферата."""
    fig     = go.Figure()
    symbols = ['circle', 'square', 'diamond', 'cross', 'x', 'circle-open',
               'square-open', 'diamond-open']

    if results_json:
        try:
            df     = pd.read_json(results_json, orient='records')
            models = sorted(df['model'].unique())
            for i, model in enumerate(models):
                sub         = df[df['model'] == model]
                model_label = MODEL_SHORT.get(model, model)
                colors      = [CLASS_COLORS.get(int(d), '#ccc') for d in sub['diag_class']]
                fig.add_trace(go.Scatter3d(
                    x=sub['z_lex'], y=sub['z_sem'], z=sub['z_comp'],
                    mode='markers',
                    marker=dict(color=colors, size=3, opacity=0.2,
                                symbol=symbols[i % len(symbols)]),
                    name=model_label, hoverinfo='skip',
                ))
        except Exception:
            pass

    cls       = int(result.get('diag_class', 1))
    cls_color = CLASS_COLORS.get(cls, '#ccc')
    cls_label = f'c{cls}: {CLASS_NAMES.get(cls, "")}'

    fig.add_trace(go.Scatter3d(
        x=[result['z_lex']], y=[result['z_sem']], z=[result['z_comp']],
        mode='markers+text',
        marker=dict(color=cls_color, size=10, symbol='diamond',
                    line=dict(width=2, color='#2c3e50')),
        text=[cls_label],
        textposition='top center',
        textfont=dict(size=12, color=cls_color),
        name='Ручной реферат',
        hovertemplate=(
            f'Ручной реферат<br>'
            f'z_lex=%{{x:.3f}}<br>'
            f'z_sem=%{{y:.3f}}<br>'
            f'z_comp=%{{z:.3f}}<br>'
            f'Q_inf={result["q_inf"]:.4f}<br>'
            f'{cls_label}<extra></extra>'
        ),
        showlegend=True,
    ))

    fig.update_layout(
        title=dict(text='3D: позиция реферата (z_lex × z_sem × z_comp)', font=dict(size=13)),
        scene=dict(
            xaxis_title='z_lex', yaxis_title='z_sem', zaxis_title='z_comp',
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
        ),
        margin=dict(l=0, r=0, t=35, b=0),
        height=550,
        legend=dict(font=dict(size=11)),
    )
    return fig


# ═══════════════════════════════════════════════════════════════════════
# Callback 7: Форма штрафных ядер (A1)
# ═══════════════════════════════════════════════════════════════════════

def _nu_for_custom_hk(q_thr: float, h: float, k: float,
                      shape: str = 'gaussian_asymmetric') -> tuple[float, float]:
    """Находит ν_lo, ν_hi: точки z, где q_kernel(z, h, k) = q_thr."""
    z = np.linspace(-8, 8, 8001)
    qv = np.array([q_kernel(zi, shape=shape, h=h, k=k) for zi in z])
    diff = qv - q_thr
    sgn  = np.where(diff == 0, 1.0, np.sign(diff))
    cross = np.where(np.diff(sgn) != 0)[0]
    if len(cross) == 0:
        return float(z[0]), float(z[-1])
    return float(z[cross[0]]), float(z[cross[-1]])


def _classify_custom_nu(z_lex, z_sem, z_comp,
                        nu_lex_lo, nu_lex_hi,
                        nu_sem_lo, nu_sem_hi,
                        nu_comp_lo, nu_comp_hi) -> int:
    """Классификация с кастомными ν-порогами (тот же приоритет, что classify_kernel)."""
    if z_comp > nu_comp_hi: return 5   # comp_redundant
    if z_comp < nu_comp_lo: return 6   # comp_incomplete
    if z_sem  < nu_sem_lo:  return 3   # sem_incomplete
    if z_sem  > nu_sem_hi:  return 7   # sem_incomplete
    if z_lex  > nu_lex_hi:  return 2   # copying
    if z_lex  < nu_lex_lo:  return 4   # lex_incomplete
    return 1                           # balanced


@callback(
    Output('graph-kernel-shapes', 'figure'),
    Input('input-h-lex',       'value'),
    Input('input-k-lex',       'value'),
    Input('input-h-sem',       'value'),
    Input('input-k-sem',       'value'),
    Input('input-h-comp',      'value'),
    Input('input-k-comp',      'value'),
    Input('store-calibration', 'data'),
)
def update_kernel_shapes(
    h_lex, k_lex,
    h_sem, k_sem,
    h_comp, k_comp,
    cal_dict):
    """Перерисовывает три графика q_i(z) при изменении H/K или калибровки."""
    empty = go.Figure()
    if cal_dict is None:
        return empty

    h_lex  = float(h_lex  or 1.0)
    k_lex  = float(k_lex  or 1.0)
    h_sem  = float(h_sem  or 2.0)
    k_sem  = float(k_sem  or 3.0)
    h_comp = float(h_comp or 1.5)
    k_comp = float(k_comp or 3.0)

    q_thr_lex  = cal_dict.get('q_thr_lex')
    q_thr_sem  = cal_dict.get('q_thr_sem')
    q_thr_comp = cal_dict.get('q_thr_comp')
    if any(v is None for v in (q_thr_lex, q_thr_sem, q_thr_comp)):
        return empty

    z_grid = np.linspace(-4, 6, 501)
    # q_lex_v  = np.array([q_kernel(z) for z in z_grid])
    q_lex_v  = np.array([q_kernel(z, shape='gaussian_asymmetric', h=h_lex,  k=k_lex)  for z in z_grid])
    q_sem_v  = np.array([q_kernel(z, shape='gaussian_asymmetric', h=h_sem,  k=k_sem)  for z in z_grid])
    q_comp_v = np.array([q_kernel(z, shape='gaussian_asymmetric', h=h_comp, k=k_comp) for z in z_grid])

    # ν для кастомных H/K
    nu_lex_lo,  nu_lex_hi  = _nu_for_custom_hk(q_thr_lex,  1.0,   1.0,   'gaussian')
    nu_sem_lo,  nu_sem_hi  = _nu_for_custom_hk(q_thr_sem,  h_sem,  k_sem)
    nu_comp_lo, nu_comp_hi = _nu_for_custom_hk(q_thr_comp, h_comp, k_comp)

    panels = [
        ('z_lex (симм.)',    q_lex_v,  q_thr_lex,  nu_lex_lo,  nu_lex_hi),
        ('z_sem (асимм.)',   q_sem_v,  q_thr_sem,  nu_sem_lo,  nu_sem_hi),
        ('z_comp (асимм.)', q_comp_v, q_thr_comp, nu_comp_lo, nu_comp_hi),
    ]

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=[p[0] for p in panels],
                        shared_yaxes=False)

    for col, (title, qv, qt, nu_lo, nu_hi) in enumerate(panels, 1):
        # Основная кривая
        fig.add_trace(go.Scatter(
            x=z_grid, y=qv, mode='lines',
            line=dict(color='#333', width=2),
            showlegend=False,
            hovertemplate='z=%{x:.2f}  q=%{y:.3f}<extra></extra>',
        ), row=1, col=col)

        # Заливка нарушения (q < q_thr)
        viol = qv < qt
        fig.add_trace(go.Scatter(
            x=np.concatenate([z_grid[viol], z_grid[viol][::-1]]),
            y=np.concatenate([qv[viol], np.full(viol.sum(), qt)[::-1]]),
            fill='toself', fillcolor='rgba(214,39,40,0.18)',
            line=dict(width=0), showlegend=False, hoverinfo='skip',
        ), row=1, col=col)

        # q_thr — горизонталь
        fig.add_hline(y=qt,
                      line=dict(color='#d62728', width=1.3, dash='dash'),
                      annotation_text=f'q_thr={qt:.3f}',
                      annotation_font_size=10,
                      row=1, col=col)

        # ν-линии — вертикали
        for nu, lbl in [(nu_lo, f'ν_lo={nu_lo:.2f}'), (nu_hi, f'ν_hi={nu_hi:.2f}')]:
            fig.add_vline(x=nu,
                          line=dict(color='#d62728', width=1.3, dash='dot'),
                          annotation_text=lbl,
                          annotation_font_size=9,
                          row=1, col=col)

        # Нулевая линия
        fig.add_vline(x=0, line=dict(color='#bbb', width=1), row=1, col=col)

    fig.update_layout(
        height=280,
        margin=dict(l=40, r=10, t=50, b=35),
        plot_bgcolor='white', paper_bgcolor='white',
    )
    fig.update_yaxes(range=[-0.04, 1.12], gridcolor='#eee', gridwidth=0.5,
                     tickformat='.2f')
    fig.update_xaxes(gridcolor='#eee', gridwidth=0.5, zeroline=False)

    return fig


# ═══════════════════════════════════════════════════════════════════════
# Callback 8: Интерактивный зонд (A7)
# ═══════════════════════════════════════════════════════════════════════

@callback(
    Output('graph-probe',    'figure'),
    Output('div-probe-info', 'children'),
    Input('slider-probe-zlex',  'value'),
    Input('slider-probe-zsem',  'value'),
    Input('slider-probe-zcomp', 'value'),
    Input('input-h-lex',        'value'),
    Input('input-k-lex',        'value'),
    Input('input-h-sem',        'value'),
    Input('input-k-sem',        'value'),
    Input('input-h-comp',       'value'),
    Input('input-k-comp',       'value'),
    Input('store-calibration',  'data'),
)
def update_probe(z_lex, z_sem, z_comp,
                 h_lex, k_lex,
                 h_sem, k_sem,
                 h_comp, k_comp,
                 cal_dict):
    """Обновляет бар-чарт q-компонент и инфо-карточку класса."""
    empty_fig = go.Figure()
    empty_info = html.Div('Нет калибровки', style={'color': '#999', 'fontStyle': 'italic'})
    if cal_dict is None:
        return empty_fig, empty_info

    z_lex  = float(z_lex  or 0.0)
    z_sem  = float(z_sem  or 0.0)
    z_comp = float(z_comp or 0.0)
    
    h_lex  = float(h_lex  or 1.0)
    k_lex  = float(k_lex  or 1.0)
    h_sem  = float(h_sem  or 2.0)
    k_sem  = float(k_sem  or 3.0)
    h_comp = float(h_comp or 1.5)
    k_comp = float(k_comp or 3.0)

    q_thr_lex  = cal_dict.get('q_thr_lex')
    q_thr_sem  = cal_dict.get('q_thr_sem')
    q_thr_comp = cal_dict.get('q_thr_comp')
    if any(v is None for v in (q_thr_lex, q_thr_sem, q_thr_comp)):
        return empty_fig, empty_info

    # q-значения с кастомными H/K
    q_lex_v  = q_kernel(z_lex)
    q_sem_v  = q_kernel(z_sem,  shape='gaussian_asymmetric', h=h_sem,  k=k_sem)
    q_comp_v = q_kernel(z_comp, shape='gaussian_asymmetric', h=h_comp, k=k_comp)

    # Кастомные ν-пороги и классификация
    nu_lex_lo,  nu_lex_hi  = _nu_for_custom_hk(q_thr_lex,  1.0,   1.0,   'gaussian')
    nu_sem_lo,  nu_sem_hi  = _nu_for_custom_hk(q_thr_sem,  h_sem,  k_sem)
    nu_comp_lo, nu_comp_hi = _nu_for_custom_hk(q_thr_comp, h_comp, k_comp)
    cls = _classify_custom_nu(z_lex, z_sem, z_comp,
                               nu_lex_lo, nu_lex_hi,
                               nu_sem_lo, nu_sem_hi,
                               nu_comp_lo, nu_comp_hi)

    # Q_inf через штатные params (дефолтные H/K калибровки)
    params = _params_from_store(cal_dict)
    q_inf  = compute_q_inf(z_lex, z_sem, z_comp, params=params)

    cls_code  = CLASS_CODES.get(cls, f'c{cls}')
    cls_name  = CLASS_NAMES.get(cls, '?')
    cls_color = CLASS_COLORS.get(cls, '#999')

    # ── Бар-чарт ──
    q_vals  = [q_lex_v,  q_sem_v,  q_comp_v]
    q_thrs  = [q_thr_lex, q_thr_sem, q_thr_comp]
    labels  = ['q_lex', 'q_sem', 'q_comp']
    colors  = ['#d62728' if q < qt else '#5b9bd5'
               for q, qt in zip(q_vals, q_thrs)]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=q_vals,
        marker_color=colors,
        marker_line_color='#333', marker_line_width=0.8,
        text=[f'{v:.3f}' for v in q_vals],
        textposition='outside',
        hovertemplate='%{x}: %{y:.3f}<extra></extra>',
    ))
    # Пунктир q_thr для каждого столбца
    for i, qt in enumerate(q_thrs):
        fig.add_shape(type='line',
                      x0=i - 0.4, x1=i + 0.4, y0=qt, y1=qt,
                      line=dict(color='#111', width=1.5, dash='dash'))

    fig.update_layout(
        title=dict(text='q-компоненты (кастомные H/K)', font=dict(size=12)),
        yaxis=dict(range=[0, 1.18], gridcolor='#eee', gridwidth=0.5),
        xaxis=dict(gridcolor='#eee'),
        plot_bgcolor='white', paper_bgcolor='white',
        margin=dict(l=40, r=10, t=40, b=30),
        height=280,
        showlegend=False,
    )

    # ── Инфо-карточка ──
    def _q_style(q, qt):
        return {'fontSize': '12px', 'color': '#d62728' if q < qt else '#2c3e50'}

    info = html.Div([
        html.Div(f'c{cls} — {cls_code}', style={
            'fontSize': '17px', 'fontWeight': 'bold',
            'color': cls_color, 'marginBottom': '3px'}),
        html.Div(cls_name, style={'fontSize': '12px', 'color': '#666', 'marginBottom': '8px'}),
        html.Div(f'Q_inf = {q_inf:.4f}', style={
            'fontSize': '15px', 'fontWeight': 'bold', 'marginBottom': '6px'}),
        html.Div(f'z = ({z_lex:+.2f}, {z_sem:+.2f}, {z_comp:+.2f})',
                 style={'fontSize': '11px', 'color': '#666', 'marginBottom': '8px'}),
        html.Hr(style={'margin': '4px 0'}),
        html.Div(f'q_lex  = {q_lex_v:.3f}',  style=_q_style(q_lex_v,  q_thr_lex)),
        html.Div(f'q_sem  = {q_sem_v:.3f}',  style=_q_style(q_sem_v,  q_thr_sem)),
        html.Div(f'q_comp = {q_comp_v:.3f}', style=_q_style(q_comp_v, q_thr_comp)),
        html.Hr(style={'margin': '6px 0 4px 0'}),
        html.Div([
            html.Span('ν_lex: ',  style={'fontSize': '10px', 'color': '#888'}),
            html.Span(f'[{nu_lex_lo:.2f}, {nu_lex_hi:.2f}]',
                      style={'fontSize': '10px'}),
        ]),
        html.Div([
            html.Span('ν_sem: ',  style={'fontSize': '10px', 'color': '#888'}),
            html.Span(f'[{nu_sem_lo:.2f}, {nu_sem_hi:.2f}]',
                      style={'fontSize': '10px'}),
        ]),
        html.Div([
            html.Span('ν_comp: ', style={'fontSize': '10px', 'color': '#888'}),
            html.Span(f'[{nu_comp_lo:.2f}, {nu_comp_hi:.2f}]',
                      style={'fontSize': '10px'}),
        ]),
    ], style={
        'padding': '10px', 'border': f'2px solid {cls_color}',
        'borderRadius': '6px', 'textAlign': 'center',
    })

    return fig, info


# ═══════════════════════════════════════════════════════════════════════
# Автозапуск при старте
# ═══════════════════════════════════════════════════════════════════════

app.clientside_callback(
    """
    function(n) {
        setTimeout(function() {
            var btn = document.getElementById('btn-apply');
            if (btn) btn.click();
        }, 500);
        return '';
    }
    """,
    Output('btn-apply', 'title'),
    Input('btn-apply', 'id'),
)


# ═══════════════════════════════════════════════════════════════════════
# Запуск
# ═══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8050)
