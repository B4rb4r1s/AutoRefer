# Задание UI-агенту: обновление `TSM/app.py` под новую конвенцию диагностики

## TL;DR

`TSM/app.py` написан под legacy-схему «толерантной зоны ±τ» с тремя режимами
порогов (`reference` / `centered` / `manual`) и старой 7-классовой
диагностикой (`good`, `copying`, `incomplete`, `low_lexical`, `ambiguous`,
`under_compressed`, `over_compressed`). Эта схема устарела:

1. Толерантная зона убрана из ядра `q_kernel` — q(z) центрировано в z=0,
   любое отклонение штрафуется.
2. Классификация перешла к ядру: `q_axis(z) < q_thr_axis`, эквивалентно
   сравнению z с **ν-порогами** `(ν_lo, ν_hi)` — точками пересечения
   `q_axis(z) = q_thr_axis`.
3. Классы переименованы в каноническую схему **c1..c7**.
4. Источник правды — `KGS/src/diagnostics.py` и `TSM/src/q_kernel.py`,
   а не `tsm_engine.py` (который остаётся для legacy и manual-вкладки —
   его трогать НЕ нужно, только импорты и pipeline в `app.py`).

Ниже — точные файлы/функции/типы для импорта, что менять, что сохранить,
и какие новые визуализации добавить (главная — двумерные распределения
для OT-SR в `(z_lex, z_sem)`).

---

## 1. Контекст: что должно остаться

`app.py` имеет **две вкладки**, логику которых сохраняем целиком:

- **«Анализ моделей»** — пайплайн «выбор моделей → калибровка из БД →
  z-отклонения → классификация → 2D scatter `(z_lex, z_sem)` для каждой
  модели → клик на точке → инфо-панель с подробностями документа».
  Сетка плотов с `dcc.Graph(id={'type': 'graph-2d', 'index': model})`,
  `dcc.Store`-узлы, callback'и `update_pipeline` / `update_2d_graphs` /
  `on_click` / инфо-панель — общий каркас сохраняем.

- **«Ручной анализ»** — три текстовых поля (ОТ, СР, АР) + кнопка
  «Вычислить метрики» + блок результатов. **Эту вкладку трогать
  не нужно**, она работает через `metrics_compute.py` и не зависит от
  калибровочной схемы.

Задача брифа — переписать **только пайплайн вкладки 1 и UI-блок настроек**
под новую конвенцию.

---

## 2. Что добавить и переделать

### 2.1. Источник истины — `KGS/src/diagnostics.py` и `TSM/src/q_kernel.py`

`tsm_engine.py` остаётся как **legacy-движок**. Для новой схемы импортируем
непосредственно из проекта KGS — это та же конвенция, что используется
в калибровочном скрипте, в ноутбуке `KGS/notebooks/tsm_kgs_visualization.py`
и в самом инференсе.

**Импорты, которые нужно добавить в `app.py`:**

```python
# Подключаем KGS как соседний пакет (через sys.path / pythonpath).
# Полный путь: <repo>/KGS/src/diagnostics.py
from KGS.src.diagnostics import (
    CalibrationParams,           # dataclass со всеми полями калибровки
    classify_kernel,             # классификация по ν-порогам в z-пространстве
    compute_q_axes,              # (z_lex, z_sem, z_comp, params) -> (q_lex, q_sem, q_comp)
    compute_q_inf,                # Q_inf(z_lex, z_sem, z_comp, params=...)
    _fill_nu_from_q_thr,         # досчитать ν из q_thr_* (для on-the-fly калибровки)
    CLASS_NAMES,                  # {1: 'сбалансированный', 2: 'копирование', ...}
    CLASS_CODES,                  # {1: 'c1_balanced', 2: 'c2_copying', ...}
    CLASS_BALANCED,               # = 1
)
from TSM.src.q_kernel import (
    q_kernel,                    # (z, shape='gaussian'|'gaussian_asymmetric', h, k) -> q ∈ (0,1]
    ASYM_SEM_H, ASYM_SEM_B,      # параметры асимметрии для оси sem
    ASYM_COMP_H, ASYM_COMP_B,    # параметры асимметрии для оси comp
)
```

`from db import Database` и `import tsm_db` — оставить как есть,
функция `tsm_db.prepare_dataframe_from_db()` отдаёт нужные DataFrame
(OT-AR, OT-SR, AR-SR) одним SQL-запросом.

### 2.2. Новый pipeline калибровки

Вместо `tsm_engine.run_pipeline_from_df` — собственный мини-пайплайн
поверх `prepare_dataframe_from_db`:

```python
from KGS.src.diagnostics import CalibrationParams, _fill_nu_from_q_thr

def calibrate_from_oa_metrics(df_oa: pd.DataFrame, *,
                              alpha: float = 10.0,
                              lex_mode: str, rouge_measure: str,
                              compression_unit: str = "chars",
                              lemmatize: bool = False) -> CalibrationParams:
    """df_oa: подмножество с comparison='OT-AR' из prepare_dataframe_from_db.
    Колонки: lexical, semantic, compression_ratio.

    Возвращает CalibrationParams со всеми полями: μ/σ, q_thr_* (α-перцентили),
    ν_*_lo/hi (численная инверсия q(z)=q_thr), classification_mode='kernel'.
    """
    mu_lex,  s_lex  = float(df_oa["lexical"].mean()),         float(df_oa["lexical"].std(ddof=1))
    mu_sem,  s_sem  = float(df_oa["semantic"].mean()),        float(df_oa["semantic"].std(ddof=1))
    mu_comp, s_comp = float(df_oa["compression_ratio"].mean()),float(df_oa["compression_ratio"].std(ddof=1))

    z_lex  = (df_oa["lexical"]           - mu_lex)  / s_lex
    z_sem  = (df_oa["semantic"]          - mu_sem)  / s_sem
    z_comp = (df_oa["compression_ratio"] - mu_comp) / s_comp

    # q_i по тем же ядрам, что в diagnostics.compute_q_axes
    q_lex  = z_lex.apply(lambda z: q_kernel(float(z), shape="gaussian"))
    q_sem  = z_sem.apply(lambda z: q_kernel(float(z), shape="gaussian_asymmetric",
                                            h=ASYM_SEM_H,  k=ASYM_SEM_B))
    q_comp = z_comp.apply(lambda z: q_kernel(float(z), shape="gaussian_asymmetric",
                                             h=ASYM_COMP_H, k=ASYM_COMP_B))

    params = CalibrationParams(
        mu_lex=mu_lex, sigma_lex=s_lex,
        mu_sem=mu_sem, sigma_sem=s_sem,
        mu_comp=mu_comp, sigma_comp=s_comp,
        lex_mode=lex_mode, rouge_measure=rouge_measure,
        compression_unit=compression_unit, lemmatize=lemmatize,
        classification_mode="kernel",
        classification_alpha=alpha,
        q_thr_lex=float(np.percentile(q_lex, alpha)),
        q_thr_sem=float(np.percentile(q_sem, alpha)),
        q_thr_comp=float(np.percentile(q_comp, alpha)),
        corpus_size=len(df_oa),
    )
    _fill_nu_from_q_thr(params)   # заполняет nu_*_lo/hi
    return params
```

Для z-отклонений и классификации **OT-SR** используем те же `params`:

```python
def compute_z_for_sr(df_sr: pd.DataFrame, params: CalibrationParams) -> pd.DataFrame:
    df = df_sr.copy()
    df["z_lex"]  = (df["lexical"]            - params.mu_lex)  / params.sigma_lex
    df["z_sem"]  = (df["semantic"]           - params.mu_sem)  / params.sigma_sem
    df["z_comp"] = (df["compression_ratio"]  - params.mu_comp) / params.sigma_comp
    df["diag_class"] = df.apply(
        lambda r: classify_kernel(r.z_lex, r.z_sem, r.z_comp, params), axis=1)
    df["q_inf"] = df.apply(
        lambda r: compute_q_inf(r.z_lex, r.z_sem, r.z_comp, params=params), axis=1)
    return df
```

### 2.3. Новая семантика классов c1..c7

Заменить старые `DIAGNOSIS_COLORS` / `DIAGNOSIS_LABELS_RU` из `tsm_engine.py`
на канонические из `KGS.src.diagnostics`:

| код  | имя                       | описание                                              | цвет (рекоменд.) |
| ---- | ------------------------- | ----------------------------------------------------- | ---------------- |
| c1   | сбалансированный          | в области R\* (`|z|` под всеми ν-порогами)            | `#2ca02c` зелёный |
| c2   | копирование               | `z_lex > ν_lex_hi` (избыточная лексическая близость)  | `#d62728` красный |
| c3   | сем. неполнота            | `z_sem < ν_sem_lo` (низкая семантическая близость)    | `#1f77b4` синий   |
| c4   | лекс. неполнота           | `z_lex < ν_lex_lo` (избыточный парафраз)              | `#9467bd` фиолет.|
| c5   | информац. избыточность    | `z_comp > ν_comp_hi` (реферат слишком длинный)        | `#ff7f0e` оранж.  |
| c6   | информац. недостаточность | `z_comp < ν_comp_lo` (реферат слишком короткий)       | `#17becf` голубой |
| c7   | сем. выброс               | `z_sem > ν_sem_hi` (аномально высокий sem — подозрит.)| `#8c564b` коричн. |

Классификация в `KGS/src/diagnostics.py:classify_kernel` уже
**возвращает один класс** (приоритет: c5/c6 → c3 → c2/c4 → c7 → c1) —
строить multi-violation логику **не нужно**.

### 2.4. UI-блок «Настройки» — упростить

В текущем `app.py` есть три радио-режима порогов (`Процентили / ±σ /
Вручную`) и блок ручных порогов. Это **legacy** и его нужно убрать,
заменив **одним полем** «α-перцентиль q^OA» (по умолчанию 10%).

Рекомендуемый минимальный UI настроек (поверх существующего layout):

| Элемент | id | значения | примечание |
| --- | --- | --- | --- |
| Лексическая метрика (dropdown) | `dd-lex-metric` | rouge1/rougeL/bleu/... | взять из `tsm_db.get_available_metric_modes` |
| ROUGE мера (radio) | `radio-rouge-measure` | p / r / f | как сейчас |
| Семантическая метрика (dropdown) | `dd-sem-metric` | bertscore | как сейчас |
| BERTScore мера (radio) | `radio-bertscore-measure` | p / r / f | как сейчас |
| Единица сжатия (radio) | `radio-comp-unit` | chars / words | НОВОЕ: было только `chars` неявно |
| α-перцентиль q^OA (input) | `input-alpha-pct` | 1..49, default 10 | НОВОЕ: единственный «порог» |
| Колонок в сетке | `col-count` | 1..10, default 4 | сохранить |
| Чекбоксы моделей | как сейчас | как сейчас | сохранить |

Радио `radio-threshold-mode`, поля `input-p-low/high/tau/thr-*` и
блок `div-manual-thresholds` — **удалить**.

В блоке «Формулы и значения порогов» (`div-thresholds-info`) показать
**одну** секцию «kernel + ν»:

```
Режим: ν-пороги (kernel, α=10%)
  Лексика:    ν ∈ [ν_lex_lo,  ν_lex_hi]   (q_thr_lex  = …)
  Семантика:  ν ∈ [ν_sem_lo,  ν_sem_hi]   (q_thr_sem  = …)
  Сжатие:     ν ∈ [ν_comp_lo, ν_comp_hi]  (q_thr_comp = …)
```

Берётся из `params.nu_*_lo/hi` и `params.q_thr_*`.

### 2.5. Калибровочная статистика

Заменить текущий блок «μ_lex=… μ_sem=…» на расширенный, включающий
**все ν** и `q_thr_*`. Пример формата:

```
Метрики: ROUGE-L (P) + BERTScore (F1) + chars
N_OA=460 (выбросов: 18)
μ=(0.521, 0.671, 0.047)   σ=(0.132, 0.028, 0.039)
q_thr (α=10%): lex=0.281  sem=0.472  comp=0.631
ν: lex=[-1.59, +1.59]  sem=[-1.25, +2.45]  comp=[-0.98, +1.43]
```

### 2.6. 2D scatter — обновить:

Функция `_make_2d_scatter(df, model, thresholds, selected_doc)` сохраняет
структуру, меняется внутреннее содержимое:

1. **Заменить `fig.add_shape(rect, ...)` на ν-границы как линии:**
   четыре полупрозрачные линии — `x = nu_lex_lo`, `x = nu_lex_hi`,
   `y = nu_sem_lo`, `y = nu_sem_hi` (для оси sem верхний предел —
   справочный, можно сделать `dash='dot'` чтобы отличался от рабочего низа).

   Обоснование: «толерантная зона» больше не существует — в z=0 точки
   реферат-образцы, граница c1 — это пересечение `|z_axis| = ν_axis`,
   то есть прямые, а не прямоугольник.

2. **Заменить раскраску по `diagnosis_type` на `diag_class` (1..7).**
   Используем словарь из 2.3 для цветов и легенды.

3. **Добавить overlay OT-AR** (авторские рефераты — «золотая» референсная
   точка): белые маркеры с чёрной обводкой, `z_lex` и `z_sem` берутся
   из тех же `df_oa` через ту же z-нормализацию, что в `compute_z_for_sr`.
   Это даст наглядную референсную «точку покоя» (z=0) и распределение
   шума авторских вокруг неё.

4. **(Главное новое требование) Двумерное распределение для OT-SR.**
   Поверх scatter — `go.Histogram2dContour` или `go.Densitymapbox` от
   plotly: контурная плотность точек модели в `(z_lex, z_sem)`. Плюс
   вертикальная/горизонтальная маргинальные плотности (Plotly:
   `go.Figure(layout=dict(xaxis2/yaxis2))` или `make_subplots` с
   `column_widths` / `row_heights`). Визуально: hexbin/контур + scatter
   поверх, marginal KDE по краям.

   Пример каркаса:
   ```python
   from plotly.subplots import make_subplots

   def _make_2d_density(df_sr_model, df_oa, params, model_label):
       fig = make_subplots(
           rows=2, cols=2,
           column_widths=[0.82, 0.18], row_heights=[0.18, 0.82],
           shared_xaxes=True, shared_yaxes=True,
           horizontal_spacing=0.02, vertical_spacing=0.02,
           specs=[[{}, None], [{}, {}]],
       )
       # центр: density + scatter
       fig.add_trace(go.Histogram2dContour(
           x=df_sr_model.z_lex, y=df_sr_model.z_sem,
           colorscale='Viridis', showscale=False, ncontours=12,
           contours=dict(showlines=False),
       ), row=2, col=1)
       fig.add_trace(go.Scatter(
           x=df_sr_model.z_lex, y=df_sr_model.z_sem,
           mode='markers',
           marker=dict(size=5, opacity=0.55,
                       color=[CLASS_COLORS[c] for c in df_sr_model.diag_class]),
           customdata=df_sr_model[['publication_id','q_inf','diag_class']].values,
           hovertemplate='doc=%{customdata[0]}<br>z=(%{x:.2f}, %{y:.2f})<br>'
                         'Q_inf=%{customdata[1]:.3f}<br>c%{customdata[2]}<extra></extra>',
       ), row=2, col=1)
       # OT-AR overlay
       fig.add_trace(go.Scatter(
           x=df_oa.z_lex, y=df_oa.z_sem, mode='markers',
           marker=dict(size=4, color='white', line=dict(width=0.5, color='black'),
                       opacity=0.55), name='OT-AR'
       ), row=2, col=1)
       # ν-границы
       fig.add_vline(x=params.nu_lex_lo, line_dash='dash', line_color='#888', row=2, col=1)
       fig.add_vline(x=params.nu_lex_hi, line_dash='dash', line_color='#888', row=2, col=1)
       fig.add_hline(y=params.nu_sem_lo, line_dash='dash', line_color='#888', row=2, col=1)
       fig.add_hline(y=params.nu_sem_hi, line_dash='dot',  line_color='#888', row=2, col=1)
       # Маргинальные плотности
       fig.add_trace(go.Histogram(x=df_sr_model.z_lex, nbinsx=40,
                                  marker_color='#5b9bd5'), row=1, col=1)
       fig.add_trace(go.Histogram(y=df_sr_model.z_sem, nbinsy=40,
                                  marker_color='#5b9bd5'), row=2, col=2)
       fig.update_layout(showlegend=False, title=model_label,
                         margin=dict(l=40, r=10, t=35, b=35), height=420)
       return fig
   ```

   Сетка карточек моделей `div-2d-graphs` остаётся той же; только
   `_make_2d_scatter` заменяется на `_make_2d_density`. Если для
   карточки 320 px маловато, увеличить до 420 px и/или уменьшить
   `GRID_COLS` по умолчанию до 3.

### 2.7. Инфо-панель документа — обновить только содержимое

Текущая инфо-панель показывает `Q`, `diagnosis_type`, `diagnosis_confidence`.
Обновить на:

```
publication_id: <pub_id>
модель: <model_label>
класс: c{N} — {CLASS_NAMES[N]}
z = (z_lex=…, z_sem=…, z_comp=…)
q = (q_lex=…, q_sem=…, q_comp=…)   # через compute_q_axes
Q_inf = …
сырые: ROUGE-… = …, BERTScore-… = …, comp_ratio = …
```

Поле `diagnosis_confidence` из старого пайплайна **больше не вычисляется**;
если хочется аналог — взять `min(q_axis - q_thr_axis)` (запас до ближайшего
порога), но это опционально.

### 2.8. 3D график

Опциональный 3D-график `(z_lex × z_sem × z_comp)` сохранить — он не
зависит от схемы порогов. Только перекрасить точки по `diag_class`
(вместо `diagnosis_type`) и убрать прямоугольник tau-зоны (если он
там был — заменить на шесть полу-плоскостей по ν-порогам или вообще
снять, т.к. 3D с шестью плоскостями становится нечитаемым).

---

## 3. Файлы — что трогать и что НЕ трогать

| Файл                                  | Что делать                                                |
| ------------------------------------- | --------------------------------------------------------- |
| `TSM/app.py`                          | **переписать** под новую конвенцию (см. разделы 2.1–2.7)  |
| `TSM/tsm_db.py`                       | не трогать; использовать `prepare_dataframe_from_db`      |
| `TSM/tsm_engine.py`                   | **не трогать**; импорты из него убрать из `app.py` (кроме `LEXICAL_LABELS`/`SEMANTIC_LABELS` — их можно сохранить или дублировать в `app.py`) |
| `TSM/metrics_compute.py`              | не трогать (используется только вкладкой 2 «Ручной анализ») |
| `TSM/src/q_kernel.py`                 | **не трогать**; импортировать `q_kernel`, `ASYM_*`        |
| `KGS/src/diagnostics.py`              | **не трогать**; импортировать `CalibrationParams`, `classify_kernel`, `compute_q_axes`, `compute_q_inf`, `_fill_nu_from_q_thr`, `CLASS_NAMES`, `CLASS_CODES` |
| `TSM/tsm_config.py`                   | оставить (там `make_model_short_label`, `VERSION_GROUP_LABELS`) |
| `db.py`                               | не трогать                                                |

---

## 4. Что должно работать после рефакторинга — критерии приёмки

1. Запуск `python TSM/app.py` поднимает Dash на `127.0.0.1:8050`.
2. Вкладка 1 при первом нажатии «Применить» строит сетку density-плотов
   для всех включённых моделей; в каждом — облако точек OT-SR в
   `(z_lex, z_sem)`, контур плотности, маргинальные гистограммы,
   четыре ν-линии, белый overlay OT-AR.
3. Калибровочная статистика в шапке показывает μ/σ, q_thr_*, ν_*_lo/hi.
4. Блок «Формулы и значения порогов» содержит ОДНУ секцию (kernel + ν),
   а не три.
5. Клик по точке открывает инфо-панель с `c{N}` (новые классы),
   `Q_inf`, тройкой `q_axis`, тройкой `z_axis`, тройкой сырых метрик.
6. Изменение поля «α-перцентиль» вызывает пересчёт q_thr_*, ν_*_lo/hi
   и перерисовку плотов.
7. Вкладка 2 «Ручной анализ» работает как раньше, без визуальных
   регрессий.
8. Тесты `cd KGS && python tmp/test_stage_a.py` /
   `tmp/test_stage_b2.py` / `tmp/test_stage_rev.py` остаются зелёными
   (они тесты ядра, не UI; нужно убедиться, что мы случайно не сломали
   `diagnostics.py`).

---

## 5. Стиль и совместимость

- Таргет — Python 3.10, Dash ~2.x, Plotly ~5.x (как сейчас в
  `requirements.txt` TSM).
- Русский UI-текст оставить (как сейчас).
- Параметры `STYLE` / палитру классов лучше вынести в верх файла
  отдельным dict — пусть пользователь правит цвета/шрифты в одном
  месте (по аналогии с ячейкой Style в
  `KGS/notebooks/tsm_kgs_visualization.py`).

---

## 6. Файлы-референсы для исполнителя

- **Образец нового pipeline** в ноутбуке:
  `KGS/notebooks/tsm_kgs_visualization.py` —
  - `recompute_calibration_realtime` (как считать μ/σ/q_thr/ν из БД через
     `tsm_db.prepare_dataframe_from_db`),
  - `plot_kernel_shapes` (визуализация q(z) с ν-линиями),
  - `plot_class_regions` (как использовать `classify_kernel` на сетке
    `(z_lex, z_comp)` — но мы хотим `(z_lex, z_sem)`),
  - `plot_qinf_surface` (контур + точки OT-AR).
- **Эталонный set фикстурных данных** — `KGS/calibration/calib_480_q.json`
  (новая калибровка, в неё уже включены ν после `_fill_nu_from_q_thr`).

---

## 7. Открытые вопросы (могут быть согласованы с заказчиком после первой
итерации)

- Делать ли отдельный плот **OT-AR**-распределения сам по себе (как
  «эталонная карта» — без машинных моделей)? Полезно для пресс-релиза /
  диссертационной иллюстрации.
- Нужна ли возможность сохранять текущую калибровку как JSON через
  `CalibrationParams.save(...)` (сейчас файл редактируется вручную
  через `KGS/scripts/calibrate.py`)? Если да — добавить кнопку
  «Сохранить калибровку».
- Стоит ли показывать `q_inf_early_stop` (90-й перцентиль `Q_inf` на OA)
  как контурную линию в density-плоте? Это критерий ранней остановки
  итеративного цикла KGS, и его положение в (z_lex, z_sem) может
  быть полезным справочником.
