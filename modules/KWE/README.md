# KWE — извлечение ключевых терминов

Сервис извлечения ключевых терминов из русскоязычных научных текстов.
Компонент системы AutoRefer (автоматическое реферирование) и отчуждаемый
самостоятельный продукт.

## Метод

Основной (и пока единственный) метод — **рекурсивный обход дерева
синтаксических зависимостей** с многофакторным ранжированием кандидатов
(оригинальный вклад диссертации, глава 4):

1. **Препроцессинг** — токенизация и разбиение на предложения (razdel).
2. **Морфология** — леммы, POS-теги (pymorphy3).
3. **Синтаксис** — дерево зависимостей (Stanza, ru; оффлайн-модели в
   `MODELS/stanza`).
4. **Кандидаты** — рекурсивный обход дерева от именных вершин по
   разрешённым связям (amod, nmod, compound, …) с глубиной
   `dep_max_depth` (1–10, по умолчанию 6); дополнительно одиночные
   существительные и n-граммы по POS-шаблонам.
5. **Признаки и ранжирование** — четыре канонических признака:
   **TF-IDF** (с корпусным IDF из `MODELS/corpus_stats.json`), **C-value**,
   **TextRank**, **позиционный**; итог — взвешенная сумма нормализованных
   признаков.
6. **Постобработка** — фильтры, дедупликация по леммам, опциональное
   семантическое слияние близких терминов (см. ниже), top-k.
7. **Нормализация формы** — главное слово группы приводится к начальной
   форме (им. падеж), согласуемые определения (`amod`) склоняются вместе
   с ним, а родительные дополнения сохраняются: «открытых операционных
   систем» → «открытые операционные системы»; «рекурсивного обхода дерева
   зависимостей» → «рекурсивный обход дерева зависимостей». Использует
   дерево зависимостей; результат — в `normalized_surface_form`.

## Быстрый старт

### Docker (рекомендуется)

```bash
docker compose up -d          # API + веб-интерфейс на :8008
curl http://localhost:8008/health
```

Порт KWE — канон **8008** (портал ходит на `http://kwe:8008`).
Веб-интерфейс — на корне `http://localhost:8008/` (вкладки: извлечение,
сравнение методов, пакетная обработка, оценка); Swagger — `/docs`.

### Локально (WSL, venv .auref)

```bash
cd modules/KWE
../../.auref/bin/python -m uvicorn src.app:app --host 0.0.0.0 --port 8008
```

Первый запрос инициализирует Stanza (~30–60 с); загрузка fastText-модели
для слияния — ещё ~1,5 мин при первом использовании.

### Python API

```python
from src import KeywordExtractionService, Document, ExtractionConfig

service = KeywordExtractionService(ExtractionConfig())
result = service.extract(Document(doc_id="1", text="Ваш текст..."))
for kw in result.keywords:
    print(kw.score, kw.normalized_surface_form)
```

### CLI

```bash
python -m src.cli extract -i example.txt -o results.json --top-k 10
python -m src.cli bulk -i ./documents/ -o ./results/ --pattern "*.txt"
```

## API

Swagger UI — `http://localhost:8008/docs`; спецификация —
`/openapi.json`, экспорт в файл: `python scripts/export_openapi.py`
→ [`docs/api/kwe.openapi.json`](docs/api/kwe.openapi.json).

| Эндпоинт | Назначение |
|---|---|
| `POST /extract` | Извлечь термины: `method` (по умолчанию `dep_tree`), `top_k`, `params` |
| `GET /methods` | Перечень методов извлечения, их доступность и параметры |
| `POST /bulk` | `/extract` для списка текстов (синхронно; метод — на каждый запрос) |
| `POST /batch` | Пакетная обработка выборки из БД в фоне; возвращает `task_id` |
| `GET /batch/{id}` | Статус и прогресс задачи (`GET /batch` — список, `…/cancel` — отмена) |
| `GET /config` | Конфигурация основного метода = допустимые ключи `params` для dep_tree |
| `GET /health` | Готовность (`models_loaded`) |
| `GET /` | Версия сервиса |

```bash
# Основной метод (обход дерева зависимостей)
curl -X POST http://localhost:8008/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "Автоматическое реферирование научных публикаций опирается на извлечение ключевых терминов.", "top_k": 10}'

# Базовый метод для сравнения
curl -X POST http://localhost:8008/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "…", "method": "yake", "top_k": 10, "params": {"max_ngram_size": 2}}'
```

Формат результата **един для всех методов**: ранжированный список терминов
(`surface_form` — термин, `canonical_lemma_form` — нормализованная форма,
`score` — оценка в [0, 1], `features`/`origin` — метаданные) +
`processing_meta.method`. Основной метод дополнительно отдаёт токены и
значения признаков ранжирования.

## Методы извлечения

Выбираются параметром `method` (актуальный перечень и параметры —
`GET /methods`); при недоступности зависимости метод остаётся в списке
с причиной, а `/extract` возвращает понятную ошибку 400.

| Метод | Описание | Доступность |
|---|---|---|
| `dep_tree` | **основной**: обход дерева зависимостей + 4-признаковое ранжирование | всегда (ядро сервиса) |
| `tfidf` | TF-IDF по n-граммам (предложения как псевдокорпус) | scikit-learn |
| `rake` | RAKE с русскими стоп-словами (сентенизация razdel) | rake-nltk |
| `yake` | YAKE, статистический безкорпусный | yake |
| `textrank` | PageRank по окну совстречаемости (standalone-экстрактор) | всегда |
| `spacy` | именные группы + сущности spaCy | spacy + ru_core_news_sm |
| `keybert` | эмбеддинги документа/кандидатов (sentence-transformers) | keybert (тяжёлый, docker) |
| `rutermextract` | морфолого-статистическое извлечение терминов | rutermextract |

Не путать уровни (бриф §4): TF-IDF/C-value/TextRank/позиция **внутри**
`dep_tree` — это признаки ранжирования кандидатов; `tfidf`/`textrank` из
таблицы — самостоятельные алгоритмы извлечения для сравнения.

## Оценка методов (стенд сравнения §4.2 Главы 4)

`POST /evaluation` (и CLI `scripts/evaluate.py`) сравнивает извлечённые
термины методов с **авторскими ключевыми словами** на выборке корпуса.
Данные берутся только из БД: авторские КС —
`publication_keywords.source='author'`, извлечённые — `source='extracted'`
по методам (наборы готовит `/batch`). Документы без авторских КС не
участвуют; база документов одинакова для всех методов (пустые списки
считаются нулями) — таблица сравнима.

**Метрики** (усреднение по документам — макро; сопоставление жадное 1:1,
каждое авторское КС засчитывается не более одного раза):

- **P@k** = |совпавшие среди top-k| / k; **R@k** = |покрытые авторские| / |G|;
  **F1@k** — их гармоническое среднее;
- **MAP** = среднее по документам AP = (1/|G|)·Σᵢ P@i·rel(i), где i —
  позиции совпавших терминов в ранжированном списке;
- **Coverage** (формально): для документа d с авторскими КС G_d и **полным**
  ранжированным списком извлечённых терминов T_d (без усечения по k)

  Coverage = (1/N) · Σ_d |{g ∈ G_d : ∃ t ∈ T_d : match(t, g)}| / |G_d|.

  То есть доля авторских ключевых слов, покрытых хотя бы одним извлечённым
  термином. Отличие от R@k — отсутствие усечения по k: Coverage показывает,
  какую долю авторских КС метод способен извлечь в принципе (потолок
  полноты при данном top_k пакетного прогона).

**Режимы совпадения** (`match_mode`): `exact` — равенство строк без
регистра; `lemma` — равенство последовательностей лемм (pymorphy3);
`partial` — вложение одной фразы в другую (по строкам или по леммам).

```bash
curl -X POST http://localhost:8008/evaluation -H "Content-Type: application/json" \
  -d '{"source": "480", "limit": 50, "match_mode": "lemma", "k_values": [5, 10, 20], "export": ["csv", "markdown"]}'
# → сводная таблица «метод × метрика» (JSON) + файлы в results/evaluation/<ts>/
```

Экспорт: CSV, Markdown, LaTeX (для диссертации) + `summary.json`
с параметрами прогона.

## Пакетная обработка корпуса из БД

`POST /batch` прогоняет выбранные методы над выборкой `publications`
(фильтры `source`/`tag`; целевой корпус — `source='480'`) и пишет термины
в `publication_keywords` (source='extracted', вес = оценка) с привязкой к
методу (`extraction_methods.name` = имя метода реестра). Выполняется в
фоновом потоке; прогресс — `GET /batch/{task_id}`.

```bash
# Пробный прогон на 5 публикациях двумя методами
curl -X POST http://localhost:8008/batch -H "Content-Type: application/json" \
  -d '{"methods": ["dep_tree", "yake"], "source": "480", "top_k": 20, "limit": 5}'
# → {"task_id": "…", "status": "pending"}
curl http://localhost:8008/batch/<task_id>   # прогресс: processed/skipped/failed
```

Поведение: публикации с уже извлечёнными терминами метода пропускаются
(`overwrite: true` — перезапись); пустые тексты и ошибки извлечения
пропускаются со счётчиком; отмена — `POST /batch/{id}/cancel` (мягкая,
на границе публикации). Статусы задач живут в памяти процесса.

**БД:** доступ через общий слой `data/db.py` (поиск каталога `data/` вверх
по дереву — `src/db.py`). Явно переданный `dsn` уважается строго; без него —
авторежим (удалённая исследовательская БД, при недоступности — локальная).
CLI-альтернатива — `scripts/batch_extract.py`.

## Конфигурация

Дефолты — в [`src/config.py`](src/config.py) (`ExtractionConfig`); YAML-файл
можно передать в `load_config()`; на один запрос — `config_overrides`.
Ключевые параметры:

| Параметр | Дефолт | Смысл |
|---|---|---|
| `dep_max_depth` | 6 | глубина обхода дерева зависимостей (1–10) |
| `normalize_phrases` | true | приводить термины к согласованному им. падежу |
| `normalize_number` | preserve | число головы: `preserve` (как в тексте) \| `singular` |
| `weights.tfidf / c_value / textrank / position` | 0.3 / 0.25 / 0.2 / 0.15 | веса канонических признаков |
| `top_k` | нет | ограничение размера результата |
| `score_threshold` | 0.1 | минимальная оценка кандидата |
| `use_semantic_merging` | true | семантическое слияние близких терминов |
| `embedding_backend` | fasttext | `fasttext` \| `transformers` |
| `embedding_model_path` | ./MODELS/cc.ru.300.bin | модель fastText |
| `embedding_model_name` | cointegrated/rubert-tiny2 | HF-модель для `transformers` (напр. ai-forever/ruBert-base) |
| `semantic_merge_threshold` | **0.95** | канонический порог косинусной близости слияния |
| `use_ml_ranker` | **false** | ML-ранжер (LightGBM) вместо rule-based |

### Статус опциональных компонентов

- **Семантическое слияние** (fastText / rubert): включено по умолчанию,
  порог 0.95 (консервативный — сливаются почти-дубликаты). Значимого
  прироста качества не даёт; при недоступности пакета/модели сервис
  работает без слияния (понятная ошибка в логе, не падение).
- **ML-ранжер**: выключен по умолчанию (канон главы 4 — четырёхпризнаковый
  rule-based ранжер); включается `use_ml_ranker: true` + путь к модели.
- **Признаки `pos_pattern` и `length_penalty`**: вне канона, веса 0 —
  оставлены полями для экспериментов.

## Тесты

```bash
cd modules/KWE
../../.auref/bin/python -m pytest tests -q          # всё (~2 мин: Stanza + fastText)
../../.auref/bin/python -m pytest tests -q -k core  # быстрое ядро без слияния
```

- `tests/test_regression.py` — **регрессионный тест основного метода**:
  эталонный вход → ожидаемый ранжированный список терминов; две фикстуры
  (ядро без слияния; полный дефолт со слиянием). Должен быть зелёным до и
  после любого рефактора. Перегенерация эталонов — только осознанно:
  `python tests/make_fixtures.py --with-merge`.
- `tests/test_config.py` — канонические дефолты и диапазоны.
- `tests/test_embedding_backends.py` — бэкенды эмбеддингов и деградация.
- `tests/test_api_docs.py` — живость `/docs` и полнота OpenAPI.

## Структура

```
modules/KWE/
  src/
    app.py              # FastAPI: /extract, /methods, /bulk, /config, /health
    service.py          # оркестрация пайплайна основного метода
    config.py           # ExtractionConfig (канонические дефолты)
    kwe_types.py        # структуры данных и API-модели
    extractors/         # единый интерфейс методов: base, dep_tree, baselines
    evaluation/         # оценка методов: matching, metrics, runner (§6)
    batch.py            # пакетная обработка из БД (фоновые задачи)
    db.py               # доступ к общей БД (реэкспорт data/db.py)
    preprocess/         # razdel-токенизация
    linguistics/        # pymorphy3, Stanza, NP-chunker, нормализация групп
    candidates/         # генерация (обход дерева) и валидация кандидатов
    features/           # TF-IDF/C-value/TextRank/позиция, corpus IDF, эмбеддинги
    ranking/            # rule-based (канон) и ML-ранжер (опц.)
    postproc/           # фильтры, дедупликация, семантическое слияние
    outputs/            # сборка JSON-результата
    app.py              # FastAPI: UI на /, API, /docs
  web/                  # веб-интерфейс (index.html, vanilla JS, отдаётся сервисом)
  scripts/              # export_openapi, evaluate, batch_extract (БД), обучение ранжера
  tests/                # регрессия + юнит-тесты
  MODELS/               # stanza/, corpus_stats.json, cc.ru.300.bin (вне VCS)
  docs/                 # plan.md, api/kwe.openapi.json
```

