# TSM — диагностическая оценка качества рефератов

Самостоятельный сервис диагностической оценки качества машинных рефератов.
**Владеет всей математикой и данными методики оценки**: на входе — два текста
(оригинал и реферат), на выходе — диагноз (z-отклонения, класс c1…c7, метрика Q).
KGS не знает слов «ROUGE»/«BERTScore» — шлёт два текста, получает класс и Q.

Принцип: **чем проще, тем лучше**. Всё логическое ядро — в одном файле
(`src/q_kernel.py`); и API, и дашборд зовут только его.

> **Статус: реализован целиком (Ф0–Ф6), версия 0.5.3.** Ядро метрики,
> базовые метрики, калибровка, API, статистика экспертной валидации (оценки и
> ранжирование), дашборд и Docker-стенд. История — `CHANGELOG.md` модуля и
> корневой `CHANGELOG.md`.

## Структура

```
src/
  q_kernel.py    # ЕДИНСТВЕННЫЙ источник математики: z, ядро штрафа, пороги ν,
                 #   классификация c1…c7, Q (формулы — в докстроке файла)
  metrics.py     # базовые метрики: ROUGE-L, BERTScore, сжатие (символы/слова)
  calibration.py # профиль: отсев 3σ, нормальность, k-fold, бутстрэп
  profile.py     # схема профиля, load/save, проверка энкодера (fail-fast)
  service.py     # связка метрик, ядра и профиля для /diagnose
  validation.py  # статистика экспертной валидации (§ 4.3.4)
  db.py          # запись метрик в общую БД строго по DB_DSN
  api.py, schemas.py, config.py   # API, контракт, настройки TSM_*
dashboard/       # дашборд (Dash + Plotly): app, figures, styling, data
scripts/export_openapi.py  # выгрузка openapi.json в docs/api/
tests/           # ядро, метрики, калибровка, API, валидация, дашборд
profiles/        # JSON-хранилище профилей (runtime, gitignored)
Dockerfile, docker-compose.yaml  # автономный стенд TSM + postgres на :5535
```

## Контракт API (бриф §5)

| Метод | Путь | Вход | Выход |
|------|------|------|-------|
| POST | `/diagnose` | `original_text, summary_text, profile_id, [publication_id, abstract_id, target_words]` | `z{lex,sem,comp}, class, q, components, [metrics]` |
| POST | `/diagnose/from-metrics` | `s_lex, s_sem, s_comp, profile_id, [target_comp_mean]` | `z, class, q, components` |
| POST | `/calibrate` | `source, [tag], h_lex, h_sem, h_comp, beta, alpha, kfold, bootstrap, [encoder, label]` | `profile_id, corpus_size, outliers_removed, method, normality_p` |
| POST | `/validation/analyze` | `profile_id, items, ratings, defect_map, [scope, method, vote]` | три таблицы § 4.3.4 |
| POST | `/validation/analyze-ranking` | упорядочения экспертов по документам | W Кендалла, ρ порядка, попарная точность |
| GET  | `/profiles` · `/profiles/{id}` | — | перечень / полный профиль |
| GET  | `/health` | — | `status, profiles_count, db` |

Полный контракт — Swagger `/docs` и `docs/api/tsm.openapi.json`.

`publication_id`+`abstract_id` — **необязательны и только вместе**: переданы оба →
метрики пишутся в `similarity_metrics`; нет → диагноз считается в памяти и
возвращается в ответе (поле `metrics`), без записи.

`components` — покомпонентные вклады `q_lex, q_sem, q_comp, q_align` (бриф §2):
нужны экспертной валидации, чтобы видеть, какая ось ближе к какому критерию
эксперта. Коррелировать следует именно их, а не сырые `z`: `z` знаковый и
немонотонный по качеству (одинаково плохи и `z ≪ 0`, и `z ≫ 0`).

## Экспертная валидация метрики (§ 4.3.4)

`POST /validation/analyze` отвечает на вопрос «с чем сравнивать метрику»:
сравниваются не метрики между собой, а **степень их согласия с человеческим
суждением**. Выборку и оценки присылает portal, автоматические оценки TSM берёт
сам — из сохранённых метрик `similarity_metrics` плюс профиль (повторно считать
BERTScore не нужно, вызов быстрый). Возвращаются три таблицы:

- **согласие экспертов** — α Криппендорфа (порядковая шкала; для усреднённой
  оценки — интервальная) и ICC(2,1)/ICC(2,k) по каждому критерию;
- **согласованность метрик** — ранговые корреляции Q, её компонент, ROUGE-L и
  BERTScore с критериями эксперта: ρ, p, **бутстрэп-ДИ**, поправка
  Бенджамини–Хохберга; плюс **тест Уильямса** для зависимых корреляций
  («Q не хуже ROUGE» нельзя проверять двумя отдельными тестами);
- **класс × названный экспертом недостаток** — доли, точность и полнота.

Первично корреляции считаются на **случайном ядре** выборки (`scope=core`):
стратификация и якорные случаи меняют разброс метрики и смещают ρ. Оговорка,
которая должна попасть в текст работы: ROUGE-L и BERTScore — это те же сырые
метрики, из которых строится Q, поэтому сравнение показывает вклад калибровки и
нелинейного преобразования, а не независимость источников.

Swagger — `/docs`; экспорт схемы — `python scripts/export_openapi.py` → `docs/api/tsm.openapi.json`.

## Запуск

**Локально (dev, CPU):**
```bash
pip install -r requirements.txt
uvicorn src.api:app --reload --port 8020      # из каталога modules/TSM
```

**Дашборд (локально):** `python -m dashboard` из `modules/TSM` → `:8050`.

**Автономный стенд (Docker):**
```bash
docker compose up --build                      # CPU-демо
BERTSCORE_DEVICE=cuda docker compose up --build  # сервер с GPU-образом
```
Поднимает `tsm` (:8020), `tsm-dashboard` (:8050) и `tsm-db` (postgres на
`:5535`). ⚠ `tsm-db` монтирует **тот же** каталог `data/articles_pgdata`, что и
сервис `db` корневого стенда: одновременно их поднимать нельзя. В этом стенде
энкодер по умолчанию — лёгкий `cointegrated/rubert-tiny2`.

Семантическая метрика (BERTScore) требует torch — образ по умолчанию собирается
с `WITH_BERTSCORE=1`; для лёгкого образа — `--build-arg WITH_BERTSCORE=0`. Для
GPU — задать `--build-arg TORCH_INDEX_URL=<CUDA-индекс PyTorch>`.

**Тесты** (из `modules/TSM`, через venv `.auref`):
```bash
../../.auref/bin/python -m pytest tests -q
```

## Важные заметки

- **Безопасность БД.** `src/db.py` открывает соединение **строго по `DB_DSN`** и
  НЕ переиспользует `data/db.py` (там `conn` сначала пробует живую удалённую БД
  `10.36.60.78`). Так TSM не может случайно записать в живую исследовательскую БД.
  Имена метрик — действующая конвенция: `ROUGE-L-P`, `BERTScore-F1`,
  `compression_ratio_chars`; `comparison_type` — `text_vs_machine` (ОТ–СР) и
  `text_vs_author` (ОТ–АР).
- **Энкодер BERTScore.** Канон по умолчанию — `ai-forever/ruRoberta-large`; для
  CPU/демо в compose выставлен `cointegrated/rubert-tiny2`. Имя энкодера пишется
  в профиль и проверяется при загрузке (fail-fast, §4).
- **Профили** — JSON-файлы в `profiles/`; полнота метрической конвенции
  обязательна, иначе профиль отвергается при загрузке.

## Фазы (бриф §8)

Ф0 каркас+контракт ✓ → Ф1 ядро `q_kernel` ✓ → Ф2 метрики ✓ → Ф3 калибровка ✓
→ Ф4 API целиком ✓ → Ф5 интеграция дашборда ✓ → Ф6 Docker/демо ✓; сверх брифа —
статистика экспертной валидации (оценки и ранжирование).
